"""The RINA compiler expressed as a Loom Flow.

This is the "compiler as an example that uses the framework" shape: each
compiler stage is a ``loom.core.Task`` registered in a named slot, endpoint
schemas are enforced by ``GraphSchemaContract`` verifiers (hard gates —
``Verifier.verify`` raises ``ContractException`` on failure), and the
cross-IR ``Lowering`` gates (schema conformance both sides + preservation
invariants) keep running unchanged inside their Tasks.

The Tasks are thin wrappers over the existing, battery-certified stages —
this module adds orchestration shape, not behavior.

Usage:
    from compiler_pipeline import CompilerPipeline
    result = CompilerPipeline(fold_factor=2)(Path("tests/fixtures/jedi_p8x3f"))
    print(result.output)                       # Verilog source
    result.task_results["lower-arch-rtl"].output   # the RTL-IR graph
"""
from __future__ import annotations

from pathlib import Path

from loom.core import Flow, FlowResult, Task, TaskResult, Verifier
from ir.contract import GraphSchemaContract
from ir.framework import stamp

from ir.graph_import import (build_nn_ir_from_graph, insert_edge_quantizers,
                             load_graph, stamp_values_on_op_consts)
from ir.nn import NN_IR
from ir.op import OP_IR
from ir.rtl import RTL_IR
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from lower.arch_to_rtl import LOWER_ARCH_TO_RTL
from optimisation.plan import annotate_folds
from optimisation.schedulers import annotate_schedule
from ir.arch import ARCH_IR
from emit.verilog import emit_verilog, emit_verilog_summary
from emit.alkaid import AlkaidEmitter
from optimisation.regions import segment_op, split_segments_at_blocks
from optimisation.network_op import emit_folded_opnet
from optimisation.network import emit_folded_network
from ir.graph_import import fold_pool_scales

# The composed rewrite chain the test suite certifies jointly bit-exact
# (tests/test_fold_dce.py::test_full_pipeline_bit_exact).
DEFAULT_ARCH_REWRITES = ("fuse_const_add", "fold_constants", "global_cse", "dce")


def _emit_dir(bench_dir, slot: str) -> Path:
    """`<bench>/out/<slot>/<graph-dir-name>` — one emit dir PER MODEL.

    Several models share a bench root: jedi_p8x3f/jedi_p16x16f both live under
    bench/jedi_linear_official, and transformer/linformer both under
    bench/transformer_jsc. The emitted filename encodes only the fold point
    (`folded_jedi_p{P}.v`, `folded_opnet_f{factor}.v`), not the model, so a
    shared directory let two models silently clobber each other's netlist —
    and a concurrent run could synthesize the wrong model entirely. Observed:
    p8x3f and p16x16f both emitted `folded_jedi_p1.v` into
    bench/jedi_linear_official/out/pipeline_spec, nine minutes apart, while
    p8x3f's yosys was still running.
    """
    d = Path(bench_dir)
    return d.parent / "out" / slot / d.name


class ImportGraphTask(Task):
    """Extraction dump (graph.json + kernels.npz) -> NN-IR."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="import",
                         description="extraction dump to NN-IR")

    def execute(self, bench_dir) -> TaskResult:
        spec, kernels = load_graph(Path(bench_dir))
        g, name_of = build_nn_ir_from_graph(
            spec, kernels, qint_profile=self.flow.qint_profile)
        return TaskResult(output=g, modified=True,
                          metadata={"name_of": dict(name_of), "spec": spec,
                                    "kernels": kernels})


class LowerNNToOpTask(Task):
    """NN-IR -> Op-IR with the full certified sequence: the gated Lowering,
    then per-consumer edge quantizers, then the TRAINED WEIGHTS stamped onto
    the op Consts (without this the rest of the compiler sees an all-zero
    network — the shape compiles, the values are wrong)."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="lower-nn-op",
                         description="lowering: NN -> Op + edge quants + weight stamping")

    def execute(self, payload) -> TaskResult:
        g_nn = payload["graph"]
        name_of, spec, kernels = payload["name_of"], payload["spec"], payload["kernels"]
        g = LOWER_NN_TO_OP.run(g_nn)
        n_q = insert_edge_quantizers(g, name_of, spec, kernels)
        n_c = stamp_values_on_op_consts(g, name_of, kernels)
        stamp(g, OP_IR)   # the inserted quantizer edges need their _type
        if n_c == 0:
            raise RuntimeError("no Const values stamped — refusing to compile "
                               "an all-zero-weight network")
        return TaskResult(output=g, modified=True,
                          metadata={"src": "NN-IR", "dst": "Op-IR",
                                    "edge_quantizers": n_q, "consts_stamped": n_c})


class LowerTask(Task):
    """One cross-IR Lowering, gates included (conform -> transform ->
    conform + preservation invariants; raises on any violation)."""

    def __init__(self, pipeline, lowering, name):
        super().__init__(pipeline, name=name,
                         description=f"lowering: {lowering.name}")
        self.lowering = lowering

    def execute(self, g) -> TaskResult:
        out = self.lowering.run(g)
        return TaskResult(output=out, modified=True,
                          metadata={"src": self.lowering.src.name,
                                    "dst": self.lowering.dst.name,
                                    "preservations": len(self.lowering.preservations)})


class FoldTask(Task):
    """Temporal-fold annotation on Op-IR (N/P/T policy per fold group)."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="fold",
                         description="Op-IR fold annotation")

    def execute(self, g) -> TaskResult:
        g = annotate_folds(g, factor=self.flow.fold_factor)
        rep = OP_IR.validate(g)
        if not rep.ok:
            raise RuntimeError(f"fold annotation broke Op-IR conformance:\n{rep}")
        return TaskResult(output=g, modified=True,
                          metadata={"factor": self.flow.fold_factor})


class ScheduleTask(Task):
    """Cycle-schedule annotation on the folded Op-IR."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="schedule",
                         description="Op-IR schedule annotation")

    def execute(self, g) -> TaskResult:
        g = annotate_schedule(g, algorithm=self.flow.schedule_algorithm)
        rep = OP_IR.validate(g)
        if not rep.ok:
            raise RuntimeError(f"schedule annotation broke Op-IR conformance:\n{rep}")
        return TaskResult(output=g, modified=True,
                          metadata={"algorithm": self.flow.schedule_algorithm})


class ArchOptimizeTask(Task):
    """The verified Arch-IR rewrite chain, each pass auto-revalidated."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="optimize-arch",
                         description="verified Arch-IR rewrite chain")

    def execute(self, g) -> TaskResult:
        before = len(list(g.vertices))
        for pass_name in self.flow.arch_rewrites:
            g = ARCH_IR.optimize(pass_name, g)
        after = len(list(g.vertices))
        return TaskResult(output=g, modified=after != before,
                          metadata={"passes": list(self.flow.arch_rewrites),
                                    "vertices_before": before,
                                    "vertices_after": after})


class EmitAlkaidTask(Task):
    """Folded Op-IR -> REAL Verilog via the alkaid-backed op-net emitter —
    the exact pre-Loom-integration emit path (identical call sequence to the
    battery's Keras-oracle gates): segment the folded graph, then
    ``emit_folded_opnet`` assembles per-segment Alkaid kernels into the
    folded network. This output is simulatable; the battery's Verilator
    harness certifies it 256/256 bit-exact vs the trained checkpoints."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="emit-alkaid",
                         description="folded Op-IR to real Verilog (alkaid kernels)")

    def execute(self, payload) -> TaskResult:
        g, out_dir = payload["graph"], Path(payload["out_dir"])
        em = AlkaidEmitter()
        if not em.available():
            raise RuntimeError("Alkaid is unavailable in the configured Python interpreter — cannot emit real Verilog")
        plan = split_segments_at_blocks(g, segment_op(g))
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = emit_folded_opnet(g, plan, em, out_dir, out_dir=out_dir,
                                 factor=self.flow.fold_factor,
                                 optimize=self.flow.da_optimize,
                                 cmvm=self.flow.da_optimize)
        return TaskResult(output=meta["verilog"], modified=True,
                          metadata={"out_dir": str(out_dir),
                                    "segments": [s_.id for s_ in plan.segments],
                                    "factor": self.flow.fold_factor,
                                    "da_optimize": self.flow.da_optimize,
                                    "meta": {k: v for k, v in meta.items()
                                             if k != "verilog"}})


class EmitSpecTask(Task):
    """Extracted spec -> REAL Verilog via the SPEC emitter
    (``emit_folded_network``) — the path the JEDI battery rows certify
    (``fold_network_keras``/``_p16``, ``fold_network_da``). Use this for the
    JEDI family; the op-net emitter (``emit-alkaid``) is what the CNN/LUT
    rows certify. Both produce simulatable Verilog; they differ in how the
    network is assembled."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="emit-spec",
                         description="spec -> folded network Verilog (alkaid kernels)")

    def execute(self, payload) -> TaskResult:
        spec, kernels = payload["spec"], payload["kernels"]
        out_dir = Path(payload["out_dir"])
        em = AlkaidEmitter()
        if not em.available():
            raise RuntimeError("Alkaid is unavailable in the configured Python interpreter — cannot emit real Verilog")
        out_dir.mkdir(parents=True, exist_ok=True)
        # fold_pool_scales RETURNS adjusted copies (it does not mutate); calling
        # it bare emitted from a spec whose pool scales were never folded.
        spec, kernels = fold_pool_scales(spec, kernels)
        # `factor=`, not the positional P slot: P is lanes and is INVERSE to the
        # fold factor, so passing fold_factor=1 as P emitted P=1 (maximum fold)
        # where every other model's factor=1 is spatial.
        meta = emit_folded_network(spec, kernels, None, em,
                                   out_dir / "work", out_dir=out_dir,
                                   factor=self.flow.fold_factor,
                                   optimize=self.flow.da_optimize,
                                   cmvm=self.flow.da_optimize)
        return TaskResult(output=meta["verilog"], modified=True,
                          metadata={"out_dir": str(out_dir), "top": meta["top"],
                                    "factor": self.flow.fold_factor,
                                    "da_optimize": self.flow.da_optimize,
                                    "meta": {k: v for k, v in meta.items()
                                             if k != "verilog"}})


class EmitVerilogTask(Task):
    """RTL-IR -> STRUCTURAL Verilog sketch (pseudo-Verilog: placeholder consts/quantize/lookup; not simulatable — the functional emit paths are the alkaid-backed emitters)."""

    def __init__(self, pipeline):
        super().__init__(pipeline, name="emit-verilog",
                         description="RTL-IR to Verilog")

    def execute(self, g) -> TaskResult:
        src = emit_verilog(g, module_name=self.flow.module_name)
        return TaskResult(output=src, modified=True,
                          metadata={"summary": emit_verilog_summary(g)})


class CompilerPipeline(Flow):
    """RINA's ML-to-RTL compiler as a Loom Flow instance.

    Slots: import -> lower-nn-op -> fold -> schedule -> lower-op-arch ->
    [optimize-arch] -> lower-arch-rtl -> emit-verilog. Endpoint contracts
    (NN-IR after import, RTL-IR before emit) are hard Verifier gates; the
    in-between boundaries are enforced by each LowerTask's Lowering gate.
    """

    def builtin_task_factories(self):
        return {
            "import":         lambda p: ImportGraphTask(p),
            "lower-nn-op":    lambda p: LowerNNToOpTask(p),
            "fold":           lambda p: FoldTask(p),
            "schedule":       lambda p: ScheduleTask(p),
            "lower-op-arch":  lambda p: LowerTask(p, LOWER_OP_TO_ARCH, "lower-op-arch"),
            "optimize-arch":  lambda p: ArchOptimizeTask(p),
            "lower-arch-rtl": lambda p: LowerTask(p, LOWER_ARCH_TO_RTL, "lower-arch-rtl"),
            "emit-verilog":   lambda p: EmitVerilogTask(p),
            "emit-alkaid":    lambda p: EmitAlkaidTask(p),
            "emit-spec":      lambda p: EmitSpecTask(p),
        }

    def __init__(self, *, fold_factor: int = 1, schedule_algorithm: str = "asap",
                 optimize: bool = False, arch_rewrites=DEFAULT_ARCH_REWRITES,
                 module_name: str = "design", emit: str = "alkaid",
                 da_optimize: bool = False, qint_profile: str = "learned",
                 source_schema=NN_IR, task_factories=None):
        if emit not in ("alkaid", "spec", "sketch"):
            raise ValueError(
                f"emit must be 'alkaid' (op-net emitter), 'spec' (spec emitter) "
                f"or 'sketch' (structural), got {emit!r}")
        super().__init__(name="rina-ml-to-rtl",
                         description="trained quantized Keras model to Verilog")
        self.fold_factor = fold_factor
        self.schedule_algorithm = schedule_algorithm
        self.optimize = optimize
        self.arch_rewrites = tuple(arch_rewrites)
        self.module_name = module_name
        self.emit_mode = emit
        self.da_optimize = da_optimize
        self.qint_profile = qint_profile
        # Which schema the pipeline's INPUT conforms to. NN_IR is the normal
        # entry (an extraction dump). OP_IR lets a caller hand in a graph that
        # is already Op-IR — the seeded transformer / Linformer are built that
        # way — by overriding the "import"/"lower-nn-op" slots.
        self.source_schema = source_schema

        factories = self.builtin_task_factories()
        unknown = set(task_factories or ()) - factories.keys()
        if unknown:
            raise ValueError(f"Unknown task factories: {sorted(unknown)!r}")
        factories.update(task_factories or {})

        def make_task(name):
            task = factories[name](self)
            if not isinstance(task, Task) or task.name != name:
                raise ValueError(f"Factory for {name!r} must create a Task with that name")
            return task

        self.import_task    = make_task("import")
        self.lower_nn_op    = make_task("lower-nn-op")
        self.fold           = make_task("fold")
        self.schedule       = make_task("schedule")
        self.lower_op_arch  = make_task("lower-op-arch")
        self.optimize_arch  = make_task("optimize-arch")
        self.lower_arch_rtl = make_task("lower-arch-rtl")
        self.emit           = make_task("emit-verilog")
        self.emit_alkaid    = make_task("emit-alkaid")
        self.emit_spec      = make_task("emit-spec")

        self.source_verifier = Verifier([GraphSchemaContract(self.source_schema)])
        self.target_verifier = Verifier([GraphSchemaContract(RTL_IR)])

    def execute(self, bench_dir) -> FlowResult:
        results: dict[str, TaskResult] = {}

        results["import"] = self.import_task.execute(bench_dir)
        source_contracts = self.source_verifier.verify(results["import"])

        results["lower-nn-op"] = self.lower_nn_op.execute(
            {"graph": results["import"].output, **results["import"].metadata})
        results["fold"] = self.fold.execute(results["lower-nn-op"].output)
        results["schedule"] = self.schedule.execute(results["fold"].output)
        if self.emit_mode == "spec":
            results["emit-spec"] = self.emit_spec.execute(
                {**results["import"].metadata,
                 "out_dir": _emit_dir(bench_dir, "pipeline_spec")})
            return FlowResult(
                output=results["emit-spec"].output, modified=True,
                metadata={"contract_results": {"source": source_contracts},
                          "emit": "spec"},
                task_results=results,
            )

        if self.emit_mode == "alkaid":
            # the pre-integration real-hardware path: folded Op-IR -> Alkaid
            # kernels -> folded-network Verilog (simulatable; battery-certified)
            results["emit-alkaid"] = self.emit_alkaid.execute(
                {"graph": results["schedule"].output,
                 "out_dir": _emit_dir(bench_dir, "pipeline_alkaid")})
            return FlowResult(
                output=results["emit-alkaid"].output,
                modified=True,
                metadata={"contract_results": {"source": source_contracts},
                          "emit": "alkaid"},
                task_results=results,
            )

        results["lower-op-arch"] = self.lower_op_arch.execute(results["schedule"].output)

        g_arch = results["lower-op-arch"].output
        if self.optimize:
            results["optimize-arch"] = self.optimize_arch.execute(g_arch)
            g_arch = results["optimize-arch"].output

        results["lower-arch-rtl"] = self.lower_arch_rtl.execute(g_arch)
        target_contracts = self.target_verifier.verify(results["lower-arch-rtl"])

        results["emit-verilog"] = self.emit.execute(results["lower-arch-rtl"].output)

        return FlowResult(
            output=results["emit-verilog"].output,
            modified=True,
            metadata={"contract_results": {"source": source_contracts,
                                           "target": target_contracts}},
            task_results=results,
        )
