"""The compiler-as-a-Loom-Pipeline wrapper: orchestration shape, not behavior.

Runs the whole chain (import -> ... -> Verilog) on the in-tree JEDI fixture,
pure-Python (no Verilator / alkaid needed).
"""
from pathlib import Path

import pytest

from loom.core import ContractException, FlowVariant, Workbench

from compiler_pipeline import CompilerPipeline, DEFAULT_ARCH_REWRITES

FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "jedi_p8x3f"

pytestmark = pytest.mark.skipif(
    not (FIXTURE / "graph.json").exists(), reason="JEDI fixture not present")


def test_pipeline_end_to_end_produces_verilog() -> None:
    result = Workbench(CompilerPipeline).run(
        FIXTURE,
        FlowVariant(configuration={"fold_factor": 2, "emit": "sketch", "qint_profile": "proxy"}),
    )
    assert "module design" in result.output
    assert set(result.task_results) == {
        "import", "lower-nn-op", "fold", "schedule",
        "lower-op-arch", "lower-arch-rtl", "emit-verilog"}
    contracts = result.metadata["contract_results"]
    assert all(r.passed for r in contracts["source"].values())
    assert all(r.passed for r in contracts["target"].values())
    # stage outputs are the real IR graphs
    g_rtl = result.task_results["lower-arch-rtl"].output
    assert any(g_rtl.pmap[v].get("_type") == "Port" for v in g_rtl.vertices)


def test_pipeline_optimize_chain_shrinks_arch() -> None:
    plain = CompilerPipeline(emit="sketch", qint_profile="proxy")(FIXTURE)
    opt = CompilerPipeline(optimize=True, emit="sketch", qint_profile="proxy")(FIXTURE)
    meta = opt.task_results["optimize-arch"].metadata
    assert meta["passes"] == list(DEFAULT_ARCH_REWRITES)
    assert meta["vertices_after"] < meta["vertices_before"]
    # the optimized chain still reaches valid RTL + Verilog
    assert "module design" in opt.output
    assert len(opt.output) < len(plain.output)


def test_pipeline_slots_are_overridable() -> None:
    """The task-factory registry accepts an override — the joint the
    (currently parked) agent experiment would use."""
    from compiler_pipeline import FoldTask

    class NoisyFold(FoldTask):
        called = False
        def execute(self, g):
            NoisyFold.called = True
            return super().execute(g)

    result = CompilerPipeline(
        fold_factor=2,
        task_factories={"fold": lambda p: NoisyFold(p)}, emit="sketch", qint_profile="proxy",
    )(FIXTURE)
    assert NoisyFold.called and "module design" in result.output


def test_pipeline_contracts_are_hard_gates() -> None:
    """A stage emitting a schema-invalid graph is stopped by the Verifier."""
    from compiler_pipeline import ImportGraphTask
    from loom.core import TaskResult

    class CorruptImport(ImportGraphTask):
        def execute(self, bench_dir):
            r = super().execute(bench_dir)
            v = next(iter(r.output.vertices))
            r.output.pmap[v]["_type"] = "NotALayer"
            return r

    with pytest.raises(ContractException):
        CompilerPipeline(task_factories={"import": lambda p: CorruptImport(p)}, emit="sketch", qint_profile="proxy")(FIXTURE)


def test_pipeline_alkaid_emits_real_verilog() -> None:
    """The pre-integration real-hardware path through the Pipeline: folded
    Op-IR -> Alkaid kernels -> folded-network Verilog (the same emitter and
    call sequence the battery's Keras oracles certify bit-exact)."""
    from emit.alkaid import AlkaidEmitter

    if not AlkaidEmitter().available():
        pytest.skip("alkaid venv not available")
    bench = Path(__file__).resolve().parents[1] / "bench" / "cnn_digits" / "graph"
    if not (bench / "graph.json").exists():
        pytest.skip("cnn_digits graph not extracted")
    result = CompilerPipeline(fold_factor=1)(bench)   # defaults: emit=alkaid, learned
    assert "module" in result.output
    assert "placeholder" not in result.output
    meta = result.task_results["emit-alkaid"].metadata
    assert meta["segments"] and meta["meta"]["net_inputs"]
