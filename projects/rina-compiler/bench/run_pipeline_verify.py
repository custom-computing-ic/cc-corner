"""End-to-end per-model report for the CompilerPipeline's real emit:
Verilator simulation vs the trained Keras checkpoint, plus yosys synth_ecp5
area — both written to evaluation/results/.

    PYTHONPATH=. python bench/run_pipeline_verify.py [model ...] [--no-synth]

Per model it writes evaluation/results/pipeline_<model>.{log,result.json}:

  sim     the battery's own Keras-oracle check for that model (the certified
          Verilator harness; exact/argmax/max|err| vs the trained checkpoint)
  synth   yosys synth_ecp5 on the pipeline's emitted design: LUT4, CCU2C,
          comb-equiv (LUT4 + 2*CCU2C — the PRE-packing metric; packed
          TRELLIS_COMB is larger, see bench/fpga_fit.py method notes),
          MULT18X18D and FF, against ECP5-85 caps (83,640 / 156).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compiler_pipeline import CompilerPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
YOSYS = Path.home() / "oss-cad-suite" / "bin" / "yosys"
CAP_COMB, CAP_DSP = 83_640, 156

# model -> (graph dir, battery check that simulates it under Verilator)
# model -> (graph dir, battery check that Verilator-simulates it, emit mode).
# The emit mode mirrors the emitter that model's battery row certifies:
# CNN/LUT rows drive the op-net emitter, JEDI rows the spec emitter.
MODELS = {
    "cnn_digits":   ("bench/cnn_digits/graph",                  "fold_cnn_keras",         "alkaid"),
    "cnn_ops":      ("bench/cnn_ops/graph",                     "fold_cnn_ops_keras",     "alkaid"),
    "lut_digits":   ("bench/lut_digits/graph",                  "fold_lut_keras",         "alkaid"),
    "jedi_p8x3f":   ("bench/jedi_linear_official/graph_p8x3f",  "fold_network_keras",     "spec"),
    "jedi_p16x16f": ("bench/jedi_linear_official/graph_p16x16f","fold_network_keras_p16", "spec"),
    # Seeded attention models: built directly as Op-IR (no extraction dump, no
    # trained checkpoint), so they enter the pipeline at Op-IR via slot
    # overrides. Their battery rows gate fold-invariance, not a Keras oracle
    # (no checkpoint exists — see the transformer-checkpoint open question).
    "transformer":  ("bench/transformer_jsc/out/graph",           "fold_transformer",     "alkaid"),
    "linformer":    ("bench/transformer_jsc/out/graph_linformer", "fold_linformer",       "alkaid"),
}
OP_SOURCE = {"transformer", "linformer"}

# yosys budget, overridable with --synth-timeout=SECONDS.
# ⚠️ subprocess enforces this in MONOTONIC time, which does not advance while
# macOS sleeps, whereas the reported synth_seconds is wall time. On a laptop
# that suspends, the two diverge without bound: jedi_p8x3f logged 26,034 s of
# wall against a 21,600 s budget without tripping it, and a transformer run
# reached 18 h wall while still under a 12 h budget. So a "timeout" here means
# 12 h of *awake* time, and two runs that both "took 6 h" may differ by a
# factor of three in wall clock.
# ⚠️ `caffeinate -is` does NOT fix this on battery: -s is valid only on AC
# power, and -i blocks idle sleep but not the Sleep Service / maintenance
# sleep macOS uses on battery (observed: PreventSystemSleep 0 while
# PreventUserIdleSystemSleep 1, with five sleeps in one hour at 32% charge).
# For a trustworthy long run: mains power, then caffeinate.
SYNTH_TIMEOUT = 21_600


def _bench_out(rel: str) -> Path:
    """`bench/<name>/out` for a model's graph dir, however deep that dir sits.

    Most graph dirs are `<bench>/graph`, but the attention models' are
    `<bench>/out/graph[_linformer]`, so the old `rel/".."/"out"` resolved to
    `bench/transformer_jsc/out/out` for those two — artifacts landed one level
    deeper than every other model's. Anchoring on the bench root instead makes
    the layout uniform.
    """
    bench, name = Path(rel).parts[:2]
    return ROOT / bench / name / "out"


def simulate(check: str) -> dict:
    """Run the battery row that Verilator-simulates this model vs Keras."""
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "evaluation", check],
        cwd=ROOT, capture_output=True, text=True, timeout=14400,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    out = proc.stdout
    verdict = "PASS" if " PASS " in out or out.rstrip().endswith("PASS") else \
              ("SKIP" if "SKIP" in out else "FAIL")
    res = RESULTS / f"{check}.result.json"
    detail = json.loads(res.read_text()) if res.exists() else {}
    return {"check": check, "verdict": verdict, "seconds": round(time.time() - t0, 1),
            "detail": detail, "log_tail": out.strip().splitlines()[-6:]}


def _op_source_factories(bench_dir: Path, linformer: bool):
    """Slot overrides that let a prebuilt Op-IR graph enter the pipeline.

    The seeded transformer / Linformer are constructed directly as Op-IR by
    bench/transformer_jsc/graphite_side.build, so the "import" slot yields that
    graph and "lower-nn-op" becomes a pass-through. This is exactly what the
    task-factory registry is for.
    """
    import sys as _sys
    from loom.core import Task, TaskResult
    _sys.path.insert(0, str(ROOT / "bench" / "transformer_jsc"))
    from graphite_side import build as build_op            # noqa: E402
    from ir.op import OP_IR                                # noqa: E402
    from ir.framework import stamp                         # noqa: E402

    class ImportOpGraph(Task):
        def __init__(self, pipeline):
            super().__init__(pipeline, name="import",
                             description="prebuilt Op-IR graph (seeded attention model)")

        def execute(self, _bench_dir) -> TaskResult:
            g, _w, _names = build_op(bench_dir, linformer=linformer)
            stamp(g, OP_IR)
            return TaskResult(output=g, modified=True, metadata={"prebuilt_op": True})

    class PassThrough(Task):
        def __init__(self, pipeline):
            super().__init__(pipeline, name="lower-nn-op",
                             description="no-op: input is already Op-IR")

        def execute(self, payload) -> TaskResult:
            g = payload["graph"] if isinstance(payload, dict) else payload
            return TaskResult(output=g, modified=False, metadata={"skipped": True})

    return {"import": lambda p: ImportOpGraph(p), "lower-nn-op": lambda p: PassThrough(p)}


def synthesize(model: str, bench_dir: Path, out: Path, emit: str) -> dict:
    """Emit through the pipeline (real hardware path) and synth_ecp5 it."""
    t0 = time.time()
    if model in OP_SOURCE:
        from ir.op import OP_IR
        result = CompilerPipeline(
            fold_factor=1, emit=emit, source_schema=OP_IR,
            task_factories=_op_source_factories(bench_dir, model == "linformer"),
        )(bench_dir)
    else:
        result = CompilerPipeline(fold_factor=1, emit=emit)(bench_dir)
    slot = f"emit-{emit}"
    meta = result.task_results[slot].metadata
    emit_dir, top_v = Path(meta["out_dir"]), Path(meta["meta"]["verilog_path"])
    top_mod = meta.get("top", "folded_opnet")
    # the assembled top is self-contained: emit_folded_opnet inlines every
    # per-segment kernel and static cell into it, so reading the per-segment
    # sources too would re-define those modules.
    srcs = [top_v]
    t_emit = time.time() - t0
    out.mkdir(parents=True, exist_ok=True)
    stat_json = out / "stat_ecp5.json"
    # $readmemh stubs, same convention as the Verilator harness: the emitted
    # lookup_table cell references whatever.mem, and each real LUT ROM is
    # copied in by bare filename so yosys resolves it from cwd=out.
    (out / "whatever.mem").write_text("0\n")
    for mf in emit_dir.rglob("*.mem"):
        if mf.name != "whatever.mem":
            shutil.copy(mf, out / mf.name)
    (out / "synth.ys").write_text(
        "\n".join(f"read_verilog {s}" for s in srcs) + "\n"
        f"hierarchy -top {top_mod}\nsetattr -unset rom_style\n"
        f"synth_ecp5 -top {top_mod}\n"
        f"tee -o {stat_json} stat -json\n")
    proc = subprocess.run([str(YOSYS), "-q", "-s", str(out / "synth.ys")],
                          cwd=out, capture_output=True, text=True,
                          timeout=SYNTH_TIMEOUT)
    (out / "synth.log").write_text(proc.stdout + "\n--STDERR--\n" + proc.stderr)
    if proc.returncode != 0 or not stat_json.exists():
        raise RuntimeError(f"yosys exit {proc.returncode}; see {out / 'synth.log'}")
    stat = json.loads(stat_json.read_text())
    design = stat.get("design") or list(stat["modules"].values())[0]
    cells = design.get("num_cells_by_type", {})
    lut4, ccu2 = cells.get("LUT4", 0), cells.get("CCU2C", 0)
    dsp = cells.get("MULT18X18D", 0)
    ff = sum(v for k, v in cells.items() if k.startswith("TRELLIS_FF"))
    comb = lut4 + 2 * ccu2
    return {"lut4": lut4, "ccu2c": ccu2, "comb_equiv": comb, "dsp": dsp, "ff": ff,
            "comb_pct_ecp5_85": round(100 * comb / CAP_COMB, 1),
            "dsp_pct_ecp5_85": round(100 * dsp / CAP_DSP, 1),
            "emit_mode": emit, "top": top_mod,
            "segments": meta.get("segments"), "emit_seconds": round(t_emit, 1),
            "synth_seconds": round(time.time() - t0 - t_emit, 1),
            "metric_note": "comb-equiv = LUT4 + 2*CCU2C is the PRE-packing "
                           "metric; packed TRELLIS_COMB is larger (see "
                           "bench/fpga_fit.py)"}


def main() -> int:
    global SYNTH_TIMEOUT
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    do_synth = "--no-synth" not in sys.argv
    for a in sys.argv[1:]:
        if a.startswith("--synth-timeout="):
            SYNTH_TIMEOUT = int(a.split("=", 1)[1])
    RESULTS.mkdir(parents=True, exist_ok=True)
    failures = []
    for model in (args or list(MODELS)):
        rel, check, emit_mode = MODELS[model]
        row = {"model": model,
               "emit": f"pipeline emit-{emit_mode} (factor 1, multiplier path)"}
        print(f"  {model:14s} simulating ({check}) ...", flush=True)
        try:
            row["sim"] = simulate(check)
        except Exception as exc:  # noqa: BLE001
            row["sim"] = {"check": check, "verdict": "ERROR", "error": str(exc)[:300]}
        if do_synth:
            print(f"  {model:14s} synthesizing ...", flush=True)
            try:
                row["synth"] = synthesize(
                    model, ROOT / rel,
                    _bench_out(rel) / "pipeline_synth" / model, emit_mode)
            except Exception as exc:  # noqa: BLE001
                row["synth"] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        (RESULTS / f"pipeline_{model}.result.json").write_text(json.dumps(row, indent=2))
        (RESULTS / f"pipeline_{model}.log").write_text(json.dumps(row, indent=2))
        sim_v = row["sim"]["verdict"]
        sy = row.get("synth", {})
        if "error" in sy or sim_v not in ("PASS", "SKIP"):
            failures.append(model)
        area = (f"comb-equiv {sy['comb_equiv']:7d} ({sy['comb_pct_ecp5_85']:5.1f}% 85F)  "
                f"DSP {sy['dsp']:4d}  FF {sy['ff']:6d}" if "comb_equiv" in sy
                else f"synth {sy.get('error', 'skipped')[:60]}")
        print(f"  {model:14s} sim {sim_v:5s}  {area}", flush=True)
    print(f"\n== {len(args or MODELS) - len(failures)} ok, {len(failures)} problem "
          f"({', '.join(failures) or 'none'}) ==  results -> evaluation/results/")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
