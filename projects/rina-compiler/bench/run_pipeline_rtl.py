"""Run the CompilerPipeline (RTL generation) over every extracted model.

    PYTHONPATH=. python bench/run_pipeline_rtl.py

For each bench with an extraction dump, runs the full Loom-Pipeline chain
(import -> ... -> optimize-arch -> lower-arch-rtl -> emit-verilog) and
writes  bench/<model>/out/pipeline_rtl/design.v  plus a stats line.
Failures are reported per model and don't stop the sweep.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compiler_pipeline import CompilerPipeline  # noqa: E402

MODELS = {
    "cnn_digits":   "bench/cnn_digits/graph",
    "cnn_ops":      "bench/cnn_ops/graph",
    "lut_digits":   "bench/lut_digits/graph",
    "jedi_p8x3f":   "bench/jedi_linear_official/graph_p8x3f",
    "jedi_p16x16f": "bench/jedi_linear_official/graph_p16x16f",
}


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    failures = []
    for name, rel in MODELS.items():
        bench_dir = root / rel
        out_dir = bench_dir.parent / "out" / "pipeline_rtl" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            result = CompilerPipeline(optimize=True, module_name=name, emit="sketch")(bench_dir)
            dt = time.time() - t0
            verilog = result.output
            (out_dir / "design.v").write_text(verilog)
            opt = result.task_results["optimize-arch"].metadata
            rtl = result.task_results["lower-arch-rtl"].output
            summary = result.task_results["emit-verilog"].metadata["summary"]
            stats = {
                "model": name, "seconds": round(dt, 1),
                "arch_vertices_before_opt": opt["vertices_before"],
                "arch_vertices_after_opt": opt["vertices_after"],
                "rtl_vertices": len(list(rtl.vertices)),
                "verilog_lines": verilog.count("\n"),
                "emit_summary": summary,
                "contracts": "all-pass",
            }
            (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
            print(f"  {name:14s} PASS  {dt:7.1f}s  arch {opt['vertices_before']}->"
                  f"{opt['vertices_after']}  rtl {stats['rtl_vertices']}  "
                  f"verilog {stats['verilog_lines']} lines", flush=True)
        except Exception as exc:  # noqa: BLE001 — sweep must finish
            dt = time.time() - t0
            failures.append(name)
            (out_dir / "error.txt").write_text(traceback.format_exc())
            print(f"  {name:14s} FAIL  {dt:7.1f}s  {type(exc).__name__}: "
                  f"{str(exc)[:200]}", flush=True)
    print(f"\n== {len(MODELS) - len(failures)} passed, {len(failures)} failed "
          f"({', '.join(failures) or 'none'}) ==")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
