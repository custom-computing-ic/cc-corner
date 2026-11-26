"""Shared helpers for the Alkaid-paper kernel reproductions.

Env: runs in ``~/.venvs/alkaid`` (imports ``alkaid.trace`` / ``alkaid.codegen``).

Each kernel script ends by calling ``run_and_report(...)`` to:
- trace its FVArray-symbolic operation
- write a Verilog project (with default latency_cutoff=5)
- save the optimised ALIR to JSON.GZ
- print a one-line summary with cost + latency from Alkaid's perf model
- return a result dict for the aggregator

Outputs go under ``bench/alkaid_paper/out/<kernel_name>/``.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

OUT_ROOT = Path(__file__).resolve().parent / "out"


def run_and_report(
    name: str,
    fn: Callable[[Any], Any],
    inp,
    *,
    flavor: str = "verilog",
    latency_cutoff: int = 5,
) -> dict:
    """Trace, codegen, report. Returns a metrics dict.

    Args:
        name: Output sub-directory + report label.
        fn: callable(inp) -> FVArray output (the kernel).
        inp: FVArrayInput symbolic input the kernel operates on.
        flavor: 'verilog', 'vhdl', or one of the HLS flavors.
        latency_cutoff: pipeline-stage budget (default 5; same as docs).

    Returns:
        metrics dict — op count, predicted LUT cost, design latency, trace/write
        timings, and the output dir.
    """
    from alkaid.trace import trace
    from alkaid.codegen import RTLModel, HLSModel

    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    out = fn(inp)
    comb = trace(inp, out)
    t_trace = time.perf_counter() - t0

    t1 = time.perf_counter()
    if flavor in ("verilog", "vhdl"):
        model = RTLModel(comb, str(out_dir / "rtl"),
                         flavor=flavor, latency_cutoff=latency_cutoff)
    else:
        model = HLSModel(comb, str(out_dir / "hls"), flavor=flavor)
    model.write()
    t_write = time.perf_counter() - t1

    # `RTLModel.write()` already saves comb.json.gz under the project dir.
    # The analytical perf model emits per-op cost/latency; aggregate them.
    cost = sum(float(o.cost) for o in comb.ops if hasattr(o, "cost"))
    # Latency: tuple (lo, hi) per op; design latency is the longest path,
    # which the RTL pipeliner reports through the project's metadata.json.
    meta_path = out_dir / "rtl" / "metadata.json"
    latency_design = None
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        latency_design = meta.get("latency") or meta.get("pipeline_latency")

    n_ops = len(comb.ops)
    result = {
        "name": name,
        "flavor": flavor,
        "n_ops": n_ops,
        "predicted_cost_LUT": round(cost, 1),
        "latency_design_cycles": latency_design,
        "trace_seconds": round(t_trace, 3),
        "write_seconds": round(t_write, 3),
        "out_dir": str(out_dir),
    }
    print(f"  {name:<28}  ops={n_ops:>5}  "
          f"cost={result['predicted_cost_LUT']:>10}  "
          f"lat={latency_design}  "
          f"trace={result['trace_seconds']}s  write={result['write_seconds']}s")
    return result
