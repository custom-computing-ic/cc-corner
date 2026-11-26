"""Sorting-network kernels from the Alkaid paper (Table V).

The paper benchmarks Batcher and Bitonic sorters at 64-128 elements x 8-bit.
We reproduce 16/32/64/128 element sizes for both kinds — 128 is the paper's
upper end; smaller sizes show the resource-scaling shape.

Env: runs in ``~/.venvs/alkaid``. Invoked directly or via run_all.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from alkaid.trace import FVArray
from alkaid.trace.ops import sort

from _common import run_and_report


def _build(n: int, kind: str):
    """Build the sort kernel closure (kind = 'batcher' | 'bitonic')."""
    def fn(inp):
        """Trace the sort op on the symbolic input `inp`."""
        return sort(inp, kind=kind)
    return fn


def main() -> list[dict]:
    """Sweep Batcher + Bitonic sorters at 16/32/64/128 elements; return the
    per-kernel result dicts."""
    print("=" * 72)
    print("  Sorting networks (paper Table V) — Batcher + Bitonic, 8b inputs")
    print("=" * 72)
    results = []
    for kind in ("batcher", "bitonic"):
        for n in (16, 32, 64, 128):
            name = f"sort_{kind}_{n}x8b"
            inp = FVArray.new((n,)).quantize(0, 8, 0).as_new()
            results.append(run_and_report(name, _build(n, kind), inp))
    return results


if __name__ == "__main__":
    main()
