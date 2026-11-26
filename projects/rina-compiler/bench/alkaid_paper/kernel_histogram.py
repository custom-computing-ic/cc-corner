"""Histogram kernels from the Alkaid paper (Table V).

Paper benchmarks 128-256 in -> 8-32 bin. We sweep the corners + the middle:
(128, 8), (128, 32), (256, 8), (256, 32). Uses Alkaid's
``thermometer-code-counting`` histogram (the only kind in the lib).

Env: runs in ``~/.venvs/alkaid``. Invoked directly or via run_all.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from alkaid.trace import FVArray
from alkaid.trace.ops import histogram

from _common import run_and_report


def _build(n_bins: int):
    """Build the histogram kernel closure for `n_bins` equal-width bins."""
    def fn(inp):
        """Trace the histogram op on the symbolic input `inp`."""
        # range=(0, 256) matches the 8-bit unsigned input domain
        counts, _ = histogram(inp, bins=n_bins, range=(0.0, 256.0))
        return counts
    return fn


def main() -> list[dict]:
    """Sweep the histogram corners (128/256 inputs × 8/32 bins); return the
    per-kernel result dicts."""
    print("=" * 72)
    print("  Histograms (paper Table V) — 8b inputs, equal-width bins")
    print("=" * 72)
    results = []
    for n_in in (128, 256):
        for n_bins in (8, 32):
            name = f"hist_{n_in}in_{n_bins}bin"
            inp = FVArray.new((n_in,)).quantize(0, 8, 0).as_new()
            results.append(run_and_report(name, _build(n_bins), inp))
    return results


if __name__ == "__main__":
    main()
