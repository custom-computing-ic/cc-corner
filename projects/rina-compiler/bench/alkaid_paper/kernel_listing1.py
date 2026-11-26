"""Listing 1 from the Alkaid paper (FPL '26 §V-C).

Verbatim from the PDF — a Pythonic NumPy dataflow combining quantization,
ReLU, broadcasting, lookup (sin), max-of-stack (MUX), CMVM, einsum,
argsort, and gather. Demonstrates Alkaid's ability to compile arbitrary
static NumPy code into RTL, not just NN layers.

Input: unsigned 8-bit integers, shape **(16, 4)**.

Note on the paper: the comment at line 1 says ``# x[16,4]`` while the
example at line 14 writes ``FVArray.new((8,4))``. We worked out the
broadcasting and only (16, 4) lets the final expression at line 12
broadcast — at (8, 4) the rightmost addend collapses to shape (2, 2)
which is incompatible with the (2, 4, 2) intermediate. So the comment
is right and the example shape is a typo. Filed for the wiki.

Env: runs in ``~/.venvs/alkaid``. Invoked directly or via run_all.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from alkaid.trace import FVArray
from alkaid.trace.ops import quantize  # noqa: F401  (loaded transitively)

from _common import run_and_report


def operation(x):
    """Verbatim Listing 1 from the paper §V-C."""
    a = np.maximum(x, 0)
    b = x[:, 1::2].T
    c = np.round(np.sin(b) * np.pi)
    d = np.repeat(c, 2, axis=0) * 3 + 4
    e = np.max(np.stack([d, -d * 2], axis=0), axis=0)
    f = c @ e.T
    g = np.einsum('ij,kj->ik', c, d)
    h = np.sum(g, axis=0)
    idx = np.argsort(h)[:2]
    j = h[idx].ravel()
    return j[None] + f[..., None] + a[-2::-4, :2]


def main() -> dict:
    """Trace Listing 1 at input shape (16, 4) and report its metrics dict."""
    print("=" * 72)
    print("  Listing 1 — paper §V-C custom NumPy dataflow")
    print("=" * 72)
    inp = FVArray.new((16, 4)).quantize(0, 8, 0).as_new()
    return run_and_report("listing1_dataflow", operation, inp)


if __name__ == "__main__":
    main()
