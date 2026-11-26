"""Numerical equivalence of the Arch-IR optimize chain, per real model.

    PYTHONPATH=. python bench/check_arch_equivalence.py

For every extracted model, runs the CompilerPipeline once (optimize=True),
takes the PRE-optimize Arch graph (task lower-op-arch) and the POST-optimize
graph (task optimize-arch), evaluates BOTH with the same reference evaluator
(emit.alkaid.evaluate_arch — the instrument the chain's bit-exactness tests
use) on the same random on-grid inputs, and demands exact equality.

This settles whether the chain's large vertex reductions are
semantics-preserving or over-pruning that schema contracts can't see.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compiler_pipeline import CompilerPipeline  # noqa: E402
from emit.alkaid import evaluate_arch  # noqa: E402

MODELS = {
    "cnn_digits":   ("bench/cnn_digits/graph", 32),
    "cnn_ops":      ("bench/cnn_ops/graph", 32),
    "lut_digits":   ("bench/lut_digits/graph", 32),
    "jedi_p8x3f":   ("bench/jedi_linear_official/graph_p8x3f", 8),
    "jedi_p16x16f": ("bench/jedi_linear_official/graph_p16x16f", 4),
}


def n_inputs(g) -> int:
    idx = [g.pmap[v]["buf_idx"] for v in g.vertices
           if g.pmap[v].get("_type") == "Input"]
    return max(idx) + 1 if idx else 0


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    failures = []
    for name, (rel, trials) in MODELS.items():
        t0 = time.time()
        try:
            result = CompilerPipeline(optimize=True, emit="sketch")(root / rel)
            pre = result.task_results["lower-op-arch"].output
            post = result.task_results["optimize-arch"].output
            n = n_inputs(pre)
            rng = np.random.default_rng(0)
            diffs = 0
            max_abs = 0.0
            for _ in range(trials):
                x = np.round(rng.uniform(-3, 3, n) * 16) / 16
                a = evaluate_arch(pre, x)
                b = evaluate_arch(post, x)
                if not np.array_equal(a, b):
                    diffs += 1
                    max_abs = max(max_abs, float(np.max(np.abs(a - b))))
            dt = time.time() - t0
            verdict = "EQUAL" if diffs == 0 else f"DIFF in {diffs}/{trials} (max|d|={max_abs:g})"
            print(f"  {name:14s} {verdict:34s} {dt:7.1f}s  "
                  f"arch {len(list(pre.vertices))}->{len(list(post.vertices))}  "
                  f"n_in={n} trials={trials}", flush=True)
            if diffs:
                failures.append(name)
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:14s} ERROR {type(exc).__name__}: {str(exc)[:180]}", flush=True)
            failures.append(name)
    print(f"\n== {len(MODELS) - len(failures)} equivalent, {len(failures)} failed "
          f"({', '.join(failures) or 'none'}) ==")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
