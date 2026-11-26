"""Graphite-emitted CombLogic vs the KERAS GOLD through Alkaid's REFERENCE
(Python) ALIR interpreter — model-anchored evaluation tier, ported onto
preservation.harness.

    <alkaid-python> -m evaluation.correctness_py [N] [--report-only]

The C++ bytecode interpreter mis-executes/crashes on several legal-but-out-of-
distribution constructs the Graphite bridge emits (wide MUL operand qints,
widening quantizes — see wiki notes); the pure-Python interpreter is the
authoritative op semantics, so bit-exactness is measured through it
(H.comblogic_eval backend='python', per-sample). Slower (~1-2 s/sample on the
186k-op JEDI program), hence a smaller default N than the C++ harness.

Expected on the p8x3f model: exact_match_rate 1.0 (256/256) via the python
reference interp. The shared plumbing (Keras gold subprocess bridge, the
per-sample CombLogic eval, the exact-agreement stats, the result.json compare)
is the harness; the trained-checkpoint/comb resolution, the seed-314 on-grid
input construction, and the result.json verdict are this check's own.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402

# The p8x3f trained checkpoint + the Graphite-emitted CombLogic, resolved through
# H.JEDI (the file moved out of bench/, so never __file__). Same filenames the
# original bench/jedi_linear_official/verify_correctness_py.py read.
MODEL_KERAS = H.JEDI / "models" / (
    "3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras")
COMB_GRAPHITE = H.JEDI / "out" / "graphite_emit_p8x3f" / "rtl" / "model" / "comb.json.gz"

S, F = 8, 3
SEED = 314


@H.guard_main
def main(argv):
    """Compare the Graphite-emitted CombLogic against the Keras gold through
    Alkaid's Python reference interpreter on `n_samples`; write
    correctness_py_p8x3f.json. Default asserts exact_match_rate == 1.0;
    --report-only skips the assert and returns 0 like the legacy script."""
    report_only = "--report-only" in argv
    pos = [a for a in argv if a != "--report-only"]
    n_samples = int(pos[0]) if pos else 256

    H.require("keras", "alkaid")

    # Seed-314 on-grid inputs: int(-2^7, 2^7) / 2^4 over (n_samples, S, F). Kept
    # verbatim from the original — the check's own input construction.
    rng = np.random.default_rng(SEED)
    x = rng.integers(-2 ** 7, 2 ** 7, size=(n_samples, S, F)) / 2.0 ** 4

    # Keras gold (batch=1024), computed in-process or via the alkaid subprocess
    # by H.keras_gold; the model expects the (n, S, F) shape.
    gold = H.keras_gold(MODEL_KERAS, x, batch=1024)

    # Graphite comb through the PYTHON reference interpreter, per-sample on the
    # flattened (n_samples, S*F) inputs — the only interpreter path that survives
    # the wide-MUL / widening-quantize ops.
    flat = x.reshape(n_samples, S * F)
    t0 = time.perf_counter()
    ours = H.comblogic_eval(COMB_GRAPHITE, flat, backend="python")
    dt = time.perf_counter() - t0

    result = {
        "n_samples": n_samples,
        "seed": SEED,
        "interpreter": "python (alkaid reference)",
        **H.compare(ours, gold),
        "seconds": round(dt, 1),
    }
    print(json.dumps(result, indent=2))
    (H.JEDI / "out" / "correctness_py_p8x3f.json").write_text(json.dumps(result, indent=2))

    if not report_only:
        assert result["exact_match_rate"] == 1.0, \
            f"exact_match_rate {result['exact_match_rate']} != 1.0"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
