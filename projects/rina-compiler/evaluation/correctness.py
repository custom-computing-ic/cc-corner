"""Whole-model correctness check for JEDI-linear p8x3f (evaluation tier, ALKAID venv).

    <alkaid-python> -m evaluation.correctness [N] [--report-only]

Compares, on N shared random inputs (default 8192):

    A. Keras HGQ model (the trained checkpoint)          -- GOLD
    B. Alkaid's own converted CombLogic                  -- known bit-exact to A
    C. Graphite-emitted CombLogic (Stage-7 bridge)       -- under test

Reports, for each pair: exact-match rate (bit-level), max/mean abs error,
and argmax (jet-class) agreement -- the metric that matters functionally.

Expectation: ALL THREE agree bit-for-bit. The faithful import (learned qint
profile, per-element edge quantizers, batchnorm-fused weights, RND half-adds,
exact value intervals) plus the honoured backend contracts make C exactly equal
to A and B. B vs A is the sanity anchor (alkaid convert already validated
0/655,360 mismatches).

Ported onto `preservation.harness`: the Keras gold predict, the two CombLogic
evaluations, and the pairwise metric computation are now harness calls
(H.keras_gold / H.comblogic_eval / H.compare). Divergence from the legacy
script: by default this now ASSERTS every pair is exact (exit 1 on any drift);
`--report-only` reproduces the legacy always-exit-0 behaviour (still writing
correctness_p8x3f.json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402

# Data resolved through the harness anchor (never __file__ -- this file moved out
# of bench/ into evaluation/). Same p8 checkpoint + out/ combs the legacy script
# read from bench/jedi_linear_official/.
OUT = H.JEDI / "out"
MODEL_KERAS = H.JEDI / "models" / (
    "3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras")
COMB_ALKAID = OUT / "3feat-perminv_p8_acc66.97" / "model" / "comb.json.gz"
COMB_GRAPHITE = OUT / "graphite_emit_p8x3f" / "rtl" / "model" / "comb.json.gz"

S, F, CLASSES = 8, 3, 5
SEED = 314


@H.guard_main
def main(argv):
    report_only = "--report-only" in argv
    pos = [a for a in argv if not a.startswith("-")]
    n_samples = int(pos[0]) if pos else 8192

    H.require("keras", "alkaid")

    rng = np.random.default_rng(SEED)
    # Inputs on a fixed-point grid inside Graphite's INPUT_QINT range (signed,
    # 4 int, 4 frac) so input quantisation is identity on the Graphite side; the
    # Keras/Alkaid side applies the model's own learned input quantiser
    # regardless (part of the function under test).
    x = rng.integers(-2 ** 7, 2 ** 7, size=(n_samples, S, F)) / 2.0 ** 4
    x = x.astype(np.float64)

    print(f"JEDI-linear p8x3f correctness harness — {n_samples} samples\n")

    gold = H.keras_gold(MODEL_KERAS, x, batch=2048)

    flat = x.reshape(n_samples, S * F)
    out_a = H.comblogic_eval(COMB_ALKAID, flat, backend="cxx")

    out_g = H.comblogic_eval(COMB_GRAPHITE, flat, backend="cxx")
    if out_g.shape[1] != gold.shape[1]:
        raise RuntimeError(f"output arity mismatch: graphite {out_g.shape} "
                           f"vs gold {gold.shape}")

    pairs = [
        ("B alkaid-comb vs A keras", out_a, gold),
        ("C graphite   vs A keras", out_g, gold),
        ("C graphite   vs B alkaid", out_g, out_a),
    ]
    results = []
    for name, a, b in pairs:
        rec = {"pair": name, **H.compare(a, b)}
        results.append(rec)
        print(f"{name:28} exact={rec['exact_match_rate']:8.4%}  "
              f"max|err|={rec['max_abs_err']:10.5f}  "
              f"mean|err|={rec['mean_abs_err']:9.6f}  "
              f"argmax-agree={rec['argmax_agreement']:8.4%}")

    (OUT / "correctness_p8x3f.json").write_text(json.dumps(
        {"n_samples": n_samples, "seed": SEED, "results": results}, indent=2))
    print(f"\nwritten {OUT / 'correctness_p8x3f.json'}")

    if report_only:
        return 0                     # legacy behaviour: always exit 0
    for rec in results:
        assert rec["exact_match_rate"] == 1.0, (
            f"{rec['pair']}: exact_match_rate={rec['exact_match_rate']} "
            f"(expected 1.0 — all pairs must agree bit-for-bit)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
