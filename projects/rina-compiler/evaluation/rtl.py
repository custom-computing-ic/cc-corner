"""RTL-level correctness for JEDI-linear p8x3f (evaluation tier, ALKAID venv).

    <alkaid-python> -m evaluation.rtl [N] [--report-only]

Simulates the GRAPHITE-EMITTED VERILOG itself: rebuilds the Alkaid RTLModel from
the emitted CombLogic, verilates the emulator, and runs N samples through the
SIMULATED Verilog, comparing against the Keras HGQ gold. This closes the last gap
in the chain: Keras == ALIR program (reference interpreter, proven bit-exact) ==
the actual emitted RTL.

Expectation: 100% exact match, max|err| 0.0 (4096 samples).

Ported onto preservation.harness: the RTLModel rebuild + verilate + macOS binder
fixups + predict (the flow the legacy script carried inline — there is no
rtl_probe.py) is now H.rtlmodel_predict; the Keras gold predict is H.keras_gold;
the exact-match / max-err / argmax metrics are H.compare. The emitted-RTL project
dir + trained checkpoint resolve through H.JEDI (the file moved out of bench/, so
__file__ can no longer anchor the data). The input construction (seed 314,
fixed-point grid inside Graphite's input qint range) is unchanged from the legacy
script. Divergence from legacy: by default this now ASSERTS the RTL is bit-exact
to Keras (exit 1 on any drift); `--report-only` reproduces the legacy
always-exit-0 behaviour (still writing correctness_rtl_p8x3f.json). The inline
compile/sim timings are now inside H.rtlmodel_predict and are dropped from the
result — they were never a verdict input.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root
from preservation import harness as H                             # noqa: E402

# Data resolved through the harness anchor (never __file__ -- this file moved out
# of bench/ into evaluation/). Same p8 checkpoint + emitted-RTL project the legacy
# script read from bench/jedi_linear_official/.
OUT = H.JEDI / "out"
MODEL_KERAS = H.JEDI / "models" / (
    "3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras")
RTL_DIR = OUT / "graphite_emit_p8x3f" / "rtl"

S, F = 8, 3
SEED = 314


@H.guard_main
def main(argv):
    """Rebuild + verilate the emitted Verilog, run `n_samples` through the
    simulated RTL, and compare against the Keras gold; write
    correctness_rtl_p8x3f.json.

        argv: [n_samples] [--report-only]

    Default asserts the RTL is bit-exact to Keras (exit 1 on drift). Returns 2
    (via H.require) if the alkaid venv / keras / verilator is missing.
    """
    report_only = "--report-only" in argv
    pos = [a for a in argv if not a.startswith("-")]
    n_samples = int(pos[0]) if pos else 4096

    H.require("keras", "verilator", "alkaid")

    # Inputs on a fixed-point grid inside Graphite's INPUT_QINT range (signed,
    # 4 int, 4 frac) so input quantisation is identity on the Graphite side; the
    # Keras/RTL side applies the model's own learned input quantiser regardless.
    rng = np.random.default_rng(SEED)
    x = rng.integers(-2 ** 7, 2 ** 7, size=(n_samples, S, F)) / 2.0 ** 4

    gold = H.keras_gold(MODEL_KERAS, x, batch=2048)

    # Rebuild the Alkaid RTLModel under out/graphite_emit_p8x3f/rtl, verilate it,
    # and run the flat (n, S*F) batch through the simulated Verilog.
    rtl = H.rtlmodel_predict(RTL_DIR, x.reshape(n_samples, S * F))

    metrics = H.compare(rtl, gold)
    result = {
        "n_samples": n_samples, "seed": SEED, "backend": "verilator RTL sim",
        "exact_match_rate": metrics["exact_match_rate"],
        "max_abs_err": metrics["max_abs_err"],
        "mean_abs_err": metrics["mean_abs_err"],
        "argmax_agreement": metrics["argmax_agreement"],
    }
    print(json.dumps(result, indent=2))
    (OUT / "correctness_rtl_p8x3f.json").write_text(json.dumps(result, indent=2))

    if report_only:
        return 0                     # legacy behaviour: always exit 0
    exact = result["exact_match_rate"]
    assert exact == 1.0, (
        f"RTL vs Keras exact_match_rate={exact} (expected 1.0 — the emitted "
        f"Verilog must be bit-exact to the Keras gold)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
