"""
Test-set accuracy of the v1 vs v2 cnn_digits checkpoints on the SAME split
(``idx_test`` from bench/cnn_digits/data/digits.npz) + full-split argmax
agreement between the two models. Writes bench/cnn_digits_v2/out/accuracy.json.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/cnn_digits_v2/eval_accuracy.py

v2 only widens int bits of activation quantizers, so any input whose
activations never wrapped in v1 gets an IDENTICAL v2 output; the two models
can only differ on inputs that overflowed a v1 quantizer. The argmax
agreement count measures exactly how many test digits that was.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "cnn_digits" / "models" / "cnn_digits.keras"
V2 = HERE / "models" / "cnn_digits_v2.keras"
DATA = HERE.parent / "cnn_digits" / "data" / "digits.npz"
OUT = HERE / "out"


def main() -> int:
    import hgq  # noqa: F401
    import keras

    d = np.load(DATA)
    x, y = d["x"][d["idx_test"]], d["y"][d["idx_test"]]

    res = {"n_test": int(len(y)), "split": "idx_test (shared with v1)"}
    logits = {}
    for tag, path in (("v1", V1), ("v2", V2)):
        model = keras.models.load_model(path)
        lg = model.predict(x, verbose=0)
        logits[tag] = lg
        acc = float((lg.argmax(1) == y).mean())
        res[f"{tag}_test_acc"] = acc
    res["delta_v2_minus_v1"] = res["v2_test_acc"] - res["v1_test_acc"]
    same = logits["v1"].argmax(1) == logits["v2"].argmax(1)
    ident = np.all(logits["v1"] == logits["v2"], axis=1)
    res["argmax_agreement"] = float(same.mean())
    res["n_argmax_disagree"] = int((~same).sum())
    res["n_logits_identical"] = int(ident.sum())
    res["n_logits_differ"] = int((~ident).sum())

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "accuracy.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
