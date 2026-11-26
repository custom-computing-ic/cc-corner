"""
Per-channel audit of every layer's learned input-quantizer kif, v1 checkpoint
vs v2: proves that ONLY the named layers changed, and only their int bits
(k and f bit-identical everywhere, i bit-identical on non-widened layers and
elements). Writes bench/cnn_digits_v2/out/kif_audit.json.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/cnn_digits_v2/kif_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "cnn_digits" / "models" / "cnn_digits.keras"
V2 = HERE / "models" / "cnn_digits_v2.keras"
OUT = HERE / "out"

WIDENED = {"pool", "conv2", "head"}     # must match make_v2.py::WIDEN


def kifs(path):
    import keras
    model = keras.models.load_model(path)
    out = {}
    for l in model.layers:
        iq = getattr(l, "iq", None)
        if iq is None:
            continue
        q = iq.quantizer
        k, i, f = (np.asarray(keras.ops.convert_to_numpy(t)).astype(int)
                   for t in q.kif)
        out[l.name] = (k, i, f)
    return out


def main() -> int:
    import hgq  # noqa: F401

    a, b = kifs(V1), kifs(V2)
    assert a.keys() == b.keys()
    audit = {}
    ok = True
    for name in a:
        (k0, i0, f0), (k1, i1, f1) = a[name], b[name]
        ent = {
            "kif_shape": list(k0.shape),
            "k_identical": bool((k0 == k1).all()),
            "f_identical": bool((f0 == f1).all()),
            "i_identical": bool((i0 == i1).all()),
        }
        if k0.size <= 40:      # per-channel detail for the small quantizers
            ent["k"] = k0.ravel().tolist()
            ent["i_v1"] = i0.ravel().tolist()
            ent["i_v2"] = i1.ravel().tolist()
            ent["f"] = f0.ravel().tolist()
        else:                  # conv1's per-element 8x8 grid: summarize
            ent["i_v1_minmax"] = [int(i0.min()), int(i0.max())]
            ent["i_v2_minmax"] = [int(i1.min()), int(i1.max())]
            ent["f_minmax"] = [int(f0.min()), int(f0.max())]
        ok &= ent["k_identical"] and ent["f_identical"]
        if name in WIDENED:
            ent["expected_change"] = "int bits widened (i_v2 >= i_v1)"
            ok &= bool((i1 >= i0).all())
        else:
            ent["expected_change"] = "none"
            ok &= ent["i_identical"]
        audit[name] = ent
    audit["_pass"] = ok
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kif_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
