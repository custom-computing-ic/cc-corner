"""
Alkaid side of the transformer comparison (run in the ALKAID venv):

    ~/.venvs/alkaid/bin/python bench/transformer_jsc/alkaid_side.py

1. Builds a seeded single-head HGQ2 transformer block at the bench dims
   (S=16 particles, F=16 features, d=8, FFN 16, 5 classes) — same topology
   as run_transformer.py's Op-IR graph. Weights are HGQ2-quantised but
   UNTRAINED (seeded init): both tools see the identical bit-patterns, so
   the comparison is internally fair; absolute LUTs are not paper numbers.
2. Saves the .keras, runs `alkaid convert` (the JEDI-bench path) and
   captures Alkaid's own metadata: predicted LUTs, latency, reg bits,
   bit-exactness check.
3. Dumps quantised kernels + per-tensor kif widths to out/graph/ so the
   Graphite side can cost the same weights.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

S, F, D, K_PROJ, FFN, CLASSES = 16, 16, 8, 4, 16, 5
SEED = 42


def build_model(variant: str = "transformer"):
    """Build a seeded (untrained) HGQ2 single-head block at the bench dims.

    Args:
        variant: 'transformer' (QMultiHeadAttention) or 'linformer'
            (QLinformerAttention with the sequence-axis projection).

    Returns:
        the built Keras model with its quantisers primed by a forward pass.
    """
    import keras
    from hgq.layers import (QAdd, QDense, QLinformerAttention,
                            QMultiHeadAttention, QSum)

    keras.utils.set_random_seed(SEED)
    inp = keras.Input(shape=(S, F), name="pf_input")
    h0 = QDense(D, name="embed")(inp)
    if variant == "linformer":
        # HGQ2 Linformer: sequence axis projected S -> K_PROJ by _lin_k/v_proj
        # (kernel [S, K_PROJ], no bias) BEFORE the k/v dense projections.
        att = QLinformerAttention(num_heads=1, lin_kv_proj_dim=K_PROJ,
                                  key_dim=D, name="mha")(h0, h0)
    else:
        att = QMultiHeadAttention(num_heads=1, key_dim=D, name="mha")(h0, h0)
    res1 = QAdd(name="res1")([att, h0])
    ff1 = QDense(FFN, activation="relu", name="ffn1")(res1)
    ff2 = QDense(D, name="ffn2")(ff1)
    res2 = QAdd(name="res2")([ff2, res1])
    pooled = QSum(axes=1, name="pool")(res2)   # sum over particles
    logits = QDense(CLASSES, name="head")(pooled)
    model = keras.Model(inp, logits, name=f"jsc_{variant}_s16")
    # Build quantisers by running a forward pass.
    model(np.random.default_rng(SEED).standard_normal((64, S, F)).astype("float32"))
    return model


def dump_kernels(model, out_dir: Path) -> None:
    """Quantised kernels + kif widths per QDense (incl. MHA's internal denses)."""
    import keras

    out_dir.mkdir(exist_ok=True)
    spec: dict = {"dims": {"S": S, "F": F, "D": D, "FFN": FFN,
                           "CLASSES": CLASSES}, "layers": {}}

    def to_np(x):
        """Convert a keras tensor to a numpy array."""
        return keras.ops.convert_to_numpy(x)

    def record(name, layer):
        """Save `layer`'s quantised kernel (+ bias) as .npy and note its shape."""
        qk = to_np(layer.qkernel)
        qb = to_np(layer.qbias) if layer.qbias is not None else None
        np.save(out_dir / f"{name}.kernel.npy", qk)
        if qb is not None:
            np.save(out_dir / f"{name}.bias.npy", qb)
        spec["layers"][name] = {"kernel_shape": list(qk.shape),
                                "has_bias": qb is not None}

    for lname in ("embed", "ffn1", "ffn2", "head"):
        record(lname, model.get_layer(lname))
    mha = model.get_layer("mha")
    for sub, attr in (("mha_q", "query_dense"), ("mha_k", "key_dense"),
                      ("mha_v", "value_dense"), ("mha_o", "output_dense")):
        record(sub, getattr(mha, f"_{attr}", None) or getattr(mha, attr))
    if hasattr(mha, "_lin_k_proj"):   # linformer sequence projections [S, K_PROJ]
        record("mha_ek", mha._lin_k_proj)
        record("mha_ev", mha._lin_v_proj)

    (out_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    print(f"kernels dumped to {out_dir}/")


def convert(model_path: Path, out_dir: Path) -> dict:
    """Run `alkaid convert` on the saved .keras and capture its metadata.

    Args:
        model_path: the saved .keras model.
        out_dir: where `alkaid convert` writes its RTL project + metadata.

    Returns:
        dict with predicted LUTs, latency, reg bits, clock/part, the bit-exact
        mismatch check, and compile seconds — or {"ok": False, "error": ...}.
    """
    alkaid_bin = str(Path(sys.executable).parent / "alkaid")
    t0 = time.perf_counter()
    cmd = [alkaid_bin, "convert", str(model_path), str(out_dir),
           "--flavor", "verilog", "--latency-cutoff", "5"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print("alkaid convert FAILED\n", res.stderr[-2000:])
        return {"ok": False, "error": res.stderr[-2000:]}
    meta = json.loads((out_dir / "metadata.json").read_text())
    mm_p = out_dir / "mismatches.json"
    mism = json.loads(mm_p.read_text()) if mm_p.exists() else None
    return {"ok": True, "predicted_LUTs": meta["cost"],
            "latency_cycles": meta["latency"], "reg_bits": meta["reg_bits"],
            "clock_period_ns": meta.get("clock_period"),
            "part_name": meta.get("part_name"),
            "bit_exact_check": mism, "compile_seconds": round(dt, 1)}


def main(variant: str = "transformer") -> int:
    """Build + save the model, dump kernels, run `alkaid convert`, and write
    the alkaid_result JSON. Returns 0 on a successful convert, else 1."""
    # transformer keeps the original (committed) artefact names; other
    # variants get suffixed paths alongside.
    sfx = "" if variant == "transformer" else f"_{variant}"
    model = build_model(variant)
    model.summary()
    model_path = OUT / f"jsc_{variant}_s16.keras"
    model.save(model_path)
    print(f"saved {model_path}")

    dump_kernels(model, OUT / f"graph{sfx}")

    result = convert(model_path, OUT / f"alkaid_convert{sfx}")
    (OUT / f"alkaid_result{sfx}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    variant = "transformer"
    if "--variant" in sys.argv:
        variant = sys.argv[sys.argv.index("--variant") + 1]
    if variant not in ("transformer", "linformer"):
        print(f"unknown variant {variant!r}; use transformer|linformer")
        sys.exit(2)
    sys.exit(main(variant))
