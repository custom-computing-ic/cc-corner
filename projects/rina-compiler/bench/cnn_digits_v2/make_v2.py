"""
Produce the OVERFLOW-SAFE v2 variant of the trained cnn_digits checkpoint —
same weights, same frac bits, same signedness; only the INT BITS of the named
layers' learned INPUT quantizers (`layer.iq`) are widened so they can never
overflow their producers' true ranges.

RUN WITH THE ALKAID VENV (one shot, v1 -> final v2):
    ~/.venvs/alkaid/bin/python bench/cnn_digits_v2/make_v2.py

WHY: the v1 model learned activation quantizers NARROWER than their
producers' true ranges, so they WRAP at runtime (HGQ overflow_mode='WRAP').
Faithful — but Alkaid's optimize() mis-wraps overflowing Quantizes
(OQ-da-002, docs/alkaid-upstream-issues.md issue 2), so graphite quarantines
every kernel containing one onto the baseline multiplier emit, and the
multipliers blow the ECP5's DSP budget (measured 214-472 MULT18 vs 156).
Widening the int bits removes the hazard and changes the function ONLY on
inputs that would have wrapped. No retraining.

MECHANISM (hgq 0.1.9): each datalane quantizer is a
hgq.quantizer.internal.fixed_point_quantizer.FixedPointQuantizerKIF reached
as ``layer.iq.quantizer``. Its kif comes from three keras weights built in
``build()``:
    _k  uint8, non-trainable      (signedness; k property casts it)
    _i  float, non-trainable in WRAP mode (i property = round_conv(_i);
                                   WRAP-mode training assigns it the traced
                                   running max, so it is already integral)
    _f  float, trainable          (f property = round_conv(_f))
The effective int bits are ``round_conv(_i)``, so the patch is a plain
``_i.assign(maximum(_i, needed_i))`` per channel: channels already at or
above the target keep their exact raw value (bit-identical kif), widened
channels land exactly on the integer target. ``_f`` and ``_k`` are not
touched (k is verified to already satisfy needed_k=1: all these quantizers
are signed).

WIDENING SPEC — the FIXPOINT of iterating graphite's wrap scan
(bench/cnn_digits/widen_scan.py, heterograph env) against the re-extracted
graph, widen -> re-extract -> re-scan (rule: i_c <- max(i_c, needed_i)),
PLUS one final carve-safe bump for `head`:

    round 1 (v1 graph):      pool 6, conv2 4, head 6 applied
    round 2:                 conv2 -> 6, head -> 8 (pool re-reported at
                             needed_i=4 < 6: no-op — see artifact note)
    round 3:                 head -> 9
    round 4:                 scan fixpoint (only the two artifacts remain)
    round 5 (carve-safe):    head -> 14. The whole-graph scan tracks TRUE
        intervals (head's producer range tops at 265.004 -> i=9), but the
        emitter's per-kernel quarantine guard sees the head block's input
        declared at conv2's ACC ENVELOPE box (s13.16, +/-8192 — Gather-cut
        inputs get no interval continuation), so with i=9 the head kernel
        (320 multiplier cells, the DSP-dominant one: measured v1 f36_da =
        356 cells -> 214 MULT18 vs 156 available) stayed quarantined.
        head_i = acc_i + 1 = 14 covers RND(f16 -> f4) of the declared box
        (the +1 absorbs the half-LSB pre-add hitting exactly 2^13), after
        which EVERY multiplier-bearing kernel DA-optimizes: 0 multiplier
        cells in the whole design. A graphite-side fix (interval
        continuation through Gather cuts) would let head relax to 9.

    final targets: pool 6, conv2 6, head 14   (k=1 already held everywhere)

NOTE — conv1 IS reported by widen_scan but is NOT widened here, by design:
its entry (needed_i=9) measures conv1's per-element iq (i <= 1) against the
ASSUMED s8.8 qint that ir/graph_import.py stamps on the Input vertex
(interval [-256, 256)) — a phantom range: the real input domain is [0, 1]
(digits.npz) and inputs are drawn on conv1's own grid (the p16 convention).
In the emitted design conv1's iq is carved into its OWN block (u1) holding
nothing but the Quantize — zero multipliers — so even when the OQ-da-002
guard quarantines it onto the baseline emit, the DSP cost is zero and the
baseline reproduces HGQ wrap semantics exactly. Widening conv1 to i=9 would
instead size every downstream accumulator for +/-512 inputs that cannot
occur and defeat the purpose of v2. The kernels that DO carry multipliers
(conv1/conv2 MatMul segments, the head block) are exactly the ones freed by
widening pool/conv2/head. Second scan artifact, also not actionable: the
scan's residual `pool` entry (14 scalars, needed_i=4 < the already-widened
i=6) flags boxes that lower/op_to_arch.py::narrow_x derives from the tracked
VALUE interval, where the RND half-LSB pre-add overshoots the box by less
than one LSB and the subsequent floor provably lands back inside — no
runtime wrap, and invariant under any checkpoint widening. Both artifacts
are certified numerically in out/scan_final.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V1_MODEL = HERE.parent / "cnn_digits" / "models" / "cnn_digits.keras"
V2_MODEL = HERE / "models" / "cnn_digits_v2.keras"
OUT = HERE / "out"

# Fixpoint widening targets: layer name -> minimum int bits (needed_k == 1
# for all three; verified already satisfied, never assigned).
WIDEN: dict[str, int] = {
    "pool": 6,
    "conv2": 6,
    "head": 14,   # scan fixpoint is 9; 14 is CARVE-SAFE (see docstring)
}


def main() -> int:
    import hgq  # noqa: F401  (registers the HGQ keras serializables)
    import keras

    model = keras.models.load_model(V1_MODEL)

    # ---- snapshot EVERY layer's effective kif before patching --------------
    def kif_of(layer):
        q = layer.iq.quantizer
        return tuple(np.asarray(keras.ops.convert_to_numpy(t)).copy()
                     for t in q.kif)

    before = {l.name: kif_of(l) for l in model.layers
              if getattr(l, "iq", None) is not None}
    w_before = {w.path: np.asarray(keras.ops.convert_to_numpy(w)).copy()
                for w in model.weights}

    # ---- patch: _i <- max(_i, needed_i) per channel -------------------------
    log: dict[str, dict] = {}
    patched_vars: set[int] = set()
    for name, needed_i in WIDEN.items():
        layer = model.get_layer(name)
        q = layer.iq.quantizer                      # FixedPointQuantizerKIF
        assert type(q).__name__ == "FixedPointQuantizerKIF", type(q).__name__
        assert q.overflow_mode == "WRAP", q.overflow_mode
        raw_i = np.asarray(keras.ops.convert_to_numpy(q._i))
        raw_k = np.asarray(keras.ops.convert_to_numpy(q._k))
        # needed_k == 1: quantizer must be signed — verify, never assign
        assert (raw_k == 1).all(), f"{name}: iq not signed everywhere: {raw_k}"
        new_i = np.maximum(raw_i, float(needed_i))
        q._i.assign(new_i.astype(raw_i.dtype))
        patched_vars.add(id(q._i))
        log[name] = {
            "needed_i": needed_i,
            "i_before": raw_i.ravel().tolist(),
            "i_after": new_i.ravel().tolist(),
        }

    # ---- verify: read back effective kif ------------------------------------
    after = {l.name: kif_of(l) for l in model.layers
             if getattr(l, "iq", None) is not None}
    for name, (k0, i0, f0) in before.items():
        k1, i1, f1 = after[name]
        assert (k1 == k0).all(), f"{name}: k changed"
        assert (f1 == f0).all(), f"{name}: f changed"
        if name in WIDEN:
            assert (i1 >= WIDEN[name]).all(), \
                f"{name}: i {i1.ravel()} below target {WIDEN[name]}"
            assert (i1 >= i0).all(), f"{name}: i shrank"
        else:
            assert (i1 == i0).all(), f"{name}: untouched layer's i changed"

    # every weight except the patched _i variables must be bit-identical
    for w in model.weights:
        if id(w) in patched_vars:
            continue
        cur = np.asarray(keras.ops.convert_to_numpy(w))
        assert (cur == w_before[w.path]).all(), f"weight changed: {w.path}"

    V2_MODEL.parent.mkdir(parents=True, exist_ok=True)
    model.save(V2_MODEL)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "make_v2.json").write_text(json.dumps(
        {"v1": str(V1_MODEL), "v2": str(V2_MODEL), "widen": log}, indent=2))
    print(json.dumps(log, indent=2))
    print(f"saved {V2_MODEL}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
