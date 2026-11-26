"""Validate the CNN-ops extraction dump against the trained Keras model — the
contract Graphite's ``ir/graph_import.py`` needs for the three NEW ops:
conv ``padding='same'``, ``avgpool``, ``leakyrelu``. Writes
bench/cnn_ops/out/trace_check.json.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/cnn_ops/trace_check.py

Four sections, (a)(b)(c) all must pass; (d) is the measured-semantics report:

(a) ALKAID TRACE. Trace the saved .keras through Alkaid (trace_model + trace,
    the same path `alkaid convert` takes) and compare Alkaid's pure-Python
    CombLogic interpreter against ``model.predict`` on quantizer-grid inputs.
    Requires max|err| == 0.0 exactly. This says the checkpoint itself is a
    faithful fixed-point function — anything Graphite gets wrong afterwards is
    Graphite's, not the model's.

    Alkaid handles 'same'-padded conv and QAvgPool2D out of the box
    (`ReplayConv`; `ReplayPool` via hgq's `_QPool` plugin, which lists
    `hgq.layers.QAvgPool2D`). Its LeakyReLU path is BROKEN for rank > 2 inputs
    — see `_FixedReplayLeakyReLU` below, which re-registers a corrected handler
    for the duration of this check.

(b) KIF GRANULARITY. The folding-critical property: the activation quantizers
    crossing each layer boundary must be LANE-UNIFORM. `pool` and `conv2` iq
    must be broadcastable from (1, 1, 1, C) (per channel, constant over H and
    W); `head` iq must be per-tensor; `act1` (plain keras LeakyReLU) and `flat`
    must carry no quantizer at all, which is why `pool`'s per-channel iq is the
    thing that keeps conv1's output lane-uniform.

(c) DUMP REPLAY. Reload graph.json + kernels.npz and run an independent numpy
    forward pass against ``model.predict`` on the same inputs. Extended beyond
    cnn_digits with: same-padding im2col using Keras' ASYMMETRIC split, average
    pooling by the dump's exact `count`, and LeakyReLU by the dump's `alpha`.

(d) MEASURED OP SEMANTICS — the three facts Graphite's lowering depends on,
    each determined EMPIRICALLY (searched / compared numerically), not cited
    from the formula:
      d1  conv1's 'same' pad_before/pad_after per spatial axis,
      d2  whether AveragePooling2D 'valid' divides by exactly ph*pw,
      d3  whether LeakyReLU is exactly ``x > 0 ? x : alpha*x`` at x=0 too.

INPUT DRAWING. Samples are drawn so every pixel sits on its OWN learned input
quant grid within its own range, making conv1's input quantizer a no-op and
removing it as a confound — the rule from
``preservation/harness.py::idempotent_samples`` (grid step 2^-f, range from the
int bits, unsigned elements non-negative, zero-width elements pinned to 0).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "cnn_ops.keras"
GRAPH = HERE / "graph"
DATA = HERE.parent / "cnn_digits" / "data" / "digits.npz"    # shared dataset
OUT = HERE / "out"

N_SAMPLES = 32          # >= 16 required
SEED = 314              # the harness' correctness-draw seed


# --- alkaid LeakyReLU rank>2 bug + local fix ---------------------------------

ALKAID_LEAKY_BUG = {
    "where": ("alkaid/converter/builtin/keras/layers/activation.py"
              "::ReplayReLU.call  (alkaid 0.7.1)"),
    "symptom": ("ValueError: shape mismatch ... Mismatch is between arg 0 with "
                "shape (256,) and arg 1 with shape (1, 1, 8, 8, 4)"),
    "cause": ("in the `threshold == 0 and negative_slope != 0` branch the "
              "handler builds `z_cond = inputs.ravel()` (flattened, rank 1) and "
              "`neg_part = (inputs[None] - th) * neg` (a spurious leading axis), "
              "then np.where()s them against `pos_part = inputs`. The three "
              "shapes only co-broadcast when `inputs` is rank <= 2, so it works "
              "for Dense activations and raises for any conv-rank tensor."),
    "scope": ("hits keras LeakyReLU, ReLU(negative_slope != 0) and PReLU "
              "equally; plain ReLU is unaffected (it short-circuits to "
              "alkaid.trace.ops.relu)."),
    "measured": ("rank-2 probe (QDense -> LeakyReLU(0.25) -> QDense) traces and "
                 "matches keras with max|err| 0.0; the rank-4 model raises."),
    "local_fix": ("bench/alkaid_fixes.py::apply_replay_relu_fix registers "
                  "corrected handlers for LeakyReLU, PReLU and "
                  "ReLU(negative_slope != 0) — the same expressions without "
                  "the ravel()/[None]. Alkaid's handler registry "
                  "(`HandlerRegMeta` -> `_registry`) is keyed on the exact "
                  "layer class and last registration wins, so no alkaid file "
                  "is modified."),
    "upstream": "report drafted in docs/alkaid-upstream-issues.md",
}


def _install_leakyrelu_fix():
    """Re-register rank-agnostic replay handlers for the leaky-ReLU family.

    Delegates to the shared shim (bench/alkaid_fixes.py), which fixes
    LeakyReLU, PReLU and ReLU(negative_slope != 0) in one place. Returns
    (handler_class_name_before, handler_class_name_after) for LeakyReLU.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from bench.alkaid_fixes import apply_replay_relu_fix
    return apply_replay_relu_fix()


# --- input drawing -----------------------------------------------------------

def idempotent_samples(iqkif: np.ndarray, ns: int, *, seed: int) -> np.ndarray:
    """(ns, *shape) inputs on the per-element learned input grid.

    Args:
        iqkif: (3, *shape) int array of per-element (k, i, f).
        ns: number of samples.
        seed: rng seed.

    Returns:
        float32 (ns, *shape). Each element is a multiple of 2^-f inside its own
        representable range; unsigned elements are non-negative; elements whose
        grid holds only {0} are pinned to 0. Makes the input quantizer a no-op.

    Same rule as ``bench/cnn_digits/trace_check.py``, itself a rank-generalised
    ``preservation/harness.py::idempotent_samples``.
    """
    kb, ib, fb = iqkif[0], iqkif[1], iqkif[2]
    shape = kb.shape
    rng = np.random.default_rng(seed)
    xv = np.zeros((ns, *shape), dtype=np.float64)
    for idx in np.ndindex(*shape):
        kk, it, fr = int(kb[idx]), int(ib[idx]), int(fb[idx])
        # bound the draw both by the element's own width and by a small
        # absolute range, so values stay in the trained regime
        hi = min(1 << max(it + fr, 0), 1 << max(fr + 3, 0))
        lo = (-hi + 1) if kk else 0
        if hi <= lo + 1:
            continue                              # zero-width element -> 0
        xv[(slice(None), *idx)] = rng.integers(lo, hi, size=ns) * 2.0 ** (-fr)
    return xv.astype(np.float32)


# --- (c) numpy replay of the dump -------------------------------------------

def hgq_quantize(x, k, i, f):
    """HGQ's inference-time datalane quantizer: RND rounding, WRAP overflow.

    Mirrors ``quantizers.fixed_point._fixed_point_ops`` exactly:
      i <- max(i, -f);  RND: floor(x*2^f + 0.5)/2^f;
      WRAP: (x + k*2^(i+k-1)) mod 2^(i+k) - k*2^(i+k-1);
      and ``FixedPointQuantizerBase.call``'s inference guard: elements with
      k + i + f <= 0 are forced to 0 (a fully pruned element).
    """
    i = np.maximum(i, -f)
    s = 2.0 ** f
    xq = np.floor(x * s + 0.5) / s
    bk = i + k
    bias = k * 2.0 ** (bk - 1)
    xq = (xq + bias) % (2.0 ** bk) - bias
    return np.where(k + i + f > 0, xq, 0.0)


def same_pad_amounts(in_len: int, k: int, stride: int) -> tuple[int, int, int]:
    """Keras' 'same' padding split for one spatial axis: (out, before, after).

    out        = ceil(in / stride)
    pad_total  = max(0, (out - 1) * stride + k - in)
    pad_before = pad_total // 2                  (the ASYMMETRIC split; the
    pad_after  = pad_total - pad_before           extra tap goes AFTER)

    Measured, not assumed — see report key `d1_same_padding_offsets`, which
    recovers `before`/`after` by search against the real Keras layer.
    """
    out = -(-in_len // stride)                       # ceil
    total = max(0, (out - 1) * stride + k - in_len)
    before = total // 2
    return out, before, total - before


def pad_same(x, kh, kw, sh, sw):
    """Zero-pad (n, H, W, C) for 'same' convolution, Keras' asymmetric split."""
    _n, H, W, _C = x.shape
    _, pt, pb = same_pad_amounts(H, kh, sh)
    _, pl, pr = same_pad_amounts(W, kw, sw)
    if pt or pb or pl or pr:
        x = np.pad(x, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
    return x


def im2col(x, kh, kw, sh, sw, padding="valid"):
    """(n, H, W, C) -> (n, OH, OW, kh*kw*C) windows.

    `padding` is "valid" or "same"; 'same' zero-pads FIRST with Keras'
    asymmetric split, then extracts valid windows.

    Window-vector order MUST match the extractor's kernel flatten: the keras
    (kh, kw, Cin, Cout) kernel is reshaped row-major to (kh*kw*Cin, Cout), so
    the row index is ``(ki*kw + kj)*Cin + c`` — kernel position OUTERMOST,
    input channel INNERMOST.
    """
    if padding == "same":
        x = pad_same(x, kh, kw, sh, sw)
    elif padding != "valid":
        raise ValueError(f"im2col: unknown padding {padding!r}")
    n, H, W, C = x.shape
    oh, ow = (H - kh) // sh + 1, (W - kw) // sw + 1
    cols = np.empty((n, oh, ow, kh * kw * C), dtype=x.dtype)
    for a in range(kh):
        for b in range(kw):
            base = (a * kw + b) * C
            cols[..., base:base + C] = x[:, a:a + oh * sh:sh, b:b + ow * sw:sw, :]
    return cols


def _pool_windows(x, ph, pw, sh, sw):
    """Yield the (ph*pw) strided window slices of a 'valid' pool, in order."""
    _n, H, W, _C = x.shape
    oh, ow = (H - ph) // sh + 1, (W - pw) // sw + 1
    return oh, ow, [x[:, a:a + oh * sh:sh, b:b + ow * sw:sw, :]
                    for a in range(ph) for b in range(pw)]


def replay(spec: dict, kern: dict, x: np.ndarray) -> np.ndarray:
    """Independent numpy forward pass driven ONLY by graph.json + kernels.npz.

    Each node first applies its own per-element consumer-edge quantizer (the
    ``<name>__iqkif0`` array) — HGQ quantises layer INPUTS, `oq` is off — then
    its op. Flatten and the plain-keras LeakyReLU have no quantizer, so nothing
    is applied there.
    """
    cur = x.astype(np.float64)
    for nd in spec["nodes"]:
        nm, op = nd["name"], nd["op"]
        key = f"{nm}__iqkif0"
        if key in kern:
            a = kern[key].astype(np.float64)
            cur = hgq_quantize(cur, a[0], a[1], a[2])
        if op == "input":
            continue
        if op == "conv":
            kh, kw = nd["kernel_size"]
            sh, sw = nd["strides"]
            cols = im2col(cur, kh, kw, sh, sw, padding=nd["padding"])
            cur = cols @ kern[nm].astype(np.float64) \
                + kern[nm + "__bias"].astype(np.float64)
            if nd["relu"]:
                cur = np.maximum(cur, 0.0)
        elif op == "leakyrelu":
            al = float(nd["alpha"])
            cur = np.where(cur > 0.0, cur, al * cur)
        elif op == "avgpool":
            ph, pw = nd["pool_size"]
            sh, sw = nd["strides"]
            if nd["padding"] != "valid":
                raise ValueError(f"replay: avgpool padding {nd['padding']!r}")
            _oh, _ow, wins = _pool_windows(cur, ph, pw, sh, sw)
            acc = wins[0].copy()
            for w in wins[1:]:
                acc = acc + w
            # the dump's exact divisor; a power of two, so an exact right shift
            cur = acc / float(nd["count"])
        elif op == "maxpool":
            ph, pw = nd["pool_size"]
            sh, sw = nd["strides"]
            _oh, _ow, wins = _pool_windows(cur, ph, pw, sh, sw)
            acc = wins[0]
            for w in wins[1:]:
                acc = np.maximum(acc, w)
            cur = acc
        elif op == "flatten":
            cur = cur.reshape(cur.shape[0], -1)
        elif op == "dense":
            cur = cur @ kern[nm].astype(np.float64) \
                + kern[nm + "__bias"].astype(np.float64)
            if nd.get("relu"):
                cur = np.maximum(cur, 0.0)
        else:
            raise ValueError(f"replay: unsupported op {op!r} ({nm})")
    return cur


# --- (b) kif granularity -----------------------------------------------------

EXPECT_KIF = {
    "conv1": {"granularity": "per_element", "raw_kif_shape": [1, 8, 8, 1],
              "bcast_from": None},
    "pool":  {"granularity": "per_channel", "bcast_from": [1, 1, 1, 4]},
    "conv2": {"granularity": "per_channel", "bcast_from": [1, 1, 1, 4]},
    "head":  {"granularity": "per_tensor",  "bcast_from": [1, 1]},
}
EXPECT_NO_IQ = ("act1", "flat")


def check_kif_granularity(model, spec: dict, kern: dict) -> dict:
    """(b) The lane-uniformity constraint on the activation quantizers.

    Verifies, for each layer, both the raw quantizer kif shape (as HGQ built
    it) and — decisively — that the DUMPED per-element array really is
    constant over the axes it must be constant over.
    """
    import keras

    res: dict = {"layers": {}, "pass": True}
    for l in model.layers:
        iq = getattr(l, "iq", None)
        if iq is None:
            res["layers"][l.name] = {"has_iq": False}
            continue
        q = getattr(iq, "quantizer", iq)
        k, i, f = (np.asarray(keras.ops.convert_to_numpy(t)) for t in q.kif)
        entry = {"has_iq": True, "raw_kif_shape": list(k.shape),
                 "k": sorted({int(v) for v in k.ravel()}),
                 "i_range": [int(i.min()), int(i.max())],
                 "f_range": [int(f.min()), int(f.max())]}
        arr = kern.get(f"{l.name}__iqkif0")
        if arr is not None:
            entry["dumped_shape"] = list(arr.shape)
            # the minimal shape the dumped array is broadcastable FROM:
            # 1 on every axis over which it is constant
            elem = arr.shape[1:]
            minimal = []
            for ax, n in enumerate(elem):
                sl = [slice(None)] * (1 + len(elem))
                sl[1 + ax] = slice(0, 1)
                const = bool(np.all(arr == arr[tuple(sl)]))
                minimal.append(1 if const else n)
            # report it batch-axis-included, matching how the spec states it
            entry["bcast_from"] = [1] + minimal
        exp = EXPECT_KIF.get(l.name)
        if exp is not None:
            entry["expected_granularity"] = exp["granularity"]
            if exp["bcast_from"] is not None:
                want = exp["bcast_from"]
                got = entry.get("bcast_from")
                ok = (got is not None and len(got) == len(want)
                      and all(g <= w for g, w in zip(got, want)))
                entry["expected_bcast_from"] = want
            else:
                ok = entry["raw_kif_shape"] == exp["raw_kif_shape"]
            entry["ok"] = ok
            res["pass"] = res["pass"] and ok
        res["layers"][l.name] = entry

    # act1 (plain keras LeakyReLU) and flat must carry NO quantizer at all
    by_name = {nd["name"]: nd for nd in spec["nodes"]}
    no_iq = {}
    for nm in EXPECT_NO_IQ:
        nd = by_name[nm]
        no_iq[nm] = bool("iq_kif" not in nd and f"{nm}__iqkif0" not in kern
                         and not res["layers"][nm]["has_iq"])
        res["pass"] = res["pass"] and no_iq[nm]
    res["layers_with_no_quantizer"] = no_iq
    return res


# --- (d) measured op semantics ----------------------------------------------

def d1_same_padding_offsets(model, kern, xs) -> dict:
    """(d1) RECOVER conv1's 'same' pad offsets by search against real Keras.

    For each candidate (pad_before_h, pad_before_w) with the observed
    pad_total, run the numpy conv with that split and keep the ones that
    reproduce Keras' conv1 output exactly. Reports the unique match.

    Two supplementary probes with EVEN / strided kernels (pad_total odd) pin
    down the split DIRECTION, which conv1 (pad_total = 2, symmetric) cannot.
    """
    import keras

    nd = next(n for n in json.loads((GRAPH / "graph.json").read_text())["nodes"]
              if n["name"] == "conv1")
    kh, kw = nd["kernel_size"]
    sh, sw = nd["strides"]
    H, W, _C = nd["in_spatial"]
    oh, ow, _cout = nd["out_shape"]

    sub = keras.Model(model.input, model.get_layer("conv1").output)
    y_ref = np.asarray(sub.predict(xs, verbose=0)).astype(np.float64)
    # conv1's input quantizer is a no-op on grid inputs, so the numpy conv sees
    # exactly the same tensor Keras does.
    xq = hgq_quantize(xs.astype(np.float64), *kern["conv1__iqkif0"].astype(np.float64))
    Wk = kern["conv1"].astype(np.float64)
    bk = kern["conv1__bias"].astype(np.float64)

    tot_h = max(0, (oh - 1) * sh + kh - H)
    tot_w = max(0, (ow - 1) * sw + kw - W)

    def conv_with(pt, pb, pl, pr):
        xp = np.pad(xq, ((0, 0), (pt, pb), (pl, pr), (0, 0)))
        cols = im2col(xp, kh, kw, sh, sw, padding="valid")
        return cols @ Wk + bk

    matches = []
    for pt in range(tot_h + 1):
        for pl in range(tot_w + 1):
            y = conv_with(pt, tot_h - pt, pl, tot_w - pl)
            if y.shape == y_ref.shape and np.abs(y - y_ref).max() == 0.0:
                matches.append({"pad_h": [pt, tot_h - pt],
                                "pad_w": [pl, tot_w - pl]})

    res = {
        "layer": "conv1", "in_spatial": [H, W], "kernel_size": [kh, kw],
        "strides": [sh, sw], "out_spatial": [oh, ow],
        "pad_total_h": tot_h, "pad_total_w": tot_w,
        "candidates_tested": (tot_h + 1) * (tot_w + 1),
        "exact_matches": matches,
        "unique": len(matches) == 1,
        "measured": matches[0] if len(matches) == 1 else None,
        "formula_prediction": {
            "pad_h": list(same_pad_amounts(H, kh, sh)[1:]),
            "pad_w": list(same_pad_amounts(W, kw, sw)[1:]),
        },
    }
    res["formula_agrees"] = bool(
        res["measured"] is not None
        and res["measured"]["pad_h"] == res["formula_prediction"]["pad_h"]
        and res["measured"]["pad_w"] == res["formula_prediction"]["pad_w"])
    res["symmetric"] = bool(tot_h % 2 == 0 and tot_w % 2 == 0)
    res["note"] = ("conv1's pad_total is even on both axes, so its split is "
                   "symmetric and cannot reveal the direction of an odd split; "
                   "see supplementary_odd_total for that.")

    # --- supplementary: odd pad_total, where before != after ----------------
    # INTEGER kernels and INTEGER inputs, so keras' float32 accumulation is
    # exact and the `== 0.0` match test really tests the pad split and nothing
    # else. A glorot float kernel would fail on accumulation-order rounding.
    sup = []
    rng = np.random.default_rng(0)
    for k_, s_, in_ in ((2, 1, 8), (3, 2, 8), (2, 2, 7)):
        lay = keras.layers.Conv2D(1, (k_, k_), strides=(s_, s_),
                                  padding="same", use_bias=False,
                                  dtype="float64")
        lay.build((None, in_, in_, 1))
        # distinct small integers -> every pad split gives a distinct answer
        wk = (np.arange(1, k_ * k_ + 1, dtype=np.float64)
              .reshape(k_, k_, 1, 1))
        lay.kernel.assign(wk)
        xr = rng.integers(-8, 8, size=(4, in_, in_, 1)).astype(np.float64)
        yk = np.asarray(keras.ops.convert_to_numpy(lay(xr))).astype(np.float64)
        wf = wk.reshape(k_ * k_ * 1, 1)
        o = yk.shape[1]
        tot = max(0, (o - 1) * s_ + k_ - in_)
        got = []
        for pt in range(tot + 1):
            for pl in range(tot + 1):
                xp = np.pad(xr, ((0, 0), (pt, tot - pt), (pl, tot - pl), (0, 0)))
                y = im2col(xp, k_, k_, s_, s_, padding="valid") @ wf
                if y.shape == yk.shape and np.abs(y - yk).max() == 0.0:
                    got.append({"pad_h": [pt, tot - pt], "pad_w": [pl, tot - pl]})
        sup.append({
            "probe": f"Conv2D k={k_} stride={s_} in={in_} same",
            "out_spatial": int(o), "pad_total": tot,
            "exact_matches": got, "unique": len(got) == 1,
            "measured": got[0] if len(got) == 1 else None,
            "formula_prediction": {
                "pad_h": list(same_pad_amounts(in_, k_, s_)[1:]),
                "pad_w": list(same_pad_amounts(in_, k_, s_)[1:])},
        })
        sup[-1]["formula_agrees"] = bool(
            sup[-1]["measured"] is not None
            and sup[-1]["measured"]["pad_h"] == sup[-1]["formula_prediction"]["pad_h"])
    res["supplementary_odd_total"] = sup
    res["split_rule_measured"] = (
        "pad_before = pad_total // 2, pad_after = pad_total - pad_before "
        "(the extra tap goes AFTER)"
        if all(p["formula_agrees"] for p in sup) else "UNCONFIRMED")
    return res


def d2_avgpool_divisor(model, kern, xs) -> dict:
    """(d2) Is AveragePooling2D 'valid' exactly sum(window) / (ph*pw)?

    Feeds the real model, takes the pool layer's own (quantized) input from the
    `act1` output, hand-computes window sums, and searches which divisor
    reproduces Keras' pool output bit-exactly. Also prints one hand-computed
    window verbatim.
    """
    import keras

    nd = next(n for n in json.loads((GRAPH / "graph.json").read_text())["nodes"]
              if n["name"] == "pool")
    ph, pw = nd["pool_size"]
    sh, sw = nd["strides"]

    sub_in = keras.Model(model.input, model.get_layer("act1").output)
    sub_out = keras.Model(model.input, model.get_layer("pool").output)
    a = np.asarray(sub_in.predict(xs, verbose=0)).astype(np.float64)
    y_ref = np.asarray(sub_out.predict(xs, verbose=0)).astype(np.float64)

    # the pool's own input quantizer (per channel) is applied by the layer
    aq = hgq_quantize(a, *kern["pool__iqkif0"].astype(np.float64))
    _oh, _ow, wins = _pool_windows(aq, ph, pw, sh, sw)
    acc = wins[0].copy()
    for w in wins[1:]:
        acc = acc + w

    tried = {}
    for div in (1, 2, 3, 4, 5, 8, 9, 16):
        tried[str(div)] = float(np.abs(acc / div - y_ref).max())
    exact = [int(d) for d, e in tried.items() if e == 0.0]

    # one hand-computed window, verbatim
    taps = [float(aq[0, a_, b_, 0]) for a_ in range(ph) for b_ in range(pw)]
    hand = {
        "sample": 0, "out_index": [0, 0], "channel": 0,
        "window_taps_quantized_input": taps,
        "sum": float(sum(taps)),
        "sum_div_count": float(sum(taps) / (ph * pw)),
        "keras_pool_output": float(y_ref[0, 0, 0, 0]),
        "equal": float(sum(taps) / (ph * pw)) == float(y_ref[0, 0, 0, 0]),
    }
    return {
        "layer": "pool", "class": nd["class"], "pool_size": [ph, pw],
        "strides": [sh, sw], "padding": nd["padding"],
        "dump_count": nd["count"], "ph_times_pw": ph * pw,
        "max_abs_err_by_divisor": tried,
        "divisors_that_match_exactly": exact,
        "divides_by_exactly_ph_times_pw": exact == [ph * pw],
        "hand_computed_window": hand,
        "power_of_two": (ph * pw) & (ph * pw - 1) == 0,
    }


def d3_leakyrelu_semantics(model, kern, xs) -> dict:
    """(d3) Is the LeakyReLU exactly ``x > 0 ? x : alpha*x``, x=0 included?

    Two measurements: a standalone layer probe on a hand-built tensor that
    contains exactly 0.0 (and -0.0), and the real in-model act1 output vs the
    formula applied to conv1's output.
    """
    import keras

    nd = next(n for n in json.loads((GRAPH / "graph.json").read_text())["nodes"]
              if n["name"] == "act1")
    al = float(nd["alpha"])

    #                  0     1     2      3            4     5 (+0.0)
    probe = np.array([-4.0, -1.5, -0.25, -2.0 ** -10, -0.0, 0.0,
                      2.0 ** -10, 0.25, 1.5, 4.0], dtype=np.float64)
    I_NEG_ZERO, I_POS_ZERO = 4, 5
    lay = keras.layers.LeakyReLU(negative_slope=al, dtype="float64")
    yk = np.asarray(keras.ops.convert_to_numpy(lay(probe))).astype(np.float64)
    f_strict = np.where(probe > 0.0, probe, al * probe)     # x > 0
    f_loose = np.where(probe >= 0.0, probe, al * probe)     # x >= 0

    # in-model check: act1 output vs formula on conv1 output
    sub_in = keras.Model(model.input, model.get_layer("conv1").output)
    sub_out = keras.Model(model.input, model.get_layer("act1").output)
    c = np.asarray(sub_in.predict(xs, verbose=0)).astype(np.float64)
    y_ref = np.asarray(sub_out.predict(xs, verbose=0)).astype(np.float64)
    err_model = float(np.abs(np.where(c > 0.0, c, al * c) - y_ref).max())

    return {
        "layer": "act1", "class": nd["class"], "alpha": al,
        "alpha_is_power_of_two": bool(al > 0 and abs(np.log2(al) % 1.0) == 0.0),
        "alpha_log2": float(np.log2(al)),
        "probe_x": probe.tolist(),
        "probe_keras": yk.tolist(),
        "probe_formula_x_gt_0": f_strict.tolist(),
        "probe_formula_x_ge_0": f_loose.tolist(),
        "max_abs_err_x_gt_0": float(np.abs(yk - f_strict).max()),
        "max_abs_err_x_ge_0": float(np.abs(yk - f_loose).max()),
        "at_zero": {
            "x_plus_zero": {
                "x": float(probe[I_POS_ZERO]),
                "keras": float(yk[I_POS_ZERO]),
                "formula_x_gt_0": float(f_strict[I_POS_ZERO]),
                "formula_x_ge_0": float(f_loose[I_POS_ZERO]),
                "signbit_keras": bool(np.signbit(yk[I_POS_ZERO])),
            },
            "x_minus_zero": {
                "x": float(probe[I_NEG_ZERO]),
                "keras": float(yk[I_NEG_ZERO]),
                "formula_x_gt_0": float(f_strict[I_NEG_ZERO]),
                "formula_x_ge_0": float(f_loose[I_NEG_ZERO]),
                "signbit_keras": bool(np.signbit(yk[I_NEG_ZERO])),
            },
        },
        "n_negative_taps_in_model": int((c < 0).sum()),
        "n_zero_taps_in_model": int((c == 0).sum()),
        "in_model_max_abs_err": err_model,
        "exactly_x_gt_0_else_alpha_x": bool(
            np.abs(yk - f_strict).max() == 0.0 and err_model == 0.0),
        "note": ("the two branches agree at x = 0 in VALUE because "
                 "alpha * 0 == 0, so the > / >= distinction is unobservable; "
                 "both formulas match Keras bit-exactly. The only trace of the "
                 "branch is the IEEE sign of zero (keras returns -0.0 for the "
                 "x = -0.0 input, i.e. it takes the alpha*x branch there), "
                 "which is irrelevant in fixed point."),
    }


def main() -> int:
    """Run checks (a), (b), (c), report (d), and write out/trace_check.json."""
    import hgq  # noqa: F401
    import keras
    from alkaid.converter import trace_model
    from alkaid.trace import HWConfig, trace

    OUT.mkdir(parents=True, exist_ok=True)
    spec = json.loads((GRAPH / "graph.json").read_text())
    npz = np.load(GRAPH / "kernels.npz")
    kern = {k: npz[k] for k in npz.files}
    model = keras.models.load_model(MODEL)

    first = spec["nodes"][1]["name"]      # the first quantised consumer (conv1)
    xs = idempotent_samples(kern[f"{first}__iqkif0"], N_SAMPLES, seed=SEED)
    y_keras = model.predict(xs, verbose=0).astype(np.float64)

    # a real-data control alongside the grid draw
    d = np.load(DATA)
    x_real = d["x"][d["idx_test"][:N_SAMPLES]]
    y_keras_real = model.predict(x_real, verbose=0).astype(np.float64)

    report: dict = {
        "model": spec["model"], "input_shape": spec["input_shape"],
        "n_samples": N_SAMPLES, "seed": SEED,
        "new_ops_exercised": ["conv padding='same'", "avgpool", "leakyrelu"],
        "leakyrelu_class": "keras.layers.LeakyReLU",
        "avgpool_class": "hgq.layers.QAveragePooling2D",
    }

    # (a) alkaid trace vs keras — needs the LeakyReLU rank fix first
    h_before, h_after = _install_leakyrelu_fix()
    inp, out = trace_model(model, HWConfig(1, 1, -1), {"hard_dc": 5}, False,
                           inputs_kif=None)
    comb = trace(inp, out, optimize=True)
    y_comb = np.asarray(comb.predict(xs.reshape(N_SAMPLES, -1))).reshape(y_keras.shape)
    y_comb_real = np.asarray(
        comb.predict(x_real.reshape(len(x_real), -1))).reshape(y_keras_real.shape)
    err_a = float(np.abs(y_comb - y_keras).max())
    err_a_real = float(np.abs(y_comb_real - y_keras_real).max())
    report["a_alkaid_trace"] = {
        "comb_shape": list(comb.shape),
        "alkaid_predicted_cost_luts": float(comb.cost),
        "alkaid_latency": [float(v) for v in comb.latency],
        "max_abs_err_gridinputs": err_a,
        "max_abs_err_testdigits": err_a_real,
        "require": "max_abs_err == 0.0 exactly",
        "leakyrelu_handler": {"alkaid_default": h_before, "used": h_after},
        "alkaid_leakyrelu_rank_bug": ALKAID_LEAKY_BUG,
        "pass": err_a == 0.0 and err_a_real == 0.0,
    }

    # (b) kif granularity
    report["b_kif_granularity"] = check_kif_granularity(model, spec, kern)

    # (c) dump replay
    y_np = replay(spec, kern, xs)
    y_np_real = replay(spec, kern, x_real)
    err_c = float(np.abs(y_np - y_keras).max())
    err_c_real = float(np.abs(y_np_real - y_keras_real).max())
    agree_argmax = bool((y_np.argmax(1) == y_keras.argmax(1)).all())
    report["c_dump_replay"] = {
        "max_abs_err_gridinputs": err_c,
        "max_abs_err_testdigits": err_c_real,
        "argmax_agreement_gridinputs": agree_argmax,
        "rounding_semantics": "exact — HGQ RND/WRAP + k+i+f<=0 zeroing "
                              "reproduced bit-for-bit; avgpool divisor and "
                              "LeakyReLU alpha are both powers of two, so the "
                              "scale is exact; no divergence to report",
        "window_order": "(ki*kw + kj)*Cin + c  (kernel position outermost, "
                        "input channel innermost)",
        "same_padding": "zero pad before im2col; pad_before = pad_total // 2",
        "pass": err_c == 0.0 and err_c_real == 0.0,
    }

    # (d) measured op semantics
    report["d1_same_padding_offsets"] = d1_same_padding_offsets(model, kern, xs)
    report["d2_avgpool_divisor"] = d2_avgpool_divisor(model, kern, xs)
    report["d3_leakyrelu_semantics"] = d3_leakyrelu_semantics(model, kern, xs)

    report["kif_shapes"] = {
        k.replace("__iqkif0", ""): list(kern[k].shape)
        for k in sorted(kern) if k.endswith("__iqkif0")
    }
    report["kernel_shapes"] = {
        k: list(kern[k].shape) for k in sorted(kern) if "iqkif" not in k
    }
    report["pass"] = all(report[s]["pass"] for s in
                         ("a_alkaid_trace", "b_kif_granularity", "c_dump_replay"))

    (OUT / "trace_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nwrote {OUT/'trace_check.json'}   overall pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
