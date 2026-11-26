"""Validate the LUT-digits extraction dump against the trained Keras model —
the contract Graphite's ``ir/graph_import.py`` needs for the two NEW table
ops: ``lut`` (QUnaryFunctionLUT tanh/sigmoid) and ``softmax`` (QSoftmax).
Writes bench/lut_digits/out/trace_check.json.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/lut_digits/trace_check.py

Four checks, all must pass:

(a) ALKAID TRACE. Trace the saved .keras through Alkaid (trace_model + trace,
    the same path `alkaid convert` takes) and compare Alkaid's pure-Python
    CombLogic interpreter against ``model.predict`` on quantizer-grid inputs,
    plus real test digits as a control. Requires max|err| == 0.0 exactly.
    QUnaryFunctionLUT is handled by hgq's own alkaid plugin
    (``hgq._alkaid_keras_plugin``) out of the box; the plugin's QSoftmax
    handler is BROKEN whenever a Flatten precedes the softmax — see
    ``ALKAID_SOFTMAX_RANK_BUG`` below for the measured failure and the local
    re-registered handler that fixes it for the duration of this check.

(b) KIF GRANULARITY. The folding-critical property: act1's iq must be
    broadcastable from (1, 1, 1, 4) (per channel); act2 / fc / head iq must be
    per-tensor; BOTH lut oq's must be a single (k, i, f) triple; QSoftmax's
    four sub-quantizer kif (exp/inv tables' iq+oq) must be single triples.

(c) DUMP REPLAY. Reload graph.json + kernels.npz and run an independent numpy
    forward pass against ``model.predict`` on the same inputs. Extended beyond
    cnn_ops with:
      lut      y = oq(fn(x_q)) where x_q is the consumer-edge-quantized input
               and oq uses the EXACT dumped round/overflow modes via
               ``quantizers.fixed_point.fixed_point_ops_np.get_fixed_quantizer_np``
               (imported, not hand-rolled)
      softmax  (stable) t = max(x, axes, keepdims) - x;
               t_q = q(t, exp_iq);  e = q(exp(-t_q * input_scaler), exp_oq);
               s = sum(e, axes, keepdims);  s_q = q(s, inv_iq)  [WRAP — the
               sum may genuinely wrap; reproduced, not sanitised];
               d = q(1 / (s_q + epsilon), inv_oq);  y = e * d  (NO further
               quantization: QSoftmax has no oq of its own)

(d) TABLE IDENTITY — the contract Graphite will rely on. Trace the model and
    capture every LookupTable Alkaid builds (by instrumenting
    ``make_table`` + the plugin's ``mirror_quantizer``; pure recording, no
    behaviour change, no alkaid/hgq file modified). Then REBUILD each table
    independently from the dumped scalars only and diff ``float_table``
    entry-for-entry:
      domain  the post-iq exact interval of the producer variable, reproduced
              with Alkaid's quantize interval arithmetic (ported from
              ``FVariable.quantize``/``_wrap``): for RND+WRAP with f < f_old,
              v' = v + 2^(-f-1); step = 2^-f; rounded_lo = floor(lo'/step)*step,
              rounded_hi = floor(hi'/step)*step; if either leaves
              [-k*2^i, 2^i - step], snap BOTH bounds to that full range;
              n = round((hi-lo)/step) + 1; grid = linspace(lo, hi, n)
      values  get_fixed_quantizer_np(oq_round, oq_overflow)(fn(grid), k, i, f)
              with fn = tanh / sigmoid / exp(-x*input_scaler) / 1/(x+epsilon)
    Requires max diff == 0.0 per table, reported per table (name, n, err).
    The tables that survive into the compiled comb (constant and 2-entry
    tables get folded away by Alkaid) are reconciled against the captured set
    by spec hash.

INPUT DRAWING. Samples are drawn so every pixel sits on its OWN learned input
quant grid within its own range, making conv1's input quantizer a no-op and
removing it as a confound — the rule from
``preservation/harness.py::idempotent_samples`` (grid step 2^-f, range from
the int bits, unsigned elements non-negative, zero-width elements pinned to 0).
"""
from __future__ import annotations

import json
import sys
from math import ceil, floor, log2
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "lut_digits.keras"
GRAPH = HERE / "graph"
DATA = HERE.parent / "cnn_digits" / "data" / "digits.npz"    # shared dataset
OUT = HERE / "out"

N_SAMPLES = 32          # quantizer-grid draws (>= 16 required)
N_REAL = 16             # real-test-digit control
SEED = 314              # the harness' correctness-draw seed


# --- hgq-plugin QSoftmax rank bug + local fix ---------------------------------

ALKAID_SOFTMAX_RANK_BUG = {
    "where": ("hgq/_alkaid_keras_plugin/activation.py::_QSoftmax.call "
              "(hgq 0.1.9 / alkaid 0.7.1)"),
    "symptom": ("IndexError: tuple index out of range, from "
                "np.amax(inputs, axis=op.axes, keepdims=True)"),
    "cause": ("QSoftmax.build normalises `axes` to BATCH-INCLUSIVE indices "
              "((1,) for a (batch, 10) input) and the plugin applies them "
              "directly, on the assumption — stated in its own comment — that "
              "alkaid preserves the batch dim as size 1. Alkaid does, UNTIL "
              "the first Flatten: alkaid's ReplayReshape handler "
              "(converter/builtin/keras/layers/ops.py) implements Flatten as "
              "`inputs.ravel()`, which folds the leading size-1 batch axis "
              "into the flattened vector ((1, 3, 3, 4) -> (36,), not "
              "(1, 36)). Every FVArray downstream of a Flatten is therefore "
              "batchless, and axes=(1,) on the rank-1 (10,) head output is "
              "out of range."),
    "measured": ("per-layer traced shapes: conv1 (1,6,6,4), act1 (1,6,6,4), "
                 "pool (1,3,3,4), flat (36,), fc (8,), act2 (8,), head "
                 "(10,), sm raises. A softmax NOT preceded by Flatten would "
                 "keep the batch dim and work as shipped."),
    "scope": ("hits any model with Flatten (or Reshape dropping the batch "
              "axis) upstream of QSoftmax; the elementwise _QFunctionLUT "
              "handler is rank-agnostic and unaffected."),
    "local_fix": ("_install_qsoftmax_rank_fix() re-registers a corrected "
                  "handler that compares the traced FVArray rank against the "
                  "keras input tensor's batch-inclusive rank and shifts the "
                  "axes down by one when the batch axis is absent. Alkaid's "
                  "handler registry (HandlerRegMeta -> _registry) is keyed on "
                  "the exact layer class and last registration wins, so no "
                  "alkaid/hgq file is modified."),
    "upstream": "should be reported alongside the LeakyReLU rank bug "
                "(bench/cnn_ops, docs/alkaid-upstream-issues.md)",
}


def _install_qsoftmax_rank_fix():
    """Re-register a rank-aware replay handler for QSoftmax.

    Returns (handler_class_name_before, handler_class_name_after).
    """
    import numpy as _np
    from alkaid.converter.builtin.keras.layers._base import _registry
    from hgq._alkaid_keras_plugin.activation import _QFunctionLUT, _QSoftmax
    from hgq.layers import QSoftmax

    before = _registry[QSoftmax].__name__

    class _FixedQSoftmax(_QSoftmax):
        handles = (QSoftmax,)

        def call(self, inputs, mask=None):
            op = self.op
            axes = tuple(op.axes)
            keras_rank = len(op.input.shape)          # batch-inclusive
            if len(inputs.shape) == keras_rank - 1:
                # batch axis dropped upstream (alkaid Flatten = ravel):
                # shift the batch-inclusive axes down by one
                axes = tuple(a - 1 for a in axes)
                assert all(a >= 0 for a in axes), \
                    f"softmax over the batch axis is not traceable: {op.axes}"
            if op.stable:
                if mask is not None:
                    low = _np.min(inputs.lhs[0]) - 1
                    inputs = _np.where(mask, inputs, low)  # type: ignore
                inputs = _np.amax(inputs, axis=axes, keepdims=True) - inputs
            exp_inp = _QFunctionLUT(op.exp_table)(inputs)["final"][0]
            if mask is not None:
                exp_inp = mask * exp_inp
            sums = _np.sum(exp_inp, axis=axes, keepdims=True)
            divisor = _QFunctionLUT(op.inv_table)(sums)["final"][0]
            return exp_inp * divisor

    after = _registry[QSoftmax].__name__
    return before, after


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


# --- exact HGQ quantizer semantics (shared by (c) and (d)) -------------------

def q_np(round_mode: str, overflow_mode: str):
    """HGQ's exact stateless fixed-point quantizer for the given modes, from
    the `quantizers` package itself (NOT hand-rolled), plus the inference-time
    guard ``k + i + f <= 0 -> 0`` from ``FixedPointQuantizerBase.call``."""
    from quantizers.fixed_point.fixed_point_ops_np import get_fixed_quantizer_np

    q = get_fixed_quantizer_np(round_mode=round_mode, overflow_mode=overflow_mode)

    def quant(x, k, i, f):
        x, k, i, f = (np.asarray(a, dtype=np.float64) for a in (x, k, i, f))
        return np.where(k + i + f > 0, q(x, k=k, i=i, f=f), 0.0)

    return quant


FN_NP = {
    "tanh": np.tanh,
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
}


# --- (c) numpy replay of the dump -------------------------------------------

def replay(spec: dict, kern: dict, x: np.ndarray) -> np.ndarray:
    """Independent numpy forward pass driven ONLY by graph.json + kernels.npz.

    Each node first applies its own per-element consumer-edge quantizer (the
    ``<name>__iqkif0`` array; RND/WRAP for the plain layers, the DUMPED modes
    for lut nodes) — HGQ quantises layer INPUTS — then its op. Flatten has no
    quantizer; softmax has no edge quantizer either (enable_iq False), its
    quantisation lives entirely in the four dumped sub-quantizers.
    """
    edge_q = q_np("RND", "WRAP")     # hgq kif datalane default, as in cnn_ops
    cur = x.astype(np.float64)
    for nd in spec["nodes"]:
        nm, op = nd["name"], nd["op"]
        key = f"{nm}__iqkif0"
        if key in kern:
            a = kern[key].astype(np.float64)
            eq = (q_np(nd["iq_round"], nd["iq_overflow"])
                  if op == "lut" else edge_q)
            cur = eq(cur, a[0], a[1], a[2])
        if op == "input":
            continue
        if op == "conv":
            kh, kw = nd["kernel_size"]
            sh, sw = nd["strides"]
            if nd["padding"] != "valid":
                raise ValueError(f"replay: conv padding {nd['padding']!r} "
                                 f"not exercised by this bench")
            n_, H, W, C = cur.shape
            oh, ow = (H - kh) // sh + 1, (W - kw) // sw + 1
            cols = np.empty((n_, oh, ow, kh * kw * C), dtype=cur.dtype)
            for a_ in range(kh):
                for b_ in range(kw):
                    base = (a_ * kw + b_) * C
                    cols[..., base:base + C] = \
                        cur[:, a_:a_ + oh * sh:sh, b_:b_ + ow * sw:sw, :]
            cur = cols @ kern[nm].astype(np.float64) \
                + kern[nm + "__bias"].astype(np.float64)
            if nd["relu"]:
                cur = np.maximum(cur, 0.0)
        elif op == "lut":
            fn = FN_NP[nd["fn"]]
            oq = q_np(nd["oq_round"], nd["oq_overflow"])
            k, i, f = nd["oq_kif"]
            cur = oq(fn(cur), k, i, f)
        elif op == "softmax":
            assert nd["stable"], "replay covers stable softmax only"
            axes = tuple(nd["axes"])      # batch-inclusive, matches replay axes
            scaler = float(nd["input_scaler"])
            eps = float(nd["epsilon"])
            t = np.max(cur, axis=axes, keepdims=True) - cur
            t_q = q_np(nd["exp_iq_round"], nd["exp_iq_overflow"])(
                t, *nd["exp_iq_kif"])
            e = q_np(nd["exp_oq_round"], nd["exp_oq_overflow"])(
                np.exp(-t_q * scaler), *nd["exp_oq_kif"])
            s = np.sum(e, axis=axes, keepdims=True)
            # inv_iq is WRAP: the sum of up to 10 exp values may genuinely
            # wrap — reproduce it, do not sanitise it
            s_q = q_np(nd["inv_iq_round"], nd["inv_iq_overflow"])(
                s, *nd["inv_iq_kif"])
            d = q_np(nd["inv_oq_round"], nd["inv_oq_overflow"])(
                1.0 / (s_q + eps), *nd["inv_oq_kif"])
            cur = e * d                   # NO further quantization
        elif op == "maxpool":
            ph, pw = nd["pool_size"]
            sh, sw = nd["strides"]
            _n, H, W, C = cur.shape
            oh, ow = (H - ph) // sh + 1, (W - pw) // sw + 1
            o = np.full((cur.shape[0], oh, ow, C), -np.inf)
            for a_ in range(ph):
                for b_ in range(pw):
                    o = np.maximum(
                        o, cur[:, a_:a_ + oh * sh:sh, b_:b_ + ow * sw:sw, :])
            cur = o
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
    "act1":  {"granularity": "per_channel", "bcast_from": [1, 1, 1, 4]},
    "pool":  {"granularity": "per_channel", "bcast_from": [1, 1, 1, 4]},
    "fc":    {"granularity": "per_tensor",  "bcast_from": [1, 1]},
    "act2":  {"granularity": "per_tensor",  "bcast_from": [1, 1]},
    "head":  {"granularity": "per_tensor",  "bcast_from": [1, 1]},
}
EXPECT_NO_IQ = ("flat", "sm")


def check_kif_granularity(model, spec: dict, kern: dict) -> dict:
    """(b) Lane-uniformity of the edge quantizers + per-tensor-ness of every
    table-side quantizer (both lut oq's, softmax's four sub-quantizers)."""
    import keras

    res: dict = {"layers": {}, "pass": True}
    for l in model.layers:
        try:
            iq = l.iq if getattr(l, "enable_iq", False) else None
        except AttributeError:
            iq = None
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

    # flat and sm must carry NO input quantizer at all
    by_name = {nd["name"]: nd for nd in spec["nodes"]}
    no_iq = {}
    for nm in EXPECT_NO_IQ:
        nd = by_name[nm]
        no_iq[nm] = bool("iq_kif" not in nd and f"{nm}__iqkif0" not in kern
                         and not res["layers"][nm]["has_iq"])
        res["pass"] = res["pass"] and no_iq[nm]
    res["layers_with_no_quantizer"] = no_iq

    # every table-side quantizer must be a SINGLE per-tensor (k, i, f) triple;
    # the dump must agree with the live model
    def live_triple(q):
        k, i, f = (np.asarray(keras.ops.convert_to_numpy(t))
                   for t in q.quantizer.kif)
        single = k.size == 1 and i.size == 1 and f.size == 1
        return single, [int(k.ravel()[0]), int(i.ravel()[0]), int(f.ravel()[0])]

    tq = {}
    for nm in ("act1", "act2"):
        single, trip = live_triple(model.get_layer(nm).oq)
        dumped = by_name[nm]["oq_kif"]
        tq[f"{nm}_oq"] = {"single_triple": single, "kif": trip,
                          "dump_agrees": trip == dumped}
        res["pass"] = res["pass"] and single and trip == dumped
    sm = model.get_layer("sm")
    smd = by_name["sm"]
    for prefix, tab in (("exp", sm.exp_table), ("inv", sm.inv_table)):
        for qn in ("iq", "oq"):
            single, trip = live_triple(getattr(tab, qn))
            dumped = smd[f"{prefix}_{qn}_kif"]
            tq[f"sm_{prefix}_{qn}"] = {"single_triple": single, "kif": trip,
                                       "dump_agrees": trip == dumped}
            res["pass"] = res["pass"] and single and trip == dumped
    res["table_quantizers"] = tq
    return res


# --- (d) table identity ------------------------------------------------------

def minimal_kif_lhs(lo: float, hi: float, st: float) -> tuple[bool, int, int]:
    """Port of alkaid ``FVariable.kif``: minimal (k, i, f) covering the
    exact interval (lo, hi, st)."""
    if st == 0:
        return False, 0, 0
    f = -int(log2(st))
    xx = max(-lo, hi + st)
    i = ceil(log2(xx))
    k = lo < 0
    return bool(k), int(i), int(f)


def qint_quantize_port(lo: float, hi: float, st: float, k: int, i: int, f: int,
                       round_mode: str = "RND", overflow_mode: str = "WRAP"):
    """Port of alkaid ``FVariable.quantize`` + ``_wrap`` interval arithmetic
    for the RND/TRN + WRAP path (the only modes an hgq datalane iq uses here;
    asserted). Returns the post-iq exact interval (lo, hi, step); step is None
    for the const-collapse corner cases (alkaid re-derives it from the value,
    and a const producer yields a constant table that never reaches the comb).
    """
    round_mode, overflow_mode = round_mode.upper(), overflow_mode.upper()
    assert overflow_mode == "WRAP", f"unported overflow mode {overflow_mode}"
    assert round_mode in ("RND", "TRN"), f"unported round mode {round_mode}"
    k, i, f = int(k), int(i), int(f)
    if k + i + f <= 0:
        return (0.0, 0.0, 1.0)                        # FVariable(0, 0, 1)
    _k, _i, _f = minimal_kif_lhs(lo, hi, st)
    if k >= _k and i >= _i and f >= _f:
        return (lo, hi, st)                           # target covers source
    if f < _f and round_mode == "RND":
        off = 2.0 ** (-f - 1)                         # v' = v + 2^(-f-1)
        return qint_quantize_port(lo + off, hi + off, st, k, i, f, "TRN", "WRAP")
    if lo == hi:                                      # constant producer
        step = 2.0 ** -f
        _high = 2.0 ** i
        low_t = -_high * k
        val = (floor(lo / step) * step - low_t) % (2 * _high) + low_t
        return (val, val, None)
    # ---- _wrap ----
    f2 = min(f, _f)
    if k >= _k and i >= _i and f2 >= _f:
        return (lo, hi, st)
    step = 2.0 ** -f2
    if k + i + _f <= 0:                               # target MSB below source LSB
        return (0.0, 0.0, None)
    if _k and f2 <= -_k - _i:                         # target LSB above source MSB
        if lo >= 0:
            return (0.0, 0.0, None)
        all_ones = -step if k else 2.0 ** i - step
        if hi < 0:
            return (all_ones, all_ones, None)
        return (all_ones, 0.0, step) if k else (0.0, all_ones, step)
    if not _k and f2 <= -_i:
        return (0.0, 0.0, None)
    # overlap: round both bounds down to the step grid; if either leaves the
    # representable range, snap BOTH to the full range
    target_low = -int(k) * 2.0 ** i
    target_high = 2.0 ** i - step
    rounded_low = floor(lo / step) * step
    rounded_high = floor(hi / step) * step
    if rounded_low >= target_low and rounded_high <= target_high:
        return (rounded_low, rounded_high, step)
    return (target_low, target_high, step)


class TableCapture:
    """Record every LookupTable Alkaid builds during a trace, tagged with the
    layer-quantizer context, plus the PRE-iq exact intervals of each LUT
    layer's producer variables. Pure recording: the patched functions call the
    originals unchanged; no alkaid/hgq file is modified."""

    def __init__(self, model):
        self.ctx: str | None = None
        self.pre_iq: dict[str, list[tuple[float, float, float]]] = {}
        self.tables: list[tuple[str | None, tuple, object]] = []
        self.qmap: dict[int, tuple[str, str]] = {}
        for nm in ("act1", "act2"):
            l = model.get_layer(nm)
            self.qmap[id(l.iq)] = (nm, "iq")
            self.qmap[id(l.oq)] = (nm, "oq")
        sm = model.get_layer("sm")
        for prefix, tab in (("sm_exp", sm.exp_table), ("sm_inv", sm.inv_table)):
            self.qmap[id(tab.iq)] = (prefix, "iq")
            self.qmap[id(tab.oq)] = (prefix, "oq")

    def __enter__(self):
        import alkaid.trace.fixed_variable_array as fva
        import hgq._alkaid_keras_plugin._base as plugin_base

        self._fva, self._pb = fva, plugin_base
        self._orig_mirror = plugin_base.mirror_quantizer
        self._orig_make_table = fva.make_table
        cap = self

        def rec_mirror(q, v):
            hit = cap.qmap.get(id(q))
            if hit is not None and hit[1] == "iq":
                # read low/high/step per element as python floats — the
                # FVArray.lhs property casts to float32 and would lose the
                # wide-accumulator bounds
                cap.pre_iq[hit[0]] = [
                    (float(x.low), float(x.high), float(x.step))
                    for x in np.asarray(v).ravel()]
            if hit is not None and hit[1] == "oq":
                cap.ctx = hit[0]
                try:
                    return cap._orig_mirror(q, v)
                finally:
                    cap.ctx = None
            return cap._orig_mirror(q, v)

        def rec_make_table(fn, qint):
            tb = cap._orig_make_table(fn, qint)
            cap.tables.append((cap.ctx, tuple(qint), tb))
            return tb

        plugin_base.mirror_quantizer = rec_mirror
        fva.make_table = rec_make_table
        return self

    def __exit__(self, *exc):
        self._pb.mirror_quantizer = self._orig_mirror
        self._fva.make_table = self._orig_make_table
        return False


def check_table_identity(capture: TableCapture, spec: dict, kern: dict,
                         comb) -> dict:
    """(d) Rebuild every captured table from dumped scalars only and diff
    float_table entry-for-entry; reconcile with the compiled comb's tables."""
    by_name = {nd["name"]: nd for nd in spec["nodes"]}
    smd = by_name["sm"]
    scaler = float(smd["input_scaler"])
    eps = float(smd["epsilon"])

    # per-context: (fn, iq kif per element, iq modes, oq kif, oq modes)
    def lut_ctx(nm):
        nd = by_name[nm]
        a = kern[f"{nm}__iqkif0"].astype(np.int64)
        kifs = a.reshape(3, -1).T                    # ravel order == FVArray's
        return dict(fn=FN_NP[nd["fn"]], iq_kifs=kifs,
                    iq_modes=(nd["iq_round"], nd["iq_overflow"]),
                    oq_kif=tuple(nd["oq_kif"]),
                    oq_modes=(nd["oq_round"], nd["oq_overflow"]))

    def sm_ctx(prefix, fn):
        return dict(fn=fn, iq_kifs=None,             # single triple, broadcast
                    iq_kif1=tuple(smd[f"{prefix}_iq_kif"]),
                    iq_modes=(smd[f"{prefix}_iq_round"],
                              smd[f"{prefix}_iq_overflow"]),
                    oq_kif=tuple(smd[f"{prefix}_oq_kif"]),
                    oq_modes=(smd[f"{prefix}_oq_round"],
                              smd[f"{prefix}_oq_overflow"]))

    ctxs = {
        "act1": lut_ctx("act1"),
        "act2": lut_ctx("act2"),
        "sm_exp": sm_ctx("exp", lambda x: np.exp(-x * scaler)),
        "sm_inv": sm_ctx("inv", lambda x: 1.0 / (x + eps)),
    }

    res: dict = {"tables": [], "pass": True}
    n_expected_total = 0
    for name, cfg in ctxs.items():
        pre = capture.pre_iq.get(name)
        if pre is None:
            res["tables"].append({"name": name, "error": "no pre-iq capture"})
            res["pass"] = False
            continue
        n_elem = len(pre)
        if cfg["iq_kifs"] is not None:
            assert len(cfg["iq_kifs"]) == n_elem, \
                f"{name}: {n_elem} traced elements vs {len(cfg['iq_kifs'])} dumped"
            kif_of = lambda j: tuple(int(v) for v in cfg["iq_kifs"][j])  # noqa: E731
        else:
            kif_of = lambda j: cfg["iq_kif1"]  # noqa: E731

        # post-iq interval per element via the ported interval arithmetic,
        # then dedup by (domain, oq kif) in first-occurrence ravel order —
        # exactly mirroring alkaid's RetardedFVArray.quantize local_tables
        expected: list[tuple] = []
        seen = set()
        for j in range(n_elem):
            dom = qint_quantize_port(*pre[j], *kif_of(j), *cfg["iq_modes"])
            key = (dom, cfg["oq_kif"])
            if key not in seen:
                seen.add(key)
                expected.append(dom)
        n_expected_total += len(expected)

        captured = [(qint, tb) for (ctx, qint, tb) in capture.tables
                    if ctx == name]
        entry: dict = {"name": name, "n_tables_alkaid": len(captured),
                       "n_tables_rebuilt": len(expected)}
        if len(captured) != len(expected):
            entry["error"] = "table count mismatch"
            res["tables"].append(entry)
            res["pass"] = False
            continue

        oq = q_np(*cfg["oq_modes"])
        k, i, f = cfg["oq_kif"]
        per = []
        for idx, ((qmin, qmax, qstep), tb) in enumerate(captured):
            dom = expected[idx]
            dom_ok = (dom[0] == qmin and dom[1] == qmax
                      and (dom[2] is None or dom[2] == qstep))
            lo, hi, step = qmin, qmax, qstep          # alkaid's own domain
            n = round(abs(hi - lo) / step) + 1 if hi != lo else 1
            grid = np.linspace(lo, hi, n)
            rebuilt = oq(cfg["fn"](grid), k, i, f)
            ft = np.asarray(tb.float_table, dtype=np.float64)
            err = float(np.abs(rebuilt - ft).max())
            rec = {"table": f"{name}[{idx}]",
                   "domain": [float(lo), float(hi), float(step)],
                   "domain_rebuilt_ok": bool(dom_ok),
                   "n": int(n), "max_abs_diff": err}
            if err != 0.0:
                bad = int(np.abs(rebuilt - ft).argmax())
                rec["first_divergence"] = {
                    "index": bad, "x": float(grid[bad]),
                    "alkaid": float(ft[bad]), "rebuilt": float(rebuilt[bad])}
            per.append(rec)
            res["pass"] = res["pass"] and dom_ok and err == 0.0
        entry["per_table"] = per
        res["tables"].append(entry)

    # reconcile with the compiled comb: every surviving table must be one of
    # the captured (hence rebuilt-exact) tables; const/2-entry tables are
    # legitimately folded away by alkaid before reaching the comb
    cap_by_hash = {tb.spec.hash: (ctx, qint)
                   for (ctx, qint, tb) in capture.tables}
    comb_tables = list(comb.lookup_tables or ())
    comb_rec = []
    all_matched = True
    for idx, tb in enumerate(comb_tables):
        hit = cap_by_hash.get(tb.spec.hash)
        comb_rec.append({"comb_index": idx, "n": len(tb),
                         "matched_capture": hit[0] if hit else None})
        all_matched = all_matched and hit is not None
    res["comb_tables"] = {"count": len(comb_tables), "entries": comb_rec,
                          "all_matched_to_captures": all_matched}
    res["n_tables_captured_total"] = len(capture.tables)
    res["n_tables_rebuilt_total"] = n_expected_total
    res["pass"] = res["pass"] and all_matched
    return res


# --- main ---------------------------------------------------------------------

def main() -> int:
    """Run checks (a), (b), (c), (d) and write out/trace_check.json."""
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
    x_real = d["x"][d["idx_test"][:N_REAL]]
    y_keras_real = model.predict(x_real, verbose=0).astype(np.float64)

    report: dict = {
        "model": spec["model"], "input_shape": spec["input_shape"],
        "n_samples_grid": N_SAMPLES, "n_samples_real": N_REAL, "seed": SEED,
        "new_ops_exercised": ["lut(tanh)", "lut(sigmoid)", "softmax"],
        "lut_class": "hgq.layers.QUnaryFunctionLUT",
        "softmax_class": "hgq.layers.QSoftmax",
    }

    # (a) alkaid trace vs keras — needs the QSoftmax rank fix first;
    # instrumented so (d) sees every table built
    h_before, h_after = _install_qsoftmax_rank_fix()
    with TableCapture(model) as capture:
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
        "n_lookup_tables_in_comb": len(comb.lookup_tables or ()),
        "max_abs_err_gridinputs": err_a,
        "max_abs_err_testdigits": err_a_real,
        "require": "max_abs_err == 0.0 exactly",
        "qsoftmax_handler": {"hgq_plugin_default": h_before, "used": h_after},
        "alkaid_softmax_rank_bug": ALKAID_SOFTMAX_RANK_BUG,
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
        "rounding_semantics": "exact — every quantizer replayed through "
                              "quantizers' own get_fixed_quantizer_np with the "
                              "DUMPED round/overflow modes plus the k+i+f<=0 "
                              "zeroing guard; lut = oq(fn(edge-quantized x)); "
                              "softmax = e*d with the four dumped "
                              "sub-quantizers, inv_iq wrap reproduced",
        "pass": err_c == 0.0 and err_c_real == 0.0,
    }
    if err_c != 0.0:
        # localise: which output element diverges first
        bad = np.unravel_index(np.abs(y_np - y_keras).argmax(), y_np.shape)
        report["c_dump_replay"]["divergence"] = {
            "at": [int(v) for v in bad],
            "keras": float(y_keras[bad]), "replay": float(y_np[bad]),
        }

    # (d) table identity
    report["d_table_identity"] = check_table_identity(capture, spec, kern, comb)

    report["kif_shapes"] = {
        k.replace("__iqkif0", ""): list(kern[k].shape)
        for k in sorted(kern) if k.endswith("__iqkif0")
    }
    report["kernel_shapes"] = {
        k: list(kern[k].shape) for k in sorted(kern) if "iqkif" not in k
    }
    report["pass"] = all(report[s]["pass"] for s in (
        "a_alkaid_trace", "b_kif_granularity", "c_dump_replay",
        "d_table_identity"))

    (OUT / "trace_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nwrote {OUT/'trace_check.json'}   overall pass={report['pass']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
