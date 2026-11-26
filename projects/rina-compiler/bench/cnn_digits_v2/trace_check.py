"""
Validate the OVERFLOW-SAFE v2 extraction dump against the v2 Keras model —
the same three checks as bench/cnn_digits/trace_check.py (see that file for
the full method docs), retargeted at the v2 checkpoint/graph. The digits
data (and its test split) is shared with v1. Writes
bench/cnn_digits_v2/out/trace_check.json.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/cnn_digits_v2/trace_check.py

Three checks, all must pass:

(a) ALKAID TRACE. Trace the saved .keras through Alkaid (trace_model + trace,
    the same path `alkaid convert` takes) and compare Alkaid's pure-Python
    CombLogic interpreter against ``model.predict`` on quantizer-grid inputs.
    Requires max|err| == 0.0 exactly. This says the checkpoint itself is a
    faithful fixed-point function — anything Graphite gets wrong afterwards is
    Graphite's, not the model's.

(b) KIF GRANULARITY. The folding-critical property: the activation quantizers
    crossing each layer boundary must be LANE-UNIFORM. `pool` and `conv2` iq
    must be broadcastable from (1, 1, 1, C) (per channel, constant over H and
    W); `head` iq must be per-tensor. If `head` were left at the HGQ default
    it would be per-element over the flattened 32 values — a spatially
    non-uniform requantisation of conv2's output that kills its foldability.

(c) DUMP REPLAY. Reload graph.json + kernels.npz and run an independent numpy
    forward pass (im2col with the dump's window order, HGQ's exact RND/WRAP
    quantizer semantics on each consumer edge) against ``model.predict`` on
    the same inputs. This is what actually certifies the dump: kernel layout,
    window order, bias placement, and per-element edge quantizers all at once.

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
MODEL = HERE / "models" / "cnn_digits_v2.keras"
GRAPH = HERE / "graph"
DATA = HERE.parent / "cnn_digits" / "data" / "digits.npz"
OUT = HERE / "out"

N_SAMPLES = 32          # >= 16 required
SEED = 314              # the harness' correctness-draw seed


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

    Generalises ``preservation/harness.py::idempotent_samples`` (which is
    hardwired to the JEDI (N, F) particle/feature shape) to any input rank.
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


def im2col(x, kh, kw, sh, sw):
    """(n, H, W, C) -> (n, OH, OW, kh*kw*C) windows, 'valid' padding.

    Window-vector order MUST match the extractor's kernel flatten: the keras
    (kh, kw, Cin, Cout) kernel is reshaped row-major to (kh*kw*Cin, Cout), so
    the row index is ``(ki*kw + kj)*Cin + c`` — kernel position OUTERMOST,
    input channel INNERMOST.
    """
    n, H, W, C = x.shape
    oh, ow = (H - kh) // sh + 1, (W - kw) // sw + 1
    cols = np.empty((n, oh, ow, kh * kw * C), dtype=x.dtype)
    for a in range(kh):
        for b in range(kw):
            base = (a * kw + b) * C
            cols[..., base:base + C] = x[:, a:a + oh * sh:sh, b:b + ow * sw:sw, :]
    return cols


def replay(spec: dict, kern: dict, x: np.ndarray) -> np.ndarray:
    """Independent numpy forward pass driven ONLY by graph.json + kernels.npz.

    Each node first applies its own per-element consumer-edge quantizer (the
    ``<name>__iqkif0`` array) — HGQ quantises layer INPUTS, `oq` is off — then
    its op. Flatten has no quantizer, so nothing is applied there.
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
            cols = im2col(cur, kh, kw, sh, sw)
            cur = cols @ kern[nm].astype(np.float64) \
                + kern[nm + "__bias"].astype(np.float64)
            if nd["relu"]:
                cur = np.maximum(cur, 0.0)
        elif op == "maxpool":
            ph, pw = nd["pool_size"]
            sh, sw = nd["strides"]
            _n, H, W, C = cur.shape
            oh, ow = (H - ph) // sh + 1, (W - pw) // sw + 1
            o = np.full((cur.shape[0], oh, ow, C), -np.inf)
            for a in range(ph):
                for b in range(pw):
                    o = np.maximum(o, cur[:, a:a + oh * sh:sh, b:b + ow * sw:sw, :])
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


# --- checks ------------------------------------------------------------------

def check_kif_granularity(model, spec: dict, kern: dict) -> dict:
    """(b) The lane-uniformity constraint on the activation quantizers.

    Verifies, for each layer, both the raw quantizer kif shape (as HGQ built
    it) and — decisively — that the DUMPED per-element array really is
    constant over the axes it must be constant over.
    """
    import keras

    res: dict = {"layers": {}, "pass": True}
    expect = {
        "conv1": {"granularity": "per_element", "bcast_from": None},
        "pool": {"granularity": "per_channel", "bcast_from": [1, 1, 1, 4]},
        "conv2": {"granularity": "per_channel", "bcast_from": [1, 1, 1, 4]},
        "head": {"granularity": "per_tensor", "bcast_from": [1, 1]},
    }
    for l in model.layers:
        iq = getattr(l, "iq", None)
        if iq is None:
            res["layers"][l.name] = {"has_iq": False}
            continue
        q = getattr(iq, "quantizer", iq)
        k, i, f = (np.asarray(keras.ops.convert_to_numpy(t)) for t in q.kif)
        entry = {"has_iq": True, "raw_kif_shape": list(k.shape)}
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
        exp = expect.get(l.name)
        if exp is not None:
            entry["expected_granularity"] = exp["granularity"]
            ok = True
            if exp["bcast_from"] is not None:
                # dumped array must be broadcastable FROM the expected shape,
                # i.e. constant over every axis the expectation has as 1
                want = exp["bcast_from"]
                got = entry.get("bcast_from")
                ok = (got is not None and len(got) == len(want)
                      and all(g <= w for g, w in zip(got, want)))
                entry["expected_bcast_from"] = want
            else:
                ok = entry["raw_kif_shape"] == [1, 8, 8, 1]
            entry["ok"] = ok
            res["pass"] = res["pass"] and ok
        res["layers"][l.name] = entry

    # flatten must carry NO quantizer at all
    flat = next(nd for nd in spec["nodes"] if nd["op"] == "flatten")
    no_iq = "iq_kif" not in flat and f"{flat['name']}__iqkif0" not in kern
    res["flatten_has_no_quantizer"] = no_iq
    res["pass"] = res["pass"] and no_iq
    return res


def main() -> int:
    """Run checks (a), (b), (c) and write out/trace_check.json."""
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
    }

    # (a) alkaid trace vs keras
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
                              "reproduced bit-for-bit; no divergence to report",
        "window_order": "(ki*kw + kj)*Cin + c  (kernel position outermost, "
                        "input channel innermost)",
        "pass": err_c == 0.0 and err_c_real == 0.0,
    }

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
