"""Extract the trained LUT-digits functional graph (topology + HGQ-quantised
weights + table-quantizer scalars) from a .keras checkpoint into the dump that
Graphite's ``ir/graph_import.py`` imports (graph.json + kernels.npz).

This is ``bench/cnn_ops/extract_graph.py`` EXTENDED with the two table ops the
third oracle exercises: ``lut`` (QUnaryFunctionLUT) and ``softmax`` (QSoftmax).
The dump format is otherwise identical, so a single importer reads all benches.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/lut_digits/extract_graph.py \
        bench/lut_digits/models/lut_digits.keras bench/lut_digits/graph

Layer mapping:
    InputLayer         -> input
    QConv2D            -> conv       (kernel PRE-FLATTENED to (kh*kw*Cin, Cout))
    QUnaryFunctionLUT  -> lut        (NEW: elementwise table lookup)
    QSoftmax           -> softmax    (NEW: stable quantized softmax)
    QMaxPooling2D      -> maxpool
    QAveragePooling2D  -> avgpool    (kept for format parity with cnn_ops)
    keras LeakyReLU    -> leakyrelu  (kept for format parity with cnn_ops)
    keras Flatten      -> flatten
    QDense             -> dense

NEW OP FIELDS (everything else is byte-for-byte the cnn_ops contract):

  lut       ``fn`` = the activation's __name__ ("tanh" / "sigmoid"), the usual
            ``iq_kif`` triple + ``<name>__iqkif0`` (3, *in_shape) int32 array —
            the lut's iq IS the consumer-edge quantizer, same as every other
            layer — PLUS the table contract:
              iq_round / iq_overflow    the iq's exact rounding/overflow modes
                                        (dumped, not assumed; RND/WRAP expected)
              oq_kif                    [k, i, f] of the OUTPUT (table) quantizer
                                        — must be a SINGLE per-tensor triple
                                        (allow_heterogeneous_table=False); a
                                        per-element table is unrepresentable in
                                        Graphite and the extractor raises
              oq_round / oq_overflow    dumped modes (RND/SAT_SYM expected for
                                        the default 'table' oq)
            The extractor STOPS with a clear error if enable_iq/enable_oq are
            not both True, or if any of iq/oq carry a scaler or affine —
            Graphite does not support scaled/affined quantizers.

  softmax   NO ``iq_kif`` (QSoftmax default enable_iq=False — the subtraction
            max(x) - x happens on the producer's exact values). Fields:
              axes            list of reduction axes. NOTE: these are the
                              BATCH-INCLUSIVE indices exactly as QSoftmax.build
                              normalised them (e.g. [1] for a (batch, 10)
                              input) — dumped as-is, consumers must not
                              re-normalise them against the batchless shape
              stable          must be True (the only mode in the contract)
              input_scaler    dumped as the real value; asserted == 1.0 for v1
              exp_iq_kif / exp_iq_round / exp_iq_overflow
              exp_oq_kif / exp_oq_round / exp_oq_overflow
              inv_iq_kif / inv_iq_round / inv_iq_overflow
              inv_oq_kif / inv_oq_round / inv_oq_overflow
                              the four sub-quantizers of the two internal
                              tables: exp_table computes exp(-x*input_scaler)
                              of (max - x); inv_table computes
                              1 / (sum + epsilon). All four kif must be SINGLE
                              triples (allow_heterogeneous_table=False). The
                              table oqs are RND_CONV/SAT with k=0 by HGQ
                              construction — dumped, not assumed.
              epsilon         keras.src.backend.epsilon(), the additive term in
                              the inv table (1e-7 expected)

kernels.npz: same conventions as cnn_ops — conv kernels pre-flattened
(kh*kw*Cin, Cout), dense (K, N), ``__bias`` vectors, and ``__iqkif0`` arrays
for EVERY layer with an input quantizer, including both lut layers; NOT for
softmax (it has no iq).

WHY CLASS-NAME DISPATCH, NOT isinstance: hgq's ``QConv2D`` does NOT subclass
``keras.layers.Conv2D`` — we classify on ``type(l).__name__``. Note that
``QAffinedUnaryFunctionLUT`` is deliberately NOT accepted: its trained
scale/bias fold into the table domain, a contract Graphite does not have yet.

CONV KERNEL LAYOUT (the contract graphite relies on): keras stores the conv
kernel as (kh, kw, Cin, Cout); we ``np.reshape`` it to (kh*kw*Cin, Cout) with
NO transpose, i.e. row = (ki*kw + kj)*Cin + c — kernel position OUTERMOST,
input channel INNERMOST.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import hgq  # noqa: F401  (registers the HGQ keras serializables)
import keras

CONV_CLASSES = ("QConv2D",)
MAXPOOL_CLASSES = ("QMaxPooling2D", "QMaxPool2D")
AVGPOOL_CLASSES = ("QAveragePooling2D", "QAvgPool2D")
DENSE_CLASSES = ("QDense",)
FLATTEN_CLASSES = ("Flatten",)
LEAKYRELU_CLASSES = ("LeakyReLU",)
LUT_CLASSES = ("QUnaryFunctionLUT",)
SOFTMAX_CLASSES = ("QSoftmax",)


def _producers(layer) -> list[str]:
    """Names of the layers feeding `layer`, in input order (via _keras_history)."""
    inp = getattr(layer, "input", None)
    if inp is None:
        return []
    tensors = inp if isinstance(inp, (list, tuple)) else [inp]
    names = []
    for t in tensors:
        hist = getattr(t, "_keras_history", None)
        if hist is not None:
            op = hist[0] if isinstance(hist, tuple) else hist.operation
            names.append(op.name)
    return names


def _iq_quantizers(layer):
    """The layer's learned input quantizer(s), unwrapped, in input order."""
    if not getattr(layer, "enable_iq", True):
        return []
    try:
        iq = layer.iq
    except Exception:
        return []
    if iq is None:
        return []
    qs = [iq] if hasattr(iq, "quantizer") else list(getattr(iq, "quantizers", []))
    return [getattr(q, "quantizer", q) for q in qs]


def _iq_kif(layer):
    """Max (k, i, f) of the layer's learned input quantizer(s), or None.

    HGQ quantises each layer's INPUT, so a producer's effective output
    precision is its consumers' iq. These maxima are the per-tensor summary
    the Graphite import uses to size wide non-rounding accumulators.
    """
    kif = None
    for q in _iq_quantizers(layer):
        k, i, f = (np.asarray(t) for t in q.kif)
        cur = (float(k.max()), float(i.max()), float(f.max()))
        kif = cur if kif is None else tuple(max(a, b) for a, b in zip(kif, cur))
    return [int(x) for x in kif] if kif else None


def _iq_kif_elem(layer, in_shapes):
    """PER-ELEMENT (k, i, f) arrays per input edge, broadcast to the full input
    shape. Returns ``[(3, *in_shape) int32 array per input]``.

    The kif tensors carry a leading batch axis of 1 (and, when the quantizer is
    homogeneous over an axis, a 1 there too) — drop the batch axis, then
    broadcast to the real input shape.
    """
    out = []
    for q, shp in zip(_iq_quantizers(layer), in_shapes):
        k, i, f = (np.asarray(t, dtype=np.int32) for t in q.kif)
        arrs = []
        for a in (k, i, f):
            a = a[0] if a.ndim == len(shp) + 1 else a
            arrs.append(np.broadcast_to(a, shp))
        out.append(np.stack(arrs).astype(np.int32))
    return out


def _single_triple(q, what: str) -> list[int]:
    """[k, i, f] ints from a quantizer whose kif MUST be a single per-tensor
    triple (after dropping the leading batch axis). Raises otherwise."""
    k, i, f = (np.asarray(keras.ops.convert_to_numpy(t)) for t in q.kif)
    for nm, a in (("k", k), ("i", i), ("f", f)):
        elem = a[0] if a.ndim >= 1 else a          # drop the leading batch axis
        if np.asarray(elem).size != 1:
            raise ValueError(
                f"{what}: {nm} has shape {a.shape} — expected a SINGLE "
                f"per-tensor triple (is allow_heterogeneous_table False?)")
    return [int(round(float(k.ravel()[0]))), int(round(float(i.ravel()[0]))),
            int(round(float(f.ravel()[0])))]


def _assert_plain_quantizer(layer_name: str, qname: str, q) -> None:
    """STOP unless the Quantizer wrapper has neither scaler nor affine —
    Graphite does not support scaled/affined quantizers."""
    if q.scaler is not None or q.affine is not None:
        raise ValueError(
            f"{layer_name}.{qname}: scaler={q.scaler!r} affine={q.affine!r} — "
            f"Graphite does not support quantizer scaler/affine; refusing to dump")


def _is_relu(layer) -> bool:
    """True if the layer's fused activation is relu."""
    act = getattr(layer, "activation", None)
    return bool(act) and getattr(act, "__name__", "") == "relu"


def main(model_path: str, out_dir: str) -> int:
    """Extract topology + quantised weights into <out_dir>/graph.json + kernels.npz.

    Args:
        model_path: the trained .keras checkpoint.
        out_dir: destination for graph.json and kernels.npz.

    Returns:
        0 on success.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(model_path)
    in_layer = next(l for l in model.layers if type(l).__name__ == "InputLayer")
    input_shape = [int(d) for d in in_layer.output.shape[1:]]

    nodes: list[dict] = []
    kernels: dict[str, np.ndarray] = {}
    shape_of: dict[str, list[int]] = {}

    for l in model.layers:
        cls = type(l).__name__
        oshape = [int(d) for d in l.output.shape[1:]]        # drop batch axis
        node = {"name": l.name, "class": cls, "inbound": _producers(l),
                "out_shape": oshape}
        shape_of[l.name] = oshape

        kif = _iq_kif(l)
        if kif is not None:
            node["iq_kif"] = kif
            in_shapes = [shape_of[p] for p in node["inbound"]]
            for j, arr in enumerate(_iq_kif_elem(l, in_shapes)):
                kernels[f"{l.name}__iqkif{j}"] = arr

        if cls == "InputLayer":
            node["op"] = "input"
        elif cls in CONV_CLASSES:
            qk = np.asarray(keras.ops.convert_to_numpy(l.qkernel)).astype(np.float32)
            kh, kw, cin, cout = qk.shape
            # Row-major flatten of (kh, kw, Cin) -> window volume. NO transpose.
            kernels[l.name] = qk.reshape(kh * kw * cin, cout)
            qb = getattr(l, "qbias", None)
            if qb is None:
                raise ValueError(f"{l.name}: conv without bias is not supported")
            kernels[l.name + "__bias"] = np.asarray(
                keras.ops.convert_to_numpy(qb)).astype(np.float32).reshape(-1)
            in_spatial = [int(d) for d in l.input.shape[1:]]
            node.update({
                "op": "conv",
                "in": int(kh * kw * cin),          # WINDOW VOLUME
                "out": int(cout),
                "kernel_size": [int(kh), int(kw)],
                "strides": [int(s) for s in l.strides],
                "padding": str(l.padding),         # "valid" OR "same"
                "in_spatial": in_spatial,          # [H, W, Cin]
                "relu": _is_relu(l),
            })
        elif cls in LUT_CLASSES:
            # QUnaryFunctionLUT: elementwise y = oq(fn(iq(x))). The iq is the
            # consumer-edge quantizer (dumped above like every layer); the oq
            # is the table's output grid and must be per-tensor.
            if not (l.enable_iq is True and l.enable_oq is True):
                raise ValueError(
                    f"{l.name}: enable_iq={l.enable_iq} enable_oq={l.enable_oq} "
                    f"— the lut contract requires both True")
            _assert_plain_quantizer(l.name, "iq", l.iq)
            _assert_plain_quantizer(l.name, "oq", l.oq)
            fn = getattr(l.activation, "__name__", None)
            if fn not in ("tanh", "sigmoid"):
                raise ValueError(f"{l.name}: unsupported lut fn {fn!r}")
            node.update({
                "op": "lut",
                "fn": fn,
                "iq_round": str(l.iq.quantizer.round_mode),
                "iq_overflow": str(l.iq.quantizer.overflow_mode),
                "oq_kif": _single_triple(l.oq.quantizer, f"{l.name}.oq"),
                "oq_round": str(l.oq.quantizer.round_mode),
                "oq_overflow": str(l.oq.quantizer.overflow_mode),
            })
        elif cls in SOFTMAX_CLASSES:
            # QSoftmax (stable): t = max(x, axes) - x; e = exp_oq(exp(-t_q *
            # input_scaler)) with t_q = exp_iq(t); s = sum(e, axes);
            # d = inv_oq(1 / (inv_iq(s) + epsilon)); y = e * d.
            if l.enable_iq:
                raise ValueError(f"{l.name}: enable_iq must be False (default)")
            assert "iq_kif" not in node, f"{l.name}: unexpected iq dump"
            if l.stable is not True:
                raise ValueError(f"{l.name}: stable={l.stable!r} — the softmax "
                                 f"contract covers stable=True only")
            if l._allow_heterogeneous_table is not False:
                raise ValueError(f"{l.name}: allow_heterogeneous_table must be "
                                 f"False — per-element tables are unrepresentable")
            scaler = float(l.input_scaler)
            if scaler != 1.0:
                raise ValueError(f"{l.name}: input_scaler={scaler} — v1 of the "
                                 f"contract requires 1.0 (dumped for the record)")
            sub = {}
            for prefix, tab in (("exp", l.exp_table), ("inv", l.inv_table)):
                for qn in ("iq", "oq"):
                    q = getattr(tab, qn)
                    _assert_plain_quantizer(f"{l.name}.{prefix}_table", qn, q)
                    sub[f"{prefix}_{qn}_kif"] = _single_triple(
                        q.quantizer, f"{l.name}.{prefix}_table.{qn}")
                    sub[f"{prefix}_{qn}_round"] = str(q.quantizer.round_mode)
                    sub[f"{prefix}_{qn}_overflow"] = str(q.quantizer.overflow_mode)
            node.update({
                "op": "softmax",
                # BATCH-INCLUSIVE indices, exactly as QSoftmax.build normalised
                # them (e.g. [1] for a (batch, 10) input) — dumped as-is.
                "axes": [int(a) for a in l.axes],
                "stable": bool(l.stable),
                "input_scaler": scaler,
                **sub,
                "epsilon": float(keras.src.backend.epsilon()),
            })
        elif cls in MAXPOOL_CLASSES:
            node.update({
                "op": "maxpool",
                "pool_size": [int(p) for p in l.pool_size],
                "strides": [int(s) for s in l.strides],
                "padding": str(l.padding),
                "in_spatial": [int(d) for d in l.input.shape[1:]],
            })
        elif cls in AVGPOOL_CLASSES:
            pool = [int(p) for p in l.pool_size]
            pad = str(l.padding)
            if pad != "valid":
                raise ValueError(
                    f"{l.name}: avgpool padding={pad!r} is not in the dump "
                    f"contract — only 'valid' has a uniform divisor")
            node.update({
                "op": "avgpool",
                "pool_size": pool,
                "strides": [int(s) for s in l.strides],
                "padding": pad,
                "in_spatial": [int(d) for d in l.input.shape[1:]],
                "count": int(np.prod(pool)),
            })
        elif cls in LEAKYRELU_CLASSES:
            node.update({
                "op": "leakyrelu",
                "alpha": float(l.negative_slope),
            })
        elif cls in FLATTEN_CLASSES:
            node["op"] = "flatten"
        elif cls in DENSE_CLASSES:
            qk = np.asarray(keras.ops.convert_to_numpy(l.qkernel)).astype(np.float32)
            kernels[l.name] = qk                    # (K, N) already
            qb = getattr(l, "qbias", None)
            if qb is None:
                raise ValueError(f"{l.name}: dense without bias is not supported")
            kernels[l.name + "__bias"] = np.asarray(
                keras.ops.convert_to_numpy(qb)).astype(np.float32).reshape(-1)
            node.update({"op": "dense", "in": int(qk.shape[0]),
                         "out": int(qk.shape[1]), "relu": _is_relu(l)})
        else:
            node["op"] = "unknown:" + cls
        nodes.append(node)

    unknown = [n["name"] for n in nodes if n["op"].startswith("unknown:")]
    if unknown:
        raise ValueError(f"unmapped layers: {unknown}")

    spec = {"model": Path(model_path).name, "input_shape": input_shape,
            "nodes": nodes}
    (out / "graph.json").write_text(json.dumps(spec, indent=2))
    np.savez(out / "kernels.npz", **kernels)

    print(f"wrote {out/'graph.json'} + {out/'kernels.npz'}")
    for nd in nodes:
        extra = ""
        if nd["op"] == "conv":
            extra = (f" in={nd['in']}(={nd['kernel_size'][0]}x"
                     f"{nd['kernel_size'][1]}x{nd['in_spatial'][2]}) "
                     f"out={nd['out']} pad={nd['padding']} relu={nd['relu']}")
        elif nd["op"] in ("maxpool", "avgpool"):
            extra = f" pool={nd['pool_size']} strides={nd['strides']}"
            if nd["op"] == "avgpool":
                extra += f" count={nd['count']}"
        elif nd["op"] == "lut":
            extra = (f" fn={nd['fn']} iq={nd['iq_round']}/{nd['iq_overflow']} "
                     f"oq_kif={nd['oq_kif']} oq={nd['oq_round']}/{nd['oq_overflow']}")
        elif nd["op"] == "softmax":
            extra = (f" axes={nd['axes']} stable={nd['stable']} "
                     f"scaler={nd['input_scaler']} eps={nd['epsilon']} "
                     f"exp_iq={nd['exp_iq_kif']} exp_oq={nd['exp_oq_kif']} "
                     f"inv_iq={nd['inv_iq_kif']} inv_oq={nd['inv_oq_kif']}")
        elif nd["op"] == "dense":
            extra = f" in={nd['in']} out={nd['out']} relu={nd['relu']}"
        print(f"  {nd['name']:8} {nd['op']:10} out={nd['out_shape']}"
              f" iq_kif={nd.get('iq_kif')}{extra}")
    print("kernels.npz keys:")
    for k in sorted(kernels):
        print(f"  {k:22} {kernels[k].shape} {kernels[k].dtype}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
