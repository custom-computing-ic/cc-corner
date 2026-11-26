"""Extract the trained CNN-ops functional graph (topology + HGQ-quantised
weights) from a .keras checkpoint into the dump that Graphite's
``ir/graph_import.py`` imports (graph.json + kernels.npz).

This is ``bench/cnn_digits/extract_graph.py`` EXTENDED with the three ops the
second oracle exercises: conv ``padding='same'``, ``avgpool``, ``leakyrelu``.
The dump format is otherwise identical, so a single importer reads both benches.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/cnn_ops/extract_graph.py \
        bench/cnn_ops/models/cnn_ops.keras bench/cnn_ops/graph

Layer mapping:
    InputLayer         -> input
    QConv2D            -> conv       (kernel PRE-FLATTENED to (kh*kw*Cin, Cout);
                                      `padding` is "valid" OR "same")
    keras LeakyReLU    -> leakyrelu  (+ `alpha`; no quantizer of its own)
    QAveragePooling2D  -> avgpool    (+ `count` = ph*pw, the exact divisor)
    QMaxPooling2D      -> maxpool    (kept for format parity with cnn_digits)
    keras Flatten      -> flatten    (no quantizer of its own)
    QDense             -> dense

NEW OP FIELDS (everything else is byte-for-byte the cnn_digits contract):

  avgpool    pool_size [ph, pw], strides [sh, sw], padding, in_spatial
             [H, W, C], and `count` = ph*pw — the EXACT divisor Keras/Alkaid
             use. Emitted only for 'valid' padding, where every window is full
             so the divisor is a single constant; Alkaid's ReplayPool divides by
             ``sum(mask)`` per window, which for 'valid' is uniformly ph*pw.
             With ph*pw a power of two the average is a right shift, which is
             how Graphite lowers it. A 'same'-padded avgpool would need a
             per-window divisor and is deliberately not in the contract yet.

  leakyrelu  `alpha`, the negative slope (keras' `negative_slope`). No `iq_kif`
             key: plain `keras.layers.LeakyReLU` carries no quantizer, so the
             producer's rounding is imposed by the NEXT quantised consumer.

  conv       `padding` may now be "same". Keras splits 'same' padding
             ASYMMETRICALLY, pad_before = pad_total // 2 (see
             bench/cnn_ops/out/trace_check.json, key `d1_same_padding_offsets`,
             which measures it rather than asserting it).

WHY CLASS-NAME DISPATCH, NOT isinstance: hgq's ``QConv2D`` does NOT subclass
``keras.layers.Conv2D`` — it subclasses keras' internal ``BaseConv`` — so
``isinstance(l, keras.layers.Conv2D)`` is False for every HGQ conv layer.
We classify on ``type(l).__name__``. Note the ALIASES: ``hgq.layers.QMaxPool2D``
is really ``QMaxPooling2D`` and ``hgq.layers.QAvgPool2D`` is really
``QAveragePooling2D``; both spellings are accepted.

CONV KERNEL LAYOUT (the contract graphite relies on): keras stores the conv
kernel as (kh, kw, Cin, Cout); we ``np.reshape`` it to (kh*kw*Cin, Cout) with
NO transpose. That is a row-major flatten of the first three axes, i.e.
kernel-position OUTERMOST and input-channel INNERMOST:

    row = (ki * kw + kj) * Cin + c

The consumer's im2col must build its window vector in exactly that order — and
for 'same' padding it must apply Keras' asymmetric pad split before doing so.
Pre-flattening is what lets ``graph_import.dense_qint`` treat a conv as a dense
layer with fan-in ``nd["in"] = kh*kw*Cin`` (the WINDOW VOLUME).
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
    shape. HGQ quantizers are heterogeneous per element (some elements are
    pruned to zero width), and each consumer edge rounds its own copy of the
    producer tensor. Returns ``[(3, *in_shape) int32 array per input]``.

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
                # 'same' avgpool has a per-window divisor (keras counts only the
                # in-bounds taps); `count` would not be a single constant.
                raise ValueError(
                    f"{l.name}: avgpool padding={pad!r} is not in the dump "
                    f"contract — only 'valid' has a uniform divisor")
            node.update({
                "op": "avgpool",
                "pool_size": pool,
                "strides": [int(s) for s in l.strides],
                "padding": pad,
                "in_spatial": [int(d) for d in l.input.shape[1:]],
                # the EXACT divisor: every 'valid' window is full, so the
                # average is sum / (ph*pw). Power of two => a right shift.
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
        elif nd["op"] == "leakyrelu":
            extra = f" alpha={nd['alpha']}"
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
