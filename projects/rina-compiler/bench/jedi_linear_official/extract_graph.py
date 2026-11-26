"""
Extract the FULL JEDI-linear functional graph (topology + HGQ-quantised
weights) from a trained .keras checkpoint — including the branching interaction
block — so Graphite can fold the *actual* model, not a linearised surrogate.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/jedi_linear_official/extract_graph.py \
        <model.keras> <out_dir>

Writes <out_dir>/graph.json (nodes + inbound connectivity, op mapping, feature
sizes, activation) and <out_dir>/kernels.npz (quantised einsum kernels). The
heterograph-env consumers (demo_graphite_jedi.py, emit_rtl.py, debug_layers.py
via graph_import.py) rebuild the NN-IR 1:1 from this — a faithful import of
the real model, branch and all.

JEDI-linear layer mapping:
  InputLayer               -> input
  QEinsumDenseBatchnorm    -> embedding (per-particle: eq 'bnc,cC->bnC', particle
                              dim == N) | dense (flat: eq 'bc,...' or particle dim 1)
  QSum                     -> sumpool (reduces the particle axis)
  QAdd                     -> add (broadcast residual join)
"""
import json
import sys
from pathlib import Path

import numpy as np
import hgq  # noqa: F401
import keras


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


def _kernel(layer):
    """The layer's raw (non-quantiser) kernel weight as float32, or None."""
    for w in layer.weights:
        if "kernel" in w.name and "quant" not in w.name.lower():
            return np.asarray(w).astype(np.float32)
    return None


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

    QAdd holds a MultipleQuantizers (one per input) — take elementwise maxima.
    These are the rounding points of the trained function: HGQ quantises each
    layer's INPUT, so a producer's effective output precision is its
    consumers' iq. The Graphite import needs them for faithful requantisation.
    """
    kif = None
    for q in _iq_quantizers(layer):
        k, i, f = (np.asarray(t) for t in q.kif)
        cur = (float(k.max()), float(i.max()), float(f.max()))
        kif = cur if kif is None else tuple(max(a, b) for a, b in zip(kif, cur))
    return [int(x) for x in kif] if kif else None


def _iq_kif_elem(layer, in_shapes):
    """PER-ELEMENT (k, i, f) arrays for each input edge, broadcast to the
    full input shape — HGQ's quantizers are heterogeneous per element (some
    elements are pruned to zero width entirely), and each consumer edge
    rounds its own copy of the producer tensor. Returns
    ``[np.stack([k, i, f]) with shape (3, *in_shape) per input]`` or []."""
    out = []
    for q, shp in zip(_iq_quantizers(layer), in_shapes):
        k, i, f = (np.asarray(t, dtype=np.int32) for t in q.kif)
        # kif tensors carry a leading batch axis of 1 — drop, then broadcast
        arrs = []
        for a in (k, i, f):
            a = a[0] if a.ndim == len(shp) + 1 else a
            arrs.append(np.broadcast_to(a, shp))
        out.append(np.stack(arrs).astype(np.int32))
    return out


def main(model_path: str, out_dir: str) -> int:
    """Extract the trained model's functional graph + quantised weights.

    Args:
        model_path: the trained .keras checkpoint.
        out_dir: where graph.json (topology + iq widths) and kernels.npz
            (quantised einsum kernels + per-edge quantizers) are written.

    Returns:
        0 on success.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = keras.models.load_model(model_path)
    in_layer = next(l for l in model.layers if type(l).__name__ == "InputLayer")
    _, n_particles, n_features = in_layer.output.shape

    nodes, kernels = [], {}
    shape_of: dict[str, list[int]] = {}
    for l in model.layers:
        cls = type(l).__name__
        oshape = [d for d in l.output.shape[1:]]     # drop batch
        node = {"name": l.name, "class": cls, "inbound": _producers(l),
                "out_shape": oshape}
        shape_of[l.name] = oshape
        kif = _iq_kif(l)
        if kif is not None:
            node["iq_kif"] = kif
            # per-element, per-input-edge quantizer arrays for the emit bridge
            in_shapes = [shape_of[p] for p in node["inbound"]]
            for j, arr in enumerate(_iq_kif_elem(l, in_shapes)):
                kernels[f"{l.name}__iqkif{j}"] = arr
        if cls == "InputLayer":
            node["op"] = "input"
        elif "EinsumDense" in cls:
            raw = _kernel(l)
            node["in"], node["out"] = int(raw.shape[0]), int(raw.shape[1])
            act = getattr(l, "activation", None)
            node["relu"] = bool(act) and getattr(act, "__name__", "") == "relu"
            per_particle = l.equation.startswith("bnc") and len(oshape) >= 2 and oshape[0] == n_particles
            node["op"] = "embedding" if per_particle else "dense"
            # Use the layer's own qkernel/qbias properties: for
            # QEinsumDenseBatchnorm these are the BATCHNORM-FUSED quantised
            # values (kernel x gamma/sqrt(var), bias - mean*scaler). The
            # earlier kq(raw_kernel) dump was the UNFUSED kernel — pairing it
            # with the fused bias silently broke functional correctness.
            kernels[l.name] = np.asarray(l.qkernel).astype(np.float32)
            qb = getattr(l, "qbias", None)
            if qb is not None:
                kernels[l.name + "__bias"] = np.asarray(qb).astype(np.float32).reshape(-1)
        elif cls == "QSum":
            node["op"] = "sumpool"
            node["scale"] = float(l.scale)   # power-of-two post-sum scale
        elif cls == "QAdd":
            node["op"] = "add"
        else:
            node["op"] = "unknown:" + cls
        nodes.append(node)

    spec = {"model": Path(model_path).name, "n_particles": int(n_particles),
            "n_features": int(n_features), "nodes": nodes}
    (out / "graph.json").write_text(json.dumps(spec, indent=2))
    np.savez(out / "kernels.npz", **kernels)
    print(f"wrote {out/'graph.json'} + {out/'kernels.npz'}")
    for nd in nodes:
        print(f"  {nd['name']:28} {nd['op']:10} in={nd.get('inbound')} out={nd['out_shape']}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
