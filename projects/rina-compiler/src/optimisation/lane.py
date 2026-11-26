"""Build a single-lane Op-IR kernel for one JEDI layer, with real weights.

A fold group processes N particles through the SAME per-particle kernel; the
folded RTL wrapper (fold_emit.py) instances P copies of that one lane and reuses
them over T steps. This module builds that lane kernel for a named
embedding/dense layer of the extracted JEDI graph — real trained weights + bias,
and the SAME learned qints build_nn_ir_from_graph derives (a wide non-rounding
accumulator from the layer's own iq + weight precision + fan-in growth), so the
emitted lane is bit-identical to the corresponding per-particle slice of the
official unrolled design.

`fold_lane_reduce_fields` reads the per-feature packing of the emitted kernel's
`model_out` word — needed because a *reduction* (the QSum pool) must sum each
feature across particles, and Alkaid's affine retrace drops input-constant
features from the port (JEDI emb0: 6 of 64), so the field list is authoritative
from the emitted Verilog, not assumed to be `out_features` long.

Env: a library imported by the `heterograph`-env folded-emit scripts; the
kernels it builds are emitted through the Alkaid (`~/.venvs/alkaid`) bridge.
"""
from __future__ import annotations

import math
import re

import numpy as np
from heterograph import HGraph

from ir.op import OP_IR
from ir.framework import stamp
from ir.graph_import import weight_qint


def learned_acc_qint(nd: dict, W: np.ndarray) -> tuple[dict, dict, dict]:
    """(input qint, accumulator qint, relu qint) for a dense/embedding layer,
    mirroring build_nn_ir_from_graph's `learned` profile exactly."""
    k, i, f = (int(x) for x in nd["iq_kif"])
    wq = weight_qint(W)
    IN = W.shape[0]
    acc = {"signed": True,
           "int_bits": i + wq["int_bits"] + max(1, math.ceil(math.log2(max(IN, 2)))) + 1,
           "frac_bits": f + wq["frac_bits"]}
    inq = {"signed": bool(k), "int_bits": i, "frac_bits": f}
    relu = {"signed": False, "int_bits": acc["int_bits"], "frac_bits": acc["frac_bits"]}
    return inq, acc, relu


def _elem_quant_props(kif_arr, out_len: int) -> dict:
    """Op-IR Quantize props for a per-feature edge quant from an ``__iqkif``
    array (2-D per-feature or 3-D per-particle-per-feature; particle-uniform, so
    the particle axis is collapsed to index 0). Reused wherever a real
    inter-layer edge quantiser must be reproduced faithfully — the same
    mechanism ``build_chain_kernel`` uses for its internal edges."""
    arr = np.asarray(kif_arr)
    sub = arr[:, 0, :] if arr.ndim == 3 else arr
    k, ii, ff = (sub[m].reshape(-1) for m in range(3))
    return {"_type": "Quantize", "shape": [out_len],
            "qint": {"signed": bool(k.max()), "int_bits": int(ii.max()),
                     "frac_bits": int(ff.max())},
            "elem_kif": [[int(a), int(b_), int(c)] for a, b_, c in zip(k, ii, ff)]}


def build_lane_kernel(spec: dict, kernels: dict, layer: str, *, out_quant_kif=None,
                      in_quant_kif=None, in_wide_qint=None):
    """Single-lane Op-IR for `layer` (Input -> MatMul -> +bias -> ReLU -> Output).

    Returns (g_op, info) where info carries W, B, in/out feature counts and the
    input qint (for packing lane inputs).

    `out_quant_kif` (optional): a consumer's ``__iqkif`` array. When given, a
    per-feature Quantize to that edge grid is appended before Output, so the
    kernel emits the value ALREADY quantised to the downstream edge — the
    faithful realisation of the edge quantiser that the folded glue would
    otherwise (lossily) approximate with a uniform grid.

    `in_quant_kif` (optional): this layer's OWN ``__iqkif`` (the edge quantiser
    on its input). When given, the input Const uses the wide `in_wide_qint`
    (non-rounding, holds the exact incoming value the glue delivers) and a
    per-feature Quantize to `in_quant_kif` is inserted before the MatMul — so
    the input rounding is done by the real ALIR Quantize, not the glue.
    """
    nd = next(n for n in spec["nodes"] if n["name"] == layer)
    if nd["op"] not in ("embedding", "dense"):
        raise ValueError(f"{layer}: not a dense/embedding layer ({nd['op']})")
    W = np.asarray(kernels[layer])
    B = np.asarray(kernels[layer + "__bias"])
    inq, acc, relu = learned_acc_qint(nd, W)
    IN, OUT = W.shape
    has_relu = bool(nd.get("relu"))

    g = HGraph()

    def add(props):
        """Add an Op-IR vertex with `props` (default qint = the accumulator); return its id."""
        v = g.add_vx(); g.pmap[v] = {**props, "qint": props.get("qint", acc)}; return v

    if in_quant_kif is not None:
        x = add({"_type": "Const", "shape": [IN], "role": "input", "qint": in_wide_qint})
        xq = add(_elem_quant_props(in_quant_kif, IN))
        g.add_edge(x, xq); x = xq
    else:
        x = add({"_type": "Const", "shape": [IN], "role": "input", "qint": inq})
    w = add({"_type": "Const", "shape": [IN, OUT], "role": "weight",
             "values": [float(c) for c in W.reshape(-1)], "qint": weight_qint(W)})
    mm = add({"_type": "MatMul", "shape": [OUT], "qint": acc})
    g.add_edge(x, mm); g.add_edge(w, mm)
    b = add({"_type": "Const", "shape": [OUT], "role": "bias",
             "values": [float(c) for c in B], "qint": weight_qint(W)})
    ad = add({"_type": "Add", "shape": [OUT], "qint": acc})
    g.add_edge(mm, ad); g.add_edge(b, ad)
    ex, exq = ad, acc
    if has_relu:
        r = add({"_type": "ReLU", "shape": [OUT], "qint": relu})
        g.add_edge(ad, r); ex, exq = r, relu
    if out_quant_kif is not None:
        q = add(_elem_quant_props(out_quant_kif, OUT))
        g.add_edge(ex, q); ex, exq = q, g.pmap[q]["qint"]
    o = add({"_type": "Output", "shape": [OUT], "qint": exq})
    g.add_edge(ex, o)
    stamp(g, OP_IR)
    rep = OP_IR.validate(g)
    if not rep.ok:
        raise RuntimeError(f"lane kernel for {layer} invalid:\n{rep}")
    return g, {"W": W, "B": B, "in_features": IN, "out_features": OUT,
               "input_qint": inq, "acc_qint": acc, "has_relu": has_relu}


def parse_model_ports(kernel_v_text: str) -> tuple[int, int]:
    """(model_inp bits, model_out bits) from an emitted Alkaid kernel."""
    ib = int(re.search(r"input\s*\[(\d+):0\]\s*model_inp", kernel_v_text).group(1)) + 1
    ob = int(re.search(r"output\s*\[(\d+):0\]\s*model_out", kernel_v_text).group(1)) + 1
    return ib, ob


def model_out_slices(kernel_v_text: str) -> list[tuple[int, int]]:
    """(offset, width) of each emitted model_out field, in ascending bit order.

    One entry per NON-CONSTANT output feature — Alkaid drops input-constant
    features from the port, so len(...) <= out_features.
    """
    sl = sorted(((int(a), int(b)) for a, b in
                 re.findall(r"model_out\[(\d+):(\d+)\]\s*=", kernel_v_text)),
                key=lambda s: s[1])
    return [(lo, hi - lo + 1) for hi, lo in sl]


def io_slices(kernel_v_text: str, port: str) -> list[tuple[int, int]]:
    """(offset, width) per feature slice of model_inp or model_out, ascending.

    With optimize=False the kernel keeps ALL features (no pruning), uniform per
    feature and in feature order — so slice `f` is feature `f`, which is what the
    interaction wiring (K2 out feature f -> K3 in feature f) relies on.
    """
    if port == "model_out":
        sl = [(int(a), int(b)) for a, b in
              re.findall(r"model_out\[(\d+):(\d+)\]\s*=", kernel_v_text)]
    else:
        sl = [(int(a), int(b)) for a, b in
              re.findall(r"=\s*model_inp\[(\d+):(\d+)\]", kernel_v_text)]
    sl.sort(key=lambda s: s[1])
    return [(lo, hi - lo + 1) for hi, lo in sl]


def build_chain_kernel(spec: dict, kernels: dict, layers: list[str],
                       edge_consumers: list[str], *, out_quant_kif=None,
                       in_quant_kif=None, in_wide_qint=None):
    """Single-lane Op-IR chaining several per-particle layers into ONE kernel.

    layers = [L0, L1, ...] applied in sequence; between L_i and L_{i+1} a
    per-feature edge Quantize is inserted from edge_consumers[i]'s __iqkif0
    (which must be particle-UNIFORM — checked — so one kernel is valid for every
    particle). This fuses e.g. emb0->emb1 into a single-input Alkaid kernel,
    keeping the folded lane single-input (no multi-input flattening).

    `out_quant_kif` (optional): like build_lane_kernel's — append a per-feature
    Quantize to that downstream edge grid before Output.
    """
    import numpy as np
    from ir.op import QuantizeProps  # noqa: F401  (schema presence)
    g = HGraph()

    def add(props):
        """Add an Op-IR vertex with `props` to the chain graph; return its id."""
        v = g.add_vx(); g.pmap[v] = {**props}; return v

    nd0 = next(n for n in spec["nodes"] if n["name"] == layers[0])
    inq0, _, _ = learned_acc_qint(nd0, np.asarray(kernels[layers[0]]))
    IN0 = np.asarray(kernels[layers[0]]).shape[0]
    if in_quant_kif is not None:
        cur = add({"_type": "Const", "shape": [IN0], "role": "input", "qint": in_wide_qint})
        xq = add(_elem_quant_props(in_quant_kif, IN0)); g.add_edge(cur, xq); cur = xq
    else:
        cur = add({"_type": "Const", "shape": [IN0], "role": "input", "qint": inq0})
    cur_shape = IN0

    for i, layer in enumerate(layers):
        W = np.asarray(kernels[layer]); B = np.asarray(kernels[layer + "__bias"])
        nd = next(n for n in spec["nodes"] if n["name"] == layer)
        _, acc, relu = learned_acc_qint(nd, W)
        IN, OUT = W.shape
        assert IN == cur_shape, f"{layer}: expects {IN}, got {cur_shape}"
        w = add({"_type": "Const", "shape": [IN, OUT], "role": "weight",
                 "values": [float(c) for c in W.reshape(-1)], "qint": weight_qint(W)})
        mm = add({"_type": "MatMul", "shape": [OUT], "qint": acc})
        g.add_edge(cur, mm); g.add_edge(w, mm)
        b = add({"_type": "Const", "shape": [OUT], "role": "bias",
                 "values": [float(c) for c in B], "qint": weight_qint(W)})
        ad = add({"_type": "Add", "shape": [OUT], "qint": acc})
        g.add_edge(mm, ad); g.add_edge(b, ad)
        ex = ad
        if nd.get("relu"):
            r = add({"_type": "ReLU", "shape": [OUT], "qint": relu})
            g.add_edge(ad, r); ex = r
        cur_shape = OUT
        # insert the edge quant to the NEXT layer (uniform per-feature)
        if i < len(layers) - 1:
            arr = np.asarray(kernels[edge_consumers[i] + "__iqkif0"])
            sub = arr[:, 0, :] if arr.ndim == 3 else arr   # particle-uniform
            k, ii, ff = (sub[m].reshape(-1) for m in range(3))
            q = add({"_type": "Quantize", "shape": [OUT],
                     "qint": {"signed": bool(k.max()), "int_bits": int(ii.max()),
                              "frac_bits": int(ff.max())},
                     "elem_kif": [[int(a), int(b_), int(c)] for a, b_, c in zip(k, ii, ff)]})
            g.add_edge(ex, q); ex = q
        cur = ex

    if out_quant_kif is not None:
        q = add(_elem_quant_props(out_quant_kif, cur_shape))
        g.add_edge(cur, q); cur = q
    outq = g.pmap[cur]["qint"]
    o = add({"_type": "Output", "shape": [cur_shape], "qint": outq})
    g.add_edge(cur, o)
    stamp(g, OP_IR)
    rep = OP_IR.validate(g)
    if not rep.ok:
        raise RuntimeError(f"chain kernel {layers} invalid:\n{rep}")
    return g, {"in_features": IN0, "out_features": cur_shape, "input_qint": inq0}
