"""
Import a real JEDI-linear model into NN-IR from an extracted functional graph.

The trained HGQ `.keras` loads only in the alkaid venv, so
`bench/jedi_linear_official/extract_graph.py` dumps the graph topology + the
HGQ-quantised weights (graph.json + kernels.npz); this module rebuilds the NN-IR
**1:1** from them in the heterograph env — the branching interaction block and
all. This is Graphite's real-model frontend: a faithful import of the actual
model, as opposed to a hand-built synthetic stand-in.

Mapping (JEDI-linear): input→Input; per-particle QEinsumDense→Embedding; flat
QEinsumDense→Dense; QSum→SumPool; QAdd→Add. Weight/activation precisions are
fixed proxies except the per-layer weight qint, derived from the quantised
kernel so the cost oracle's re-grid is idempotent.

CNN extension (bench/cnn_digits): QConv2D→Conv2D (kernel pre-flattened to
(kh*kw*C_in, C_out) by the extractor, so the dense wide-accumulator qint
derivation applies verbatim — nd["in"] is the window volume); QMaxPool2D→
MaxPool2D (max preserves its input format: qint = the layer's own iq, no
growth); plain keras Flatten→Flatten (quantizer-transparent: it has no iq
of its own, so no edge Quantize lands on its in-edge and its qint is the
producer's).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from heterograph import HGraph

from ir.nn import NN_IR
from ir.framework import stamp

INPUT_QINT = {"signed": True, "int_bits": 4, "frac_bits": 4}
RELU_QINT = {"signed": False, "int_bits": 0, "frac_bits": 7}
POOL_QINT = {"signed": True, "int_bits": 8, "frac_bits": 6}
ADD_QINT = {"signed": True, "int_bits": 6, "frac_bits": 6}

# Qint profiles for the import. "proxy": the original narrow per-tensor
# stand-ins (kept as the default so cost-comparison results stay stable).
# "growth_safe": integer bits wide enough that nothing WRAPS, fractional
# bits at f16 so per-op rounding is bounded by 2^-17 (weights exact on
# their f12 grid, inputs exact on f4). True fixed-point exactness through
# 6 unrequantised layers is impossible (frac would grow past 64 bits) —
# the HGQ model's learned PER-ELEMENT requantisation between layers is
# part of the trained function, and representing it needs per-scalar
# qints at the Arch-IR layer (the identified next step for bit-exactness).
QINT_PROFILES = {
    "proxy": {
        "relu": RELU_QINT,
        "pool": POOL_QINT,
        "add": ADD_QINT,
        "dense_frac": 12, "dense_int_extra": 0,
    },
    "growth_safe": {
        "relu": {"signed": False, "int_bits": 12, "frac_bits": 16},
        "pool": {"signed": True, "int_bits": 16, "frac_bits": 16},
        "add": {"signed": True, "int_bits": 14, "frac_bits": 16},
        "dense_frac": 16, "dense_int_extra": 10,   # covers acc growth (K<=64)
    },
}


def load_graph(graph_dir: str | Path):
    """Load (spec, kernels) written by extract_graph.py."""
    d = Path(graph_dir)
    spec = json.loads((d / "graph.json").read_text())
    npz = np.load(d / "kernels.npz")
    return spec, {k: npz[k] for k in npz.files}


def weight_qint(kernel: np.ndarray) -> dict:
    """A fixed-point qint wide enough that gridding the (already HGQ-quantised)
    kernel to it is idempotent."""
    maxabs = float(np.abs(kernel).max())
    return {"signed": True, "int_bits": max(1, int(math.ceil(math.log2(maxabs + 1e-9))) + 1),
            "frac_bits": 12}


def build_nn_ir_from_graph(spec: dict, kernels: dict,
                           qint_profile: str = "proxy"):
    """Rebuild NN-IR 1:1 from an extracted functional graph.

    Returns (graph, {nn_vertex: layer_name}) — the name map lets a caller
    associate each weighted layer with its trained kernel.

    qint_profile:
      "proxy"       narrow stand-ins (default; keeps cost-comparison results
                    stable).
      "growth_safe" blanket-wide widths (historical; overflows the 64-bit
                    ALIR interpreter on deep models — kept for reference).
      "learned"     the faithful one, used with ``insert_edge_quantizers``:
                    all compute vertices carry WIDE, non-rounding qints
                    (derived from each layer's own iq maxima + fan-in
                    growth, so widths stay bounded and under the 64-bit
                    interpreter limit), and ALL rounding happens at the
                    per-element edge Quantize ops inserted afterwards —
                    exactly where and how the trained HGQ model rounds.
                    Requires an extraction with iq_kif present.
    """
    g = HGraph()
    name_of: dict[int, str] = {}
    exit_v: dict[str, int] = {}

    def add(props):
        """Add a vertex carrying NN-IR `props`; return its id."""
        v = g.add_vx(); g.pmap[v] = props; return v

    learned = qint_profile == "learned"
    prof = QINT_PROFILES.get(qint_profile, QINT_PROFILES["proxy"]) \
        if not learned else None

    if learned:
        if not any(nd.get("iq_kif") for nd in spec["nodes"]):
            raise ValueError("qint_profile='learned' needs iq_kif in "
                             "graph.json — re-run extract_graph.py")

    def own_iq(nd) -> tuple[int, int, int]:
        """The node's own input-quantiser (k, i, f), defaulting to (1, 8, 8)."""
        k, i, f = (int(x) for x in nd.get("iq_kif", [1, 8, 8]))
        return k, i, f

    def dense_qint(nd, nm) -> tuple[dict, dict | None]:
        """(vertex qint, relu qint or None) for a dense/embedding node."""
        if not learned:
            q = weight_qint(kernels[nm])
            q = {"signed": True,
                 "int_bits": q["int_bits"] + prof["dense_int_extra"],
                 "frac_bits": prof["dense_frac"]}
            return q, (prof["relu"] if nd.get("relu") else None)
        # Wide non-rounding accumulator from the layer's OWN iq (its input
        # arrives edge-quantised to exactly that) + weight precision +
        # fan-in growth. Rounding is the downstream edge Quantize's job.
        _k, i, f = own_iq(nd)
        wq = weight_qint(kernels[nm])
        acc = {"signed": True,
               "int_bits": i + wq["int_bits"]
               + max(1, math.ceil(math.log2(max(nd["in"], 2)))) + 1,
               "frac_bits": f + wq["frac_bits"]}
        return acc, (acc if nd.get("relu") else None)   # relu passes through wide

    for nd in spec["nodes"]:
        op, nm = nd["op"], nd["name"]
        if op == "input":
            q = {"signed": True, "int_bits": 8, "frac_bits": 8} if learned \
                else INPUT_QINT
            exit_v[nm] = add({"_type": "Input", "shape": nd["out_shape"], "qint": q})
        elif op in ("embedding", "dense"):
            vq, rq = dense_qint(nd, nm)
            v = add({"_type": "Embedding" if op == "embedding" else "Dense",
                     "in_features": nd["in"], "out_features": nd["out"],
                     "has_bias": True, "qint": vq})
            name_of[v] = nm
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            ex = v
            if nd.get("relu"):
                r = add({"_type": "ReLU", "qint": rq}); g.add_edge(v, r); ex = r
            exit_v[nm] = ex
        elif op == "sumpool":
            scale = nd.get("scale", 1.0)
            s_pow2 = int(round(math.log2(scale))) if scale > 0 else 0
            if 2.0 ** s_pow2 != scale:
                raise ValueError(f"{nm}: QSum scale {scale} is not a power of two")
            if learned:
                # exact post-scale grid: scaling by 2^s shifts the exact
                # fractional width by -s (s < 0 adds frac bits); the edge
                # quantizer downstream does the actual rounding.
                _k, i, f = own_iq(nd)
                q = {"signed": bool(_k), "int_bits": i + 5,
                     "frac_bits": f - s_pow2}
            else:
                q = prof["pool"]
            v = add({"_type": "SumPool", "axis": 0, "scale_pow2": s_pow2,
                     "qint": q})
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        elif op == "add":
            if learned:
                _k, i, f = own_iq(nd)
                q = {"signed": bool(_k), "int_bits": i + 1, "frac_bits": f}
            else:
                q = prof["add"]
            v = add({"_type": "Add", "qint": q})
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        elif op == "conv":
            # The extractor pre-flattens the kernel to (kh*kw*C_in, C_out)
            # and sets nd["in"] to the window volume, so dense_qint's
            # wide-accumulator derivation applies verbatim.
            vq, rq = dense_qint(nd, nm)
            v = add({"_type": "Conv2D",
                     "in_channels": int(nd["in_spatial"][2]),
                     "out_channels": nd["out"],
                     "kernel_size": list(nd["kernel_size"]),
                     "strides": list(nd.get("strides", [1, 1])),
                     "padding": nd.get("padding", "valid"),
                     "has_bias": True, "qint": vq})
            name_of[v] = nm
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            ex = v
            if nd.get("relu"):
                r = add({"_type": "ReLU", "qint": rq}); g.add_edge(v, r); ex = r
            exit_v[nm] = ex
        elif op == "leakyrelu":
            # y = alpha*x + (1-alpha)*ReLU(x). |y| <= |x|, so int_bits never
            # grow, but the slope multiply COSTS FRACTIONAL BITS: alpha*x lands
            # on a 2^-(f_x + f_alpha) grid. A plain-Keras LeakyReLU carries no
            # quantizer of its own (HGQ2 has no Q-LeakyReLU), so `own_iq`'s
            # (1,8,8) fallback would narrow a wide accumulator (e.g. f17 -> f8)
            # AND drop the slope's own bits — silently inexact. Inherit the
            # producer's format and widen frac by the slope's width instead.
            pin = nd["inbound"][0]
            alpha = float(nd.get("alpha", 0.01))
            f_alpha = 0
            if alpha not in (0.0, 1.0):
                while f_alpha <= 32 and abs(alpha * 2 ** f_alpha
                                            - round(alpha * 2 ** f_alpha)) > 1e-12:
                    f_alpha += 1
                if f_alpha > 32:
                    raise ValueError(
                        f"{nm}: LeakyReLU slope {alpha} needs more than 32 "
                        f"fractional bits to represent exactly")
            if nd.get("iq_kif"):
                _k, i, f = own_iq(nd)
                q = {"signed": bool(_k), "int_bits": i, "frac_bits": f + f_alpha}
            else:
                pq = g.pmap[exit_v[pin]]["qint"]
                q = {"signed": True, "int_bits": pq["int_bits"],
                     "frac_bits": pq["frac_bits"] + f_alpha}
            per_ch = bool(nd.get("per_channel"))
            v = add({"_type": "LeakyReLU", "alpha": float(nd.get("alpha", 0.01)),
                     "per_channel": per_ch,
                     "channels": (int(nd["channels"]) if per_ch else None),
                     "alpha_values": ([float(x) for x in
                                       np.asarray(kernels[nm]).reshape(-1)]
                                      if per_ch else None),
                     "qint": q})
            g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        elif op == "avgpool":
            if learned:
                # sum of `count` taps scaled by 1/count: the mean of values on
                # a 2^-f grid lands on a 2^-(f+log2 count) grid, and its
                # magnitude cannot exceed the inputs' — so widen frac only.
                _k, i, f = own_iq(nd)
                cnt = int(nd.get("count", nd["pool_size"][0] * nd["pool_size"][1]))
                q = {"signed": bool(_k), "int_bits": i,
                     "frac_bits": f + int(round(math.log2(cnt)))}
            else:
                q = prof["pool"]
            v = add({"_type": "AvgPool2D", "pool_size": list(nd["pool_size"]),
                     "strides": list(nd["strides"]),
                     "padding": nd.get("padding", "valid"), "qint": q})
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        elif op == "maxpool":
            if learned:
                # max never leaves its operands' grid: the pool's own iq IS
                # its exact output format (inputs arrive edge-quantised to it)
                _k, i, f = own_iq(nd)
                q = {"signed": bool(_k), "int_bits": i, "frac_bits": f}
            else:
                q = prof["pool"]
            v = add({"_type": "MaxPool2D", "pool_size": list(nd["pool_size"]),
                     "strides": list(nd["strides"]),
                     "padding": nd.get("padding", "valid"), "qint": q})
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        elif op == "flatten":
            pin = nd["inbound"][0]
            q = dict(g.pmap[exit_v[pin]]["qint"])
            v = add({"_type": "Flatten", "qint": q})
            g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        elif op == "lut":
            # QUnaryFunctionLUT: the layer's iq is the standard consumer-edge
            # quantizer (RND/WRAP — the only datalane semantics the edge
            # Quantize lowering reproduces; anything else must fail loudly,
            # not approximate); the table oq's kif + modes ride on the op.
            if nd.get("fn") not in ("sigmoid", "tanh"):
                raise ValueError(f"{nm}: LUT activation {nd.get('fn')!r} not "
                                 f"supported (v1: sigmoid, tanh)")
            if learned and (nd.get("iq_round", "RND") != "RND"
                            or nd.get("iq_overflow", "WRAP") != "WRAP"):
                raise ValueError(
                    f"{nm}: LUT iq modes {nd.get('iq_round')}/"
                    f"{nd.get('iq_overflow')} — the edge Quantize implements "
                    f"RND/WRAP only")
            kq = [int(x) for x in nd["oq_kif"]]
            v = add({"_type": "ActLUT", "fn": nd["fn"], "oq_kif": kq,
                     "oq_round": nd.get("oq_round", "RND"),
                     "oq_overflow": nd.get("oq_overflow", "SAT_SYM"),
                     "qint": {"signed": bool(kq[0]), "int_bits": kq[1],
                              "frac_bits": kq[2]}})
            name_of[v] = nm
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        elif op == "softmax":
            # QSoftmax (stable, last axis). No iq of its own (enable_iq is
            # False) — no edge Quantize lands on the in-edge; the first
            # rounding point is the Sub's exp_iq narrow. `axes` in the dump
            # is batch-INCLUSIVE (build() normalises it); the last batch-free
            # axis of a rank-r layer output is index r in the dump.
            if not nd.get("stable", True):
                raise ValueError(f"{nm}: QSoftmax stable=False is not "
                                 f"supported (unbounded exp table)")
            axes = [int(a) for a in nd.get("axes", [])]
            rank = len(nd["out_shape"])
            if axes != [rank]:
                raise ValueError(
                    f"{nm}: softmax over axes {axes} — v1 supports the last "
                    f"axis only (batch-inclusive index {rank})")
            for pref in ("exp", "inv"):
                if (nd.get(f"{pref}_iq_round", "RND") != "RND"
                        or nd.get(f"{pref}_iq_overflow", "WRAP") != "WRAP"):
                    raise ValueError(f"{nm}: {pref}_iq modes unsupported — "
                                     f"RND/WRAP only")
            eo = [int(x) for x in nd["exp_oq_kif"]]
            io = [int(x) for x in nd["inv_oq_kif"]]
            v = add({"_type": "Softmax", "stable": True,
                     "input_scaler": float(nd.get("input_scaler", 1.0)),
                     "epsilon": float(nd.get("epsilon", 1e-7)),
                     "exp_iq_kif": [int(x) for x in nd["exp_iq_kif"]],
                     "exp_oq_kif": eo,
                     "exp_oq_round": nd.get("exp_oq_round", "RND_CONV"),
                     "exp_oq_overflow": nd.get("exp_oq_overflow", "SAT"),
                     "inv_iq_kif": [int(x) for x in nd["inv_iq_kif"]],
                     "inv_oq_kif": io,
                     "inv_oq_round": nd.get("inv_oq_round", "RND_CONV"),
                     "inv_oq_overflow": nd.get("inv_oq_overflow", "SAT"),
                     # the un-quantized product's exact envelope (HGQ leaves
                     # exp*inv float; Output inherits this)
                     "qint": {"signed": bool(eo[0]) or bool(io[0]),
                              "int_bits": eo[1] + io[1] + 1,
                              "frac_bits": eo[2] + io[2]}})
            for pin in nd["inbound"]:
                g.add_edge(exit_v[pin], v)
            exit_v[nm] = v
        else:
            raise ValueError(f"unsupported op {op!r} for layer {nm}")
        # Every layer's EXIT vertex maps to its name (dense and relu/pool/
        # add/input alike) so edge-level passes can identify inter-layer Op
        # edges via provenance. Kernel lookups guard with `name in kernels`,
        # so the extra entries are harmless there.
        name_of[exit_v[nm]] = nm

    last = spec["nodes"][-1]["name"]
    # Output inherits its producer's qint — the Op->Arch preservation gate
    # checks output qints end-to-end (a fixed POOL_QINT here trips it).
    last_q = g.pmap[exit_v[last]]["qint"]
    o = add({"_type": "Output", "qint": last_q})
    g.add_edge(exit_v[last], o)
    return stamp(g, NN_IR), name_of


def weights_by_fold_vertex(g_op: HGraph, g_fold: HGraph | None, name_of: dict,
                           kernels: dict) -> dict:
    """Map each CMVM (MatMul) Op-IR vertex -> its trained kernel, via provenance
    (op vertex -> nn layer vertex -> layer name).

    Folding is an annotation on the Op-IR graph itself (not a separate IR), so
    the fold "vertex" IS the op vertex — one provenance hop, not two. `g_fold`
    is accepted for backward compatibility and ignored.
    """
    wbn = {}
    for v in g_op.vertices:
        ps = g_op.pmap[v]
        if ps.get("_type") != "MatMul":
            continue
        name = name_of.get(ps.get("provenance"))
        if name in kernels:
            wbn[v] = kernels[name]
    return wbn


def fold_pool_scales(spec: dict, kernels: dict) -> tuple[dict, dict]:
    """Fold each QSum's power-of-two post-sum scale into downstream algebra,
    so NO scale op is ever materialised (the zero+shift-add realisation is
    mis-generated by Alkaid's Verilog codegen — and Alkaid's own tracer
    folds scales exactly this way):

        round_(k,i,f)(v * 2^s) == 2^s * round_(k, i-s, f+s)(v)

    i.e. the pool's consumer edge-quantizer grid shifts by s, and the
    consumer's kernel is scaled by 2^s (exactly representable). Returns
    adjusted (spec, kernels) copies; pool nodes end with scale 1.0.
    """
    import copy
    spec = copy.deepcopy(spec)
    kernels = dict(kernels)
    by_name = {nd["name"]: nd for nd in spec["nodes"]}
    for nd in spec["nodes"]:
        if nd.get("op") != "sumpool":
            continue
        scale = nd.get("scale", 1.0)
        if scale == 1.0:
            continue
        s = int(round(math.log2(scale)))
        if 2.0 ** s != scale:
            raise ValueError(f"{nd['name']}: non-power-of-two QSum scale {scale}")
        for c in spec["nodes"]:
            for j, pin in enumerate(c.get("inbound", [])):
                if pin != nd["name"]:
                    continue
                if c["op"] not in ("dense", "embedding"):
                    raise ValueError(
                        f"cannot fold pool scale into consumer op {c['op']}")
                key = f"{c['name']}__iqkif{j}"
                if key in kernels:
                    arr = kernels[key].copy()
                    arr[1] -= s   # int bits of the pre-scale value grid
                    arr[2] += s   # frac bits likewise
                    kernels[key] = arr
                if c.get("iq_kif"):
                    k_, i_, f_ = c["iq_kif"]
                    c["iq_kif"] = [k_, i_ - s, f_ + s]
                kernels[c["name"]] = kernels[c["name"]] * (2.0 ** s)
        nd["scale"] = 1.0
    return spec, kernels


def insert_edge_quantizers(g_op: HGraph, name_of: dict, spec: dict,
                           kernels: dict) -> int:
    """Insert explicit per-element Quantize ops on inter-layer Op-IR edges.

    This is the faithful realisation of HGQ semantics: quantizers live on
    CONSUMER inputs (each consumer of a branch rounds its own copy) and are
    heterogeneous per element (some elements learn zero width = pruned).
    Reads the ``<layer>__iqkif<j>`` arrays dumped by extract_graph.py.
    Compute vertices between quantizers should carry wide, non-rounding
    qints — the Quantize ops become the only rounding points, exactly
    matching the trained function. Returns the number of ops inserted.
    """
    edge_kif: dict[tuple[str, str], np.ndarray] = {}
    for nd in spec["nodes"]:
        for j, pin in enumerate(nd.get("inbound", [])):
            key = f"{nd['name']}__iqkif{j}"
            if key in kernels:
                edge_kif[(pin, nd["name"])] = kernels[key]

    inserted = 0
    for (s, t) in list(g_op.edges):
        ps = g_op.pmap[s].get("provenance")
        pt = g_op.pmap[t].get("provenance")
        if ps is None or pt is None or ps == pt:
            continue   # intra-layer edge (Const->MatMul, MatMul->Add, ...)
        arrs = edge_kif.get((name_of.get(ps), name_of.get(pt)))
        if arrs is None:
            continue
        k, i, f = (np.asarray(a).reshape(-1) for a in arrs)
        shape = g_op.pmap[s]["shape"]
        n = int(np.prod(shape))
        if len(k) != n:
            raise RuntimeError(
                f"edge {name_of.get(ps)}->{name_of.get(pt)}: kif has "
                f"{len(k)} elements, producer shape {shape} has {n}")
        q = g_op.add_vx()
        g_op.pmap[q] = {
            "_type": "Quantize", "shape": list(shape),
            "qint": {"signed": bool(k.max()), "int_bits": int(i.max()),
                     "frac_bits": int(f.max())},
            "elem_kif": [[int(a), int(b), int(c)] for a, b, c in zip(k, i, f)],
            "provenance": pt,
        }
        g_op.rm_edge((s, t))
        g_op.add_edge(s, q)
        g_op.add_edge(q, t)
        inserted += 1
    refresh_gather_qints(g_op)
    return inserted


def refresh_gather_qints(g_op: HGraph) -> int:
    """Re-point every Gather's declared qint at its ACTUAL producer.

    A Gather is a pure view, so its declared format must equal its producer's
    — but the NN->Op lowering stamps it from the producer at LOWERING time,
    and ``insert_edge_quantizers`` then splices a per-element Quantize in
    front of it, narrowing the real edge (e.g. an i8 image envelope down to
    the learned i1 activation grid). Leaving the stale, far wider qint makes
    the consumer kernel declare a 128x-too-large input interval, so Alkaid
    sizes an accumulator that overflows the layer's declared output and WRAPS
    — a silently wrong kernel. Returns the number of Gathers updated.
    """
    n = 0
    order = []
    seen = set()

    def visit(v):
        """Post-order walk so gather chains refresh producer-first."""
        seen.add(v)
        for u in g_op.in_vx(v):
            if u not in seen:
                visit(u)
        order.append(v)

    for v in list(g_op.vertices):
        if v not in seen:
            visit(v)
    for v in order:
        p = g_op.pmap[v]
        if p.get("_type") != "Gather":
            continue
        ins = list(g_op.in_vx(v))
        if not ins:
            continue
        src_q = g_op.pmap[ins[0]].get("qint")
        if src_q is not None and dict(src_q) != dict(p.get("qint") or {}):
            p["qint"] = dict(src_q)
            n += 1
    return n


def stamp_values_on_op_consts(g_op: HGraph, name_of: dict, kernels: dict) -> int:
    """Attach real trained values to Op-IR Const vertices for the emit bridge.

    Weights: ``kernels[name]`` flattened row-major ([K, N] matches the
    Op->Arch lowering's ``w_flat = k * N + n`` indexing). Biases:
    ``kernels[name + "__bias"]`` (dumped by extract_graph.py from the layer's
    quantised, batchnorm-fused qbias). Returns the number of Consts stamped.
    """
    n = 0
    for v in g_op.vertices:
        p = g_op.pmap[v]
        if p.get("_type") != "Const":
            continue
        if p.get("values") is not None:
            continue        # already carries its own values (e.g. LeakyReLU
                            # slopes, where two same-named weight Consts hold
                            # alpha and 1-alpha and must not be conflated)
        name = name_of.get(p.get("provenance"))
        if name is None:
            continue
        key = name if p.get("role") == "weight" else name + "__bias"
        if key in kernels:
            vals = np.asarray(kernels[key])
            p["values"] = [float(x) for x in vals.flatten()]
            # Data-driven Const qint: the layer vertex qint (stamped on the
            # Const by the NN->Op lowering) may be narrower than the trained
            # values' grid — which would silently round the weights. Derive
            # the qint from the values themselves (f12 = HGQ's kernel grid).
            maxabs = float(np.abs(vals).max()) or 1.0
            p["qint"] = {"signed": True,
                         "int_bits": max(1, int(math.ceil(math.log2(maxabs + 1e-12))) + 1),
                         "frac_bits": 12}
            n += 1
    return n
