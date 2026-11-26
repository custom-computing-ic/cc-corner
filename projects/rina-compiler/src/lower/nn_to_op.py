"""
Lowering: NN-IR -> Op-IR.

Layer-by-layer expansion. Every emitted Op-IR vertex is annotated with its
output `shape` and `qint` so the next lowering (Op->Arch scalar expansion)
has everything it needs.

  Input(shape, qint)             -> Const(role=input, shape, qint)
  Embedding(in, out, bias)       -> Const(W) + MatMul + (Const(b) + Add)
                                    [W shape: (in, out); operates per-particle]
  Dense(in, out, bias)           -> Const(W) + MatMul + (Const(b) + Add)
  Conv2D(cin, cout, k, s)        -> Gather(im2col) + Const(W) + MatMul
                                    + (Const(b) + Add)
  MaxPool2D(pool, s)             -> Gather(windows) + MaxReduce(axis=1)
  AvgPool2D(pool, s)             -> Gather(windows) + SumReduce(axis=1,
                                    scale_pow2=-log2(ph*pw))
  LeakyReLU(alpha)               -> Quantize(id) + Mul(a) + ReLU + Mul(1-a)
                                    + Add     [exact: a*x + (1-a)*ReLU(x)]
  Flatten                        -> Gather(identity)
  SumPool(axis)                  -> SumReduce(axis)
  ReLU                           -> ReLU
  BatchNorm                      -> rejected (must be folded first)
  Output                         -> Output

Shapes live on two levels. NN-IR keeps spatial GEOMETRY ([H, W, C]) — the
window index maps are computed from it. Op-IR carries conv/pool outputs as
FLATTENED-POSITION lanes ([H*W, C]): the fold planner groups on one leading
lane axis and the carve drops exactly one axis, so a rank-3 feature map
would fold over rows instead of positions. Row-major order makes the two
views element-identical, so downstream index math never notices.
"""
import math

from heterograph import HGraph
from ir.framework import Lowering
from ir.nn import NN_IR, broadcast_shapes, conv2d_out_hw
from ir.op import OP_IR
from lower.windows import im2col_index_map, pool_index_map, flatten_index_map


def _set(h: HGraph, v: int, src: int, **fields):
    """Emit Op-IR pmap slice with provenance pointer to the source NN vertex."""
    fields["_type"] = fields.pop("op_type")
    h.pmap[v] = {**fields, "provenance": src}


def _shape_in(g: HGraph, v: int, default=None) -> list[int]:
    """Look up the output shape of v's first upstream vertex (already
    annotated by the time we reach it)."""
    ins = list(g.in_vx(v))
    if not ins:
        return list(default) if default else []
    up = g.pmap[ins[0]]
    return list(up.get("shape", default or []))


def _topo_order(g: HGraph) -> list[int]:
    """Topological vertex order (post-order DFS, reversed)."""
    visited = set()
    order: list[int] = []
    def dfs(v):
        """Post-order DFS; ``order`` ends up reverse-topological."""
        visited.add(v)
        for u in g.out_vx(v):
            if u not in visited:
                dfs(u)
        order.append(v)
    for v in g.vertices:
        if v not in visited:
            dfs(v)
    order.reverse()
    return order


def _propagate_shapes(g: HGraph) -> dict[int, list[int]]:
    """Walk topologically and compute each NN vertex's output shape."""
    shape: dict[int, list[int]] = {}
    for v in _topo_order(g):
        p = g.pmap[v]
        op = p["_type"]
        if op == "Input":
            shape[v] = list(p["shape"])
        elif op == "Embedding":
            ins = g.in_vx(v)
            in_shape = shape[ins[0]] if ins else []
            # per-particle: replace last dim with out_features
            shape[v] = in_shape[:-1] + [p["out_features"]]
        elif op == "Dense":
            ins = g.in_vx(v)
            in_shape = shape[ins[0]] if ins else []
            shape[v] = in_shape[:-1] + [p["out_features"]]
        elif op == "Add":
            ins = g.in_vx(v)
            shape[v] = broadcast_shapes([shape[u] for u in ins])
        elif op == "SumPool":
            ins = g.in_vx(v)
            in_shape = shape[ins[0]] if ins else []
            ax = p.get("axis", 0)
            shape[v] = [d for i, d in enumerate(in_shape) if i != ax]
        elif op == "Conv2D":
            ins = g.in_vx(v)
            in_shape = shape[ins[0]] if ins else []
            shape[v] = conv2d_out_hw(in_shape, p["kernel_size"],
                                     p.get("strides", [1, 1]),
                                     p.get("padding", "valid")) \
                + [p["out_channels"]]
        elif op in ("MaxPool2D", "AvgPool2D"):
            ins = g.in_vx(v)
            in_shape = shape[ins[0]] if ins else []
            shape[v] = conv2d_out_hw(in_shape, p["pool_size"], p["strides"]) \
                + [in_shape[2]]
        elif op == "Flatten":
            ins = g.in_vx(v)
            in_shape = shape[ins[0]] if ins else []
            n = 1
            for d in in_shape:
                n *= d
            shape[v] = [n]
        elif op in ("BatchNorm", "ReLU", "LeakyReLU", "ActLUT", "Softmax",
                    "Output"):
            ins = g.in_vx(v)
            shape[v] = shape[ins[0]] if ins else []
        else:
            raise RuntimeError(f"unknown NN op {op!r}")
    return shape


def _propagate_op_shapes(g: HGraph,
                         nn_shapes: dict[int, list[int]]) -> dict[int, list[int]]:
    """Per NN-vertex OP-level exit shape: identical to the NN geometry shape
    except that Conv2D/MaxPool2D outputs flatten their spatial axes into one
    leading lane axis ([H*W, C]) and everything elementwise downstream
    inherits the producer's op-level shape (so a ReLU after a conv is
    [H*W, C], not [H, W, C], and stays inside the conv's fold group)."""
    shape: dict[int, list[int]] = {}
    for v in _topo_order(g):
        p = g.pmap[v]
        op = p["_type"]
        ins = g.in_vx(v)
        in_shape = shape[ins[0]] if ins else []
        if op == "Input":
            shape[v] = list(p["shape"])
        elif op in ("Embedding", "Dense"):
            shape[v] = in_shape[:-1] + [p["out_features"]]
        elif op == "Conv2D":
            oh, ow = conv2d_out_hw(nn_shapes[ins[0]], p["kernel_size"],
                                   p.get("strides", [1, 1]),
                                   p.get("padding", "valid"))
            shape[v] = [oh * ow, p["out_channels"]]
        elif op in ("MaxPool2D", "AvgPool2D"):
            oh, ow = conv2d_out_hw(nn_shapes[ins[0]], p["pool_size"],
                                   p["strides"])
            shape[v] = [oh * ow, nn_shapes[ins[0]][2]]
        elif op == "Flatten":
            n = 1
            for d in in_shape:
                n *= d
            shape[v] = [n]
        elif op == "Add":
            shape[v] = broadcast_shapes([shape[u] for u in ins])
        elif op == "SumPool":
            ax = p.get("axis", 0)
            shape[v] = [d for i, d in enumerate(in_shape) if i != ax]
        else:   # BatchNorm, ReLU, LeakyReLU, ActLUT, Softmax, Output — elementwise
            shape[v] = in_shape
    return shape


def _lower(g: HGraph) -> HGraph:
    """Expand an NN-IR graph into Op-IR, layer by layer.

    Each NN layer becomes its Op-IR realisation (Dense/Embedding ->
    Const(W) + MatMul + optional Const(b) + Add, etc.), then the original
    inter-layer edges are re-attached through per-vertex entry/exit maps.

    Args:
        g: the NN-IR graph to lower.
    Returns:
        A fresh Op-IR HGraph with shape/qint-annotated vertices.
    """
    nn_shapes = _propagate_shapes(g)
    op_shapes = _propagate_op_shapes(g, nn_shapes)
    h = HGraph()
    entry: dict[int, int] = {}
    exit_:  dict[int, int] = {}
    # NN vertices whose expansion consumes the producer's value at MORE than
    # one place (LeakyReLU needs x for both the slope Mul and the ReLU;
    # Softmax needs it for both the MaxReduce and the Sub). The entry/exit
    # map carries one inbound vertex per layer, so the extra consumers are
    # wired from the same producer exit in the edge pass. An entry may be a
    # bare vertex or (vertex, port) when the consumer is a PORTED op (Sub).
    extra_in: dict[int, list] = {}

    def _dense_like(v: int, in_features: int, out_features: int,
                    has_bias: bool, qint: dict, batch_dims: list[int]):
        """Emit Const(W) + MatMul + optional (Const(b) + Add). All emitted
        vertices carry provenance = v (the NN source vertex).

        With a bias, the layer's single rounding point is the bias Add (as in
        HGQ: accumulate full precision, quantise once at the layer output) —
        so the MatMul itself carries a WIDE accumulator qint derived from its
        input precision, and only the Add gets the layer's declared qint.
        """
        out_shape = batch_dims + [out_features]
        w = h.add_vx()
        _set(h, w, v, op_type="Const", shape=[in_features, out_features],
             role="weight", qint=qint)
        if has_bias:
            # Wide accumulator derived from the layer's own qint (adding the
            # fan-in growth). Deriving from the predecessor's qint instead
            # would compound widths layer over layer once vertices carry
            # wide non-rounding qints (the learned-profile emit path).
            mm_q = {"signed": True,
                    "int_bits": (qint["int_bits"]
                                 + max(1, math.ceil(math.log2(max(in_features, 2)))) + 1),
                    "frac_bits": qint["frac_bits"]}
        else:
            mm_q = qint
        mm = h.add_vx()
        _set(h, mm, v, op_type="MatMul", shape=out_shape, qint=mm_q)
        h.add_edge(w, mm)
        if has_bias:
            b = h.add_vx()
            _set(h, b, v, op_type="Const", shape=[out_features], role="bias", qint=qint)
            ad = h.add_vx()
            _set(h, ad, v, op_type="Add", shape=out_shape, qint=qint)
            h.add_edge(mm, ad)
            h.add_edge(b, ad)
            entry[v] = mm
            exit_[v] = ad
        else:
            entry[v] = mm
            exit_[v] = mm

    for v in g.vertices:
        nn = g.pmap[v]
        op = nn["_type"]
        qint = nn["qint"]
        out_shape = op_shapes[v]

        if op == "Input":
            n = h.add_vx()
            _set(h, n, v, op_type="Const", shape=out_shape, role="input", qint=qint)
            entry[v] = exit_[v] = n

        elif op == "Embedding":
            in_shape = op_shapes[g.in_vx(v)[0]] if g.in_vx(v) else [nn["in_features"]]
            batch_dims = in_shape[:-1]
            _dense_like(v, nn["in_features"], nn["out_features"],
                        nn.get("has_bias", True), qint, batch_dims)

        elif op == "Dense":
            in_shape = op_shapes[g.in_vx(v)[0]] if g.in_vx(v) else [nn["in_features"]]
            batch_dims = in_shape[:-1]
            _dense_like(v, nn["in_features"], nn["out_features"],
                        nn.get("has_bias", True), qint, batch_dims)

        elif op == "Conv2D":
            # Gather (im2col windows) feeds a shared-weight MatMul whose lanes
            # are the flattened output positions — the Embedding pattern with
            # a window view in front. Window volume kh*kw*C_in is the fan-in,
            # so _dense_like's wide-accumulator sizing carries over.
            src = g.in_vx(v)[0]
            in_hw = nn_shapes[src][:2]
            in_q = g.pmap[src]["qint"]
            idx, gshape = im2col_index_map(in_hw, nn["in_channels"],
                                           nn["kernel_size"],
                                           nn.get("strides", [1, 1]),
                                           nn.get("padding", "valid"))
            gv = h.add_vx()
            _set(h, gv, v, op_type="Gather", shape=gshape, index_map=idx,
                 qint=in_q)
            kh, kw = nn["kernel_size"]
            _dense_like(v, kh * kw * nn["in_channels"], nn["out_channels"],
                        nn.get("has_bias", True), qint, [gshape[0]])
            h.add_edge(gv, entry[v])   # window tensor -> MatMul activation
            entry[v] = gv              # inter-layer edge lands on the Gather

        elif op == "MaxPool2D":
            # Per-window-lane max: the Gather makes each lane's window axis
            # explicit (axis 1), so MaxReduce is a member reduction inside
            # the pool's own fold group — never a fold-axis reduction (the
            # fold machinery only temporalises SumReduce boundaries).
            src = g.in_vx(v)[0]
            in_hw = nn_shapes[src][:2]
            channels = nn_shapes[src][2]
            in_q = g.pmap[src]["qint"]
            idx, gshape = pool_index_map(in_hw, channels, nn["pool_size"],
                                         nn["strides"])
            gv = h.add_vx()
            _set(h, gv, v, op_type="Gather", shape=gshape, index_map=idx,
                 qint=in_q)
            mr = h.add_vx()
            _set(h, mr, v, op_type="MaxReduce", axis=1, keepdims=False,
                 shape=out_shape, qint=qint)
            h.add_edge(gv, mr)
            entry[v] = gv
            exit_[v] = mr

        elif op == "AvgPool2D":
            # Same window Gather as MaxPool, but the reduce carries the
            # division as a power-of-two post-sum scale (HGQ's QSum idiom), so
            # the window count must be a power of two — Keras/Alkaid divide by
            # the EXACT count, and approximating it would be silently wrong.
            src = g.in_vx(v)[0]
            in_hw = nn_shapes[src][:2]
            channels = nn_shapes[src][2]
            in_q = g.pmap[src]["qint"]
            ph, pw = nn["pool_size"]
            count = ph * pw
            s_pow2 = -int(round(math.log2(count)))
            if 2 ** (-s_pow2) != count:
                raise RuntimeError(
                    f"AvgPool2D at vertex {v}: window {ph}x{pw} = {count} taps "
                    f"is not a power of two, so the exact 1/{count} divisor is "
                    f"not representable as a post-sum shift. Use a pow2 window "
                    f"(2x2, 4x4, ...) or add a reciprocal-multiply lowering.")
            idx, gshape = pool_index_map(in_hw, channels, nn["pool_size"],
                                         nn["strides"])
            gv = h.add_vx()
            _set(h, gv, v, op_type="Gather", shape=gshape, index_map=idx,
                 qint=in_q)
            sr = h.add_vx()
            _set(h, sr, v, op_type="SumReduce", axis=1, keepdims=False,
                 scale_pow2=s_pow2, shape=out_shape, qint=qint)
            h.add_edge(gv, sr)
            entry[v] = gv
            exit_[v] = sr

        elif op == "LeakyReLU":
            # EXACT, no LUT: y = alpha*x + (1 - alpha)*ReLU(x).
            #   x > 0  -> alpha*x + (1-alpha)*x = x
            #   x <= 0 -> alpha*x + 0           = alpha*x
            # x is consumed TWICE (slope Mul + ReLU); both read the producer
            # directly via extra_in, so no fan-out node is materialised — an
            # identity Quantize would emit zero Arch vertices and trip the
            # provenance gate.
            src = g.in_vx(v)[0]
            in_q = g.pmap[src]["qint"]
            a = float(nn.get("alpha", 0.01))
            per_ch = bool(nn.get("per_channel"))
            if per_ch:
                slopes = [float(x) for x in (nn.get("alpha_values") or [])]
                if len(slopes) != nn["channels"]:
                    raise RuntimeError(
                        f"LeakyReLU at vertex {v}: per_channel needs "
                        f"{nn['channels']} alpha_values, got {len(slopes)}")
                ashape = [nn["channels"]]
            else:
                slopes = [a]
                ashape = [1]
            comp = [1.0 - s for s in slopes]

            ca = h.add_vx()
            _set(h, ca, v, op_type="Const", shape=ashape, role="weight",
                 qint=qint, values=slopes)
            m1 = h.add_vx()
            _set(h, m1, v, op_type="Mul", shape=out_shape, qint=qint)
            h.add_edge(ca, m1)

            rl = h.add_vx()
            _set(h, rl, v, op_type="ReLU", shape=out_shape, qint=in_q)
            cb = h.add_vx()
            _set(h, cb, v, op_type="Const", shape=ashape, role="weight",
                 qint=qint, values=comp)
            m2 = h.add_vx()
            _set(h, m2, v, op_type="Mul", shape=out_shape, qint=qint)
            h.add_edge(rl, m2)
            h.add_edge(cb, m2)

            ad = h.add_vx()
            _set(h, ad, v, op_type="Add", shape=out_shape, qint=qint)
            h.add_edge(m1, ad)
            h.add_edge(m2, ad)
            entry[v] = m1            # producer -> slope Mul
            extra_in[v] = [rl]       # producer -> ReLU as well
            exit_[v] = ad

        elif op == "Flatten":
            # Identity gather: row-major flatten preserves element order, but
            # the vertex must exist — it carries the shape change and the
            # provenance the preservation gate requires.
            src = g.in_vx(v)[0]
            idx, gshape = flatten_index_map(out_shape[0])
            gv = h.add_vx()
            _set(h, gv, v, op_type="Gather", shape=gshape, index_map=idx,
                 qint=qint)
            entry[v] = exit_[v] = gv

        elif op == "ActLUT":
            # One UnaryLUT: the layer's learned iq is the consumer-edge
            # Quantize (standard learned-profile mechanism), so the table
            # domain is the producer's post-iq grid; the table oq's format
            # and round/overflow modes ride on the op for the emit worker.
            k_, i_, f_ = (int(x) for x in nn["oq_kif"])
            n = h.add_vx()
            _set(h, n, v, op_type="UnaryLUT", table=nn["fn"], shape=out_shape,
                 round_mode=nn.get("oq_round", "RND"),
                 overflow_mode=nn.get("oq_overflow", "SAT_SYM"),
                 qint={"signed": bool(k_), "int_bits": i_, "frac_bits": f_})
            entry[v] = exit_[v] = n

        elif op == "Softmax":
            # HGQ2 stable softmax over the LAST axis — the transformer's
            # verified chain, with every format from the checkpoint:
            #   t = max(x) - x            (Sub ports: 0 = max, 1 = x — the
            #                              order is only correct together
            #                              with exp_neg storing exp(-t))
            #   e = exp_oq(exp(-t*scaler))     [narrow to exp_iq = HGQ's R1]
            #   s = sum(e)  @ inv_iq DECLARED  [wraps when the checkpoint
            #                                   under-holds: HGQ semantics]
            #   d = inv_oq(1/(s + eps));  y = e * d  (EXACT qint, no rounding
            #                              — HGQ leaves the product float)
            # keepdims=True on both reductions is load-bearing: without it
            # the broadcast targets the wrong axis AND the reductions drop
            # out of the fold group (silently, twice over).
            src = g.in_vx(v)[0]
            in_q = g.pmap[src]["qint"]
            ax = len(out_shape) - 1
            red_shape = out_shape[:-1] + [1]

            def _kifq(kif):
                k_, i_, f_ = (int(x) for x in kif)
                return {"signed": bool(k_), "int_bits": i_, "frac_bits": f_}

            exp_iq = _kifq(nn["exp_iq_kif"])
            exp_oq = _kifq(nn["exp_oq_kif"])
            inv_iq = _kifq(nn["inv_iq_kif"])
            inv_oq = _kifq(nn["inv_oq_kif"])

            mx = h.add_vx()   # max preserves its operands' format
            _set(h, mx, v, op_type="MaxReduce", axis=ax, keepdims=True,
                 shape=red_shape, qint=dict(in_q))
            sb = h.add_vx()   # narrow_x to exp_iq == HGQ's exp_table.iq
            _set(h, sb, v, op_type="Sub", shape=out_shape, qint=exp_iq)
            h.add_edge(mx, sb)
            h.pmap[(mx, sb)] = {"port": 0}

            ex = h.add_vx()
            _set(h, ex, v, op_type="UnaryLUT", table="exp_neg",
                 fn_params={"scaler": float(nn.get("input_scaler", 1.0))},
                 round_mode=nn.get("exp_oq_round", "RND_CONV"),
                 overflow_mode=nn.get("exp_oq_overflow", "SAT"),
                 shape=out_shape, qint=exp_oq)
            h.add_edge(sb, ex)

            sm = h.add_vx()   # declared = inv_iq, NOT widened (see docstring)
            _set(h, sm, v, op_type="SumReduce", axis=ax, keepdims=True,
                 scale_pow2=0, shape=red_shape, qint=inv_iq)
            h.add_edge(ex, sm)

            iv = h.add_vx()
            _set(h, iv, v, op_type="UnaryLUT", table="inv_eps",
                 fn_params={"eps": float(nn.get("epsilon", 1e-7))},
                 round_mode=nn.get("inv_oq_round", "RND_CONV"),
                 overflow_mode=nn.get("inv_oq_overflow", "SAT"),
                 shape=red_shape, qint=inv_oq)
            h.add_edge(sm, iv)

            ml = h.add_vx()   # exact product envelope -> narrow_x elides
            _set(h, ml, v, op_type="Mul", shape=out_shape,
                 qint={"signed": exp_oq["signed"] or inv_oq["signed"],
                       "int_bits": exp_oq["int_bits"] + inv_oq["int_bits"] + 1,
                       "frac_bits": exp_oq["frac_bits"] + inv_oq["frac_bits"]})
            h.add_edge(ex, ml)
            h.add_edge(iv, ml)

            entry[v] = mx
            extra_in[v] = [(sb, 1)]   # x's second consumer: Sub port 1
            exit_[v] = ml

        elif op == "Add":
            n = h.add_vx()
            _set(h, n, v, op_type="Add", shape=out_shape, qint=qint)
            entry[v] = exit_[v] = n

        elif op == "SumPool":
            n = h.add_vx()
            _set(h, n, v, op_type="SumReduce", axis=nn.get("axis", 0),
                 scale_pow2=nn.get("scale_pow2", 0),
                 shape=out_shape, qint=qint)
            entry[v] = exit_[v] = n

        elif op == "ReLU":
            n = h.add_vx()
            _set(h, n, v, op_type="ReLU", shape=out_shape, qint=qint)
            entry[v] = exit_[v] = n

        elif op == "Output":
            n = h.add_vx()
            _set(h, n, v, op_type="Output", shape=out_shape, qint=qint)
            entry[v] = exit_[v] = n

        elif op == "BatchNorm":
            raise RuntimeError(
                f"BatchNorm at vertex {v} must be folded before NN->Op lowering")

        else:
            raise RuntimeError(f"unsupported NN op_type {op!r}")

    for s, t in g.edges:
        h.add_edge(exit_[s], entry[t])
        for extra in extra_in.get(t, ()):
            if isinstance(extra, tuple):
                ev, port = extra          # ported consumer (Softmax's Sub)
                h.add_edge(exit_[s], ev)
                h.pmap[(exit_[s], ev)] = {"port": port}
            else:
                h.add_edge(exit_[s], extra)

    return h


from preservation.structural import make_preservations

LOWER_NN_TO_OP = Lowering(
    name="NN -> Op",
    src=NN_IR, dst=OP_IR, fn=_lower,
    preservations=make_preservations(src_ns="nn", dst_ns="op"),
)
