"""
NN-IR profile.

Vertices are *layers*. Edges are dataflow. Targeted at the kind of network
JEDI-linear produces: small permutation-invariant MLPs over particle
collections. Layer set:

    Input        — entry point; carries shape + qint
    Embedding    — per-particle Dense; same weights applied across the N axis
    Dense        — flat fully-connected layer
    SumPool      — sum-reduce along an axis (typically the particle axis);
                   the operation that gives JEDI-linear its permutation invariance
    BatchNorm    — fold-able into the preceding Dense/Embedding
    ReLU         — activation
    Output       — exit point

Every layer carries an output-side quantization annotation (`qint`):
HGQ-style fixed-point format `(signed, int_bits, frac_bits)`. Inferred
input qint = upstream vertex's output qint.

All NN-IR data lives under pmap key 'nn'.
"""
from typing import Literal
from pydantic import BaseModel, Field
from heterograph import HGraph
from ir.framework import Profile, Issue, Severity, VertexCommon, DataEdge


# ---------- shared quantization type ----------------------------------------

class QInt(BaseModel):
    # int_bits / frac_bits may be NEGATIVE: HGQ learns per-element formats
    # where frac_bits < 0 means a step coarser than 1 and int_bits < 0 a
    # range below 1; (signed=0, int=0, frac=0) is a pruned (always-zero)
    # element. The emit bridge maps these to ALIR QIntervals directly.
    signed: bool
    int_bits: int                  # excluding sign bit
    frac_bits: int

    @property
    def total_bits(self) -> int:
        """Sign bit (if signed) + int_bits + frac_bits."""
        return int(self.signed) + self.int_bits + self.frac_bits


# ---------- vertex schemas --------------------------------------------------

class InputProps(VertexCommon):
    op_type: Literal["Input"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)   # e.g. [N_particles, N_features]
    qint: QInt


class EmbeddingProps(VertexCommon):
    """Dense applied independently to each particle (axis 0). Same weights."""
    op_type: Literal["Embedding"] = Field(alias="_type")
    in_features: int = Field(gt=0)
    out_features: int = Field(gt=0)
    has_bias: bool = True
    qint: QInt


class DenseProps(VertexCommon):
    op_type: Literal["Dense"] = Field(alias="_type")
    in_features: int = Field(gt=0)
    out_features: int = Field(gt=0)
    has_bias: bool = True
    qint: QInt


class Conv2DProps(VertexCommon):
    """2-D convolution over an [H, W, C_in] input; C_out filters, shared
    weights across output positions.

    Lowered as per-output-position lanes of a shared-weight MatMul over
    gathered kh*kw*C_in windows — the Embedding pattern with a window gather.
    `in_features` (the accumulator fan-in) is the window volume, so the
    Dense/Embedding wide-accumulator sizing formula carries over unchanged.

    'same' padding is supported: out = ceil(in/stride) with Keras' ASYMMETRIC
    split (pad_before = total//2), and the pad taps become constant-zero
    entries in the window Gather (index -1) — free wiring, no arithmetic. Zero
    is the correct pad value for convolution (it matches Keras and Alkaid's
    extract_patches); max/average pooling need different pad semantics, so
    those ops stay 'valid'-only."""
    op_type: Literal["Conv2D"] = Field(alias="_type")
    in_channels: int = Field(gt=0)
    out_channels: int = Field(gt=0)
    kernel_size: list[int] = Field(min_length=2, max_length=2)   # [kh, kw]
    strides: list[int] = [1, 1]
    padding: Literal["valid", "same"] = "valid"
    has_bias: bool = True
    qint: QInt

    @property
    def in_features(self) -> int:
        """Window volume kh*kw*C_in — the per-output-scalar fan-in."""
        return self.kernel_size[0] * self.kernel_size[1] * self.in_channels


class MaxPool2DProps(VertexCommon):
    """Max-pool over [H, W, C]: per-channel max over each ph*pw window.
    Lowered to per-window lanes of a within-lane MaxReduce (never a fold-axis
    reduction — the fold machinery only temporalises SumReduce boundaries).

    'valid' only: Keras/Alkaid pad 'same' max-pooling with the most-negative
    value, not zero, and the window Gather can only name a constant ZERO tap.
    A zero pad would silently clamp negative maxima to 0."""
    op_type: Literal["MaxPool2D"] = Field(alias="_type")
    pool_size: list[int] = Field(min_length=2, max_length=2)     # [ph, pw]
    strides: list[int] = Field(min_length=2, max_length=2)       # [sh, sw]
    padding: Literal["valid"] = "valid"
    qint: QInt


class AvgPool2DProps(VertexCommon):
    """Average-pool over [H, W, C]: per-channel mean of each ph*pw window.

    Lowered to per-window lanes of a within-lane SumReduce carrying the
    division as `scale_pow2` — so the window element count MUST be a power of
    two (2x2, 4x4, 2x4, ...). Keras and Alkaid divide by the exact element
    count, not a power-of-two approximation, so a non-pow2 window (e.g. 3x3,
    /9) is NOT exactly representable here and the lowering rejects it rather
    than approximating. Global average pooling is this op with
    pool_size = the full spatial extent (so H*W must be a power of two).

    'valid' only: Keras' 'same' average pooling divides by the count of VALID
    taps per window, which varies at the borders — not a single scale."""
    op_type: Literal["AvgPool2D"] = Field(alias="_type")
    pool_size: list[int] = Field(min_length=2, max_length=2)     # [ph, pw]
    strides: list[int] = Field(min_length=2, max_length=2)       # [sh, sw]
    padding: Literal["valid"] = "valid"
    qint: QInt


class LeakyReLUProps(VertexCommon):
    """y = x if x > 0 else alpha*x  (PReLU = the same op with a learned
    per-channel alpha).

    Lowered EXACTLY, with no LUT, via the algebraic identity

        y = alpha*x + (1 - alpha)*ReLU(x)

    which is x for x > 0 and alpha*x for x <= 0. Costs 2 Muls + 1 Add + 1
    ReLU per element; when alpha is a power of two both Muls degenerate to the
    shift already carried by Arch-IR's AddSub, so a pow2 alpha is free.

    `per_channel` selects PReLU: the slopes are then a length-C tensor carried
    in `alpha_values` (filled by the frontend from the extraction dump) and
    broadcast over the leading axes. The values ride on the op rather than
    being stamped later because the lowering emits TWO slope Consts (alpha and
    1-alpha) that the generic by-name weight stamper cannot tell apart.
    Otherwise `alpha` is the scalar slope."""
    op_type: Literal["LeakyReLU"] = Field(alias="_type")
    alpha: float = 0.01
    per_channel: bool = False
    channels: int | None = None            # required when per_channel
    alpha_values: list[float] | None = None   # per-channel slopes (PReLU)
    qint: QInt


class ActLUTProps(VertexCommon):
    """Table-based activation (HGQ2 QUnaryFunctionLUT): y = oq(fn(iq(x))).

    The layer's learned input quantizer (iq) is the standard consumer-edge
    Quantize (inserted by the learned-profile import, like every layer); the
    TABLE quantizer (oq) rides on this op: `oq_kif` + its round/overflow
    modes grid the table content, and `qint` is the oq envelope. Lowered to a
    single Op-IR UnaryLUT. Note HGQ2's standalone-LUT oq default is
    RND+SAT_SYM — not the RND_CONV+SAT the softmax tables force — so the
    modes must come from the dump, never assumed."""
    op_type: Literal["ActLUT"] = Field(alias="_type")
    fn: str                                   # 'sigmoid', 'tanh', ...
    oq_kif: list[int] = Field(min_length=3, max_length=3)
    oq_round: str = "RND"
    oq_overflow: str = "SAT_SYM"
    qint: QInt


class SoftmaxProps(VertexCommon):
    """HGQ2 QSoftmax over the LAST axis (stable form):

        t = max(x) - x;  e = exp_oq(exp(-exp_iq(t) * input_scaler))
        s = sum(e);      d = inv_oq(1 / (inv_iq(s) + epsilon));  y = e * d

    Lowered to MaxReduce/Sub/UnaryLUT(exp_neg)/SumReduce/UnaryLUT(inv_eps)/Mul
    — the transformer's softmax chain, with the four sub-quantizer formats
    taken from the checkpoint. The SumReduce carries inv_iq as its DECLARED
    qint even when that under-holds the true sum: HGQ's quantizers WRAP by
    default and the wrap is part of the trained function — widening it would
    diverge from Keras in the other direction. The final product is NOT
    quantized in HGQ (enable_oq=False), so the Mul's qint must be the exact
    product format and `qint` here is that envelope."""
    op_type: Literal["Softmax"] = Field(alias="_type")
    stable: bool = True
    input_scaler: float = 1.0
    epsilon: float = 1e-7
    exp_iq_kif: list[int] = Field(min_length=3, max_length=3)
    exp_iq_round: str = "RND"
    exp_iq_overflow: str = "WRAP"
    exp_oq_kif: list[int] = Field(min_length=3, max_length=3)
    exp_oq_round: str = "RND_CONV"
    exp_oq_overflow: str = "SAT"
    inv_iq_kif: list[int] = Field(min_length=3, max_length=3)
    inv_iq_round: str = "RND"
    inv_iq_overflow: str = "WRAP"
    inv_oq_kif: list[int] = Field(min_length=3, max_length=3)
    inv_oq_round: str = "RND_CONV"
    inv_oq_overflow: str = "SAT"
    qint: QInt


class FlattenProps(VertexCommon):
    """[H, W, C] -> [H*W*C], row-major (order-preserving by construction —
    downstream index math is row-major flat everywhere)."""
    op_type: Literal["Flatten"] = Field(alias="_type")
    qint: QInt


class AddProps(VertexCommon):
    """Elementwise (broadcasting) binary add — a branch join / residual.

    JEDI-linear's `QAdd` adds the per-particle stream to a broadcast global
    summary, forming the interaction. Shape is inferred by broadcasting the two
    inputs, so no explicit shape field is stored."""
    op_type: Literal["Add"] = Field(alias="_type")
    qint: QInt


class SumPoolProps(VertexCommon):
    """Reduce along `axis`. JEDI-linear pools the particle axis (axis=0).
    HGQ's QSum applies a power-of-two scale after summing (e.g. 1/8 for a
    particle mean) — carried as scale_pow2 (result x 2^scale_pow2)."""
    op_type: Literal["SumPool"] = Field(alias="_type")
    axis: int = 0
    scale_pow2: int = 0
    qint: QInt


class BatchNormProps(VertexCommon):
    op_type: Literal["BatchNorm"] = Field(alias="_type")
    num_features: int = Field(gt=0)
    epsilon: float = 1e-5
    qint: QInt


class ReLUProps(VertexCommon):
    op_type: Literal["ReLU"] = Field(alias="_type")
    qint: QInt


class OutputProps(VertexCommon):
    op_type: Literal["Output"] = Field(alias="_type")
    qint: QInt


# ---------- structural rules ------------------------------------------------

ARITY = {
    "Input":     (0, 1),
    "Embedding": (1, 1),
    "Dense":     (1, 1),
    "Conv2D":    (1, 1),
    "MaxPool2D": (1, 1),
    "AvgPool2D": (1, 1),
    "LeakyReLU": (1, 1),
    "ActLUT":    (1, 1),
    "Softmax":   (1, 1),
    "Flatten":   (1, 1),
    "Add":       (2, 1),
    "SumPool":   (1, 1),
    "BatchNorm": (1, 1),
    "ReLU":      (1, 1),
    "Output":    (1, 0),
}


def conv2d_out_hw(in_hw: list[int], kernel_size: list[int],
                  strides: list[int], padding: str = "valid") -> list[int]:
    """Output spatial extent of a window sweep: 'valid' -> (D - k)//s + 1,
    'same' -> ceil(D/s) (Keras semantics).

    Shared by Conv2D/MaxPool2D/AvgPool2D shape inference — THE single copy of
    the window arithmetic (nn_to_op and preservation import it; keep it that
    way: the shape-inference triplication is already a known hazard)."""
    if padding == "same":
        return [-(-in_hw[i] // strides[i]) for i in (0, 1)]
    return [(in_hw[i] - kernel_size[i]) // strides[i] + 1 for i in (0, 1)]


def same_pad_offsets(in_hw: list[int], kernel_size: list[int],
                     strides: list[int]) -> list[tuple[int, int]]:
    """Keras' ASYMMETRIC 'same' pad split per axis: (before, after) where
    total = max(0, (out-1)*s + k - in) and before = total // 2."""
    out = conv2d_out_hw(in_hw, kernel_size, strides, "same")
    res = []
    for i in (0, 1):
        total = max(0, (out[i] - 1) * strides[i] + kernel_size[i] - in_hw[i])
        res.append((total // 2, total - total // 2))
    return res


def broadcast_shapes(shapes: list[list[int]]) -> list[int]:
    """NumPy-style right-aligned broadcast of tensor shapes.

    e.g. [[4, 8], [8]] -> [4, 8] (a global summary broadcast over particles)."""
    shapes = [list(s) for s in shapes if s]
    if not shapes:
        return []
    rank = max(len(s) for s in shapes)
    padded = [[1] * (rank - len(s)) + s for s in shapes]
    return [max(dims) for dims in zip(*padded)]


def rule_arity(g: HGraph) -> list[Issue]:
    """Check each vertex's in/out degree against the ARITY table."""
    out: list[Issue] = []
    for v in g.vertices:
        op = g.pmap[v].get("_type")
        if op not in ARITY:
            continue
        want_in, want_out_min = ARITY[op]
        in_n  = len(g.in_vx(v))
        out_n = len(g.out_vx(v))
        if op != "Input" and in_n != want_in:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"{op} requires {want_in} inputs, has {in_n}"))
        if op == "Input" and in_n != 0:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"Input must have 0 inputs, has {in_n}"))
        if op != "Output" and out_n < want_out_min:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"{op} requires >={want_out_min} consumers, has {out_n}"))
        if op == "Output" and out_n != 0:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"Output must have 0 consumers, has {out_n}"))
    return out


def rule_acyclic(g: HGraph) -> list[Issue]:
    """Reject graphs with a directed cycle (DFS three-colouring)."""
    color = {v: 0 for v in g.vertices}
    def dfs(v):
        """Grey/black DFS from `v`; True if a back-edge (cycle) is found."""
        color[v] = 1
        for u in g.out_vx(v):
            if color[u] == 1: return True
            if color[u] == 0 and dfs(u): return True
        color[v] = 2
        return False
    for v in g.vertices:
        if color[v] == 0 and dfs(v):
            return [Issue(Severity.ERROR, "graph", "cycle detected")]
    return []


def rule_single_output(g: HGraph) -> list[Issue]:
    """Require exactly one Output vertex."""
    outs = [v for v in g.vertices if g.pmap[v].get("_type") == "Output"]
    if len(outs) == 0:
        return [Issue(Severity.ERROR, "graph", "no Output vertex")]
    if len(outs) > 1:
        return [Issue(Severity.ERROR, "graph", f"expected 1 Output, found {len(outs)}")]
    return []


# ---------- analyses --------------------------------------------------------

def analysis_count_params(g: HGraph) -> dict:
    """Parameter count by layer + total."""
    total = 0
    by_layer: dict[int, int] = {}
    for v in g.vertices:
        p = g.pmap[v]
        op = p.get("_type")
        if op in ("Dense", "Embedding"):
            n = p["in_features"] * p["out_features"]
            if p.get("has_bias", True):
                n += p["out_features"]
        elif op == "Conv2D":
            kh, kw = p["kernel_size"]
            n = kh * kw * p["in_channels"] * p["out_channels"]
            if p.get("has_bias", True):
                n += p["out_channels"]
        elif op == "LeakyReLU":
            n = p["channels"] if p.get("per_channel") else 0   # PReLU slopes
        elif op == "BatchNorm":
            n = 2 * p["num_features"]
        else:
            n = 0
        if n:
            by_layer[v] = n
            total += n
    return {"total_params": total, "by_layer": by_layer}


def analysis_layer_counts(g: HGraph) -> dict:
    """Count of vertices per op_type."""
    counts: dict[str, int] = {}
    for v in g.vertices:
        op = g.pmap[v].get("_type")
        if op:
            counts[op] = counts.get(op, 0) + 1
    return {"layer_counts": counts}


def analysis_quantization_summary(g: HGraph) -> dict:
    """Bit-width spread across the network — useful for HGQ inspection."""
    bits = []
    by_layer = {}
    for v in g.vertices:
        q = g.pmap[v].get("qint")
        if q is None:
            continue
        total = int(bool(q["signed"])) + q["int_bits"] + q["frac_bits"]
        by_layer[v] = total
        bits.append(total)
    return {
        "bits_min":   min(bits) if bits else 0,
        "bits_max":   max(bits) if bits else 0,
        "bits_mean":  (sum(bits) / len(bits)) if bits else 0,
        "by_layer":   by_layer,
    }


def _qint_bits(q: dict | None) -> int:
    """Total bit-width of a qint dict (None -> 0)."""
    if q is None: return 0
    return int(bool(q["signed"])) + q["int_bits"] + q["frac_bits"]


def _infer_shape(g: HGraph, v: int) -> list[int]:
    """Recursive per-vertex output-shape inference over NN-IR."""
    p = g.pmap[v]
    op = p.get("_type")
    if op == "Input":
        return list(p.get("shape", []))
    ins = list(g.in_vx(v))
    if op == "Add":
        return broadcast_shapes([_infer_shape(g, u) for u in ins])
    in_shape = _infer_shape(g, ins[0]) if ins else []
    if op in ("Dense", "Embedding"):
        return in_shape[:-1] + [p["out_features"]]
    if op == "SumPool":
        ax = p.get("axis", 0)
        return [d for i, d in enumerate(in_shape) if i != ax]
    if op == "Conv2D":
        return conv2d_out_hw(in_shape, p["kernel_size"],
                             p.get("strides", [1, 1]),
                             p.get("padding", "valid")) + [p["out_channels"]]
    if op in ("MaxPool2D", "AvgPool2D"):
        return conv2d_out_hw(in_shape, p["pool_size"], p["strides"]) \
            + [in_shape[2]]
    if op == "Flatten":
        n = 1
        for d in in_shape:
            n *= d
        return [n]
    return in_shape


def analysis_model_summary(g: HGraph) -> dict:
    """Per-layer table: in_shape, out_shape, params, qint bits."""
    summary: list[dict] = []
    for v in g.vertices:
        p = g.pmap[v]
        op = p.get("_type")
        if not op:
            continue
        ins = list(g.in_vx(v))
        in_shape = _infer_shape(g, ins[0]) if ins else None
        out_shape = _infer_shape(g, v)
        params = 0
        if op in ("Dense", "Embedding"):
            params = p["in_features"] * p["out_features"]
            if p.get("has_bias", True):
                params += p["out_features"]
        elif op == "Conv2D":
            kh, kw = p["kernel_size"]
            params = kh * kw * p["in_channels"] * p["out_channels"]
            if p.get("has_bias", True):
                params += p["out_channels"]
        elif op == "BatchNorm":
            params = 2 * p["num_features"]
        summary.append({
            "vx":       v,
            "op":       op,
            "in_shape": in_shape,
            "out_shape": out_shape,
            "params":   params,
            "bits":     _qint_bits(p.get("qint")),
        })
    return {"layers": summary}


def analysis_bops_estimate(g: HGraph) -> dict:
    """HGQ-style Bit-OPs estimate: sum over weighted layers of
    params * in_bits * out_bits. The headline metric in the JEDI-linear /
    HGQ papers."""
    total = 0
    by_layer: dict[int, int] = {}
    for v in g.vertices:
        p = g.pmap[v]
        op = p.get("_type")
        if op not in ("Dense", "Embedding", "Conv2D"):
            continue
        if op == "Conv2D":
            # MACs, not params: the shared kernel is applied at every output
            # position, so BOPs scale with H_out*W_out * window * C_out.
            kh, kw = p["kernel_size"]
            oh, ow, _ = _infer_shape(g, v)
            params = oh * ow * (kh * kw * p["in_channels"] + int(p.get(
                "has_bias", True))) * p["out_channels"]
        else:
            params = p["in_features"] * p["out_features"]
            if p.get("has_bias", True):
                params += p["out_features"]
        ins = list(g.in_vx(v))
        in_bits = _qint_bits(g.pmap[ins[0]].get("qint")) if ins else 0
        out_bits = _qint_bits(p.get("qint"))
        bops = params * in_bits * out_bits
        by_layer[v] = bops
        total += bops
    return {"total_bops": total, "by_layer": by_layer}


def analysis_topology_kind(g: HGraph) -> dict:
    """Sequential vs branching/convergent topology."""
    branching = sum(1 for v in g.vertices if len(g.out_vx(v)) > 1)
    convergent = sum(1 for v in g.vertices
                     if len(g.in_vx(v)) > 1
                     and g.pmap[v].get("_type") not in (None,))
    if branching == 0 and convergent == 0:
        kind = "sequential"
    elif branching == 0:
        kind = "convergent"
    elif convergent == 0:
        kind = "branching"
    else:
        kind = "branching+convergent"
    return {"kind": kind, "branching_vertices": branching, "convergent_vertices": convergent}


# ---------- rewrites --------------------------------------------------------

def rewrite_fold_batchnorm(g: HGraph) -> HGraph:
    """Fold BN into the preceding Dense or Embedding (one consumer each)."""
    h = g.copy()
    to_remove: list[int] = []
    for v in list(h.vertices):
        p = h.pmap[v]
        if p.get("_type") not in ("Dense", "Embedding"):
            continue
        outs = h.out_vx(v)
        if len(outs) != 1:
            continue
        bn = outs[0]
        bp = h.pmap[bn]
        if bp.get("_type") != "BatchNorm":
            continue
        bn_outs = h.out_vx(bn)
        if len(bn_outs) != 1:
            continue
        consumer = bn_outs[0]
        h.rm_edge((v, bn))
        h.rm_edge((bn, consumer))
        h.add_edge(v, consumer)
        h.pmap[v]["has_bias"] = True
        to_remove.append(bn)
    for bn in to_remove:
        h.rm_vx(bn)
    return h


def rewrite_drop_redundant_relu(g: HGraph) -> HGraph:
    """Collapse a ReLU whose sole consumer is another ReLU (idempotent)."""
    h = g.copy()
    to_remove: list[int] = []
    for v in list(h.vertices):
        if h.pmap[v].get("_type") != "ReLU":
            continue
        outs = h.out_vx(v)
        if len(outs) != 1:
            continue
        nxt = outs[0]
        if h.pmap[nxt].get("_type") != "ReLU":
            continue
        for c in list(h.out_vx(nxt)):
            h.rm_edge((nxt, c))
            h.add_edge(v, c)
        h.rm_edge((v, nxt))
        to_remove.append(nxt)
    for n in to_remove:
        h.rm_vx(n)
    return h


# ---------- profile bundle --------------------------------------------------

NN_IR = Profile(
    name="NN-IR",
    edge={"data": DataEdge},
    vertex={
        "Input":     InputProps,
        "Embedding": EmbeddingProps,
        "Dense":     DenseProps,
        "Conv2D":    Conv2DProps,
        "MaxPool2D": MaxPool2DProps,
        "AvgPool2D": AvgPool2DProps,
        "LeakyReLU": LeakyReLUProps,
        "ActLUT":    ActLUTProps,
        "Softmax":   SoftmaxProps,
        "Flatten":   FlattenProps,
        "Add":       AddProps,
        "SumPool":   SumPoolProps,
        "BatchNorm": BatchNormProps,
        "ReLU":      ReLUProps,
        "Output":    OutputProps,
    },
    rules=[rule_arity, rule_acyclic, rule_single_output],
    analyses={
        "layer_counts":           analysis_layer_counts,
        "count_params":           analysis_count_params,
        "quantization_summary":   analysis_quantization_summary,
        "model_summary":          analysis_model_summary,
        "bops_estimate":          analysis_bops_estimate,
        "topology_kind":          analysis_topology_kind,
    },
    rewrites={
        "fold_batchnorm":      rewrite_fold_batchnorm,
        "drop_redundant_relu": rewrite_drop_redundant_relu,
    },
)
