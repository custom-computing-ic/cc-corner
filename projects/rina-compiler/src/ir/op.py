"""
Op-IR profile.

Primitive-op level. NN-IR layers (Dense, Embedding, SumPool, ReLU, ...) are
decomposed into elementary tensor ops here. Each vertex carries its OUTPUT
shape and quantization (qint). Tensor-valued — scalar expansion happens
later, in the Op->Arch lowering.

Op set:
    Const         constant tensor (input / weight / bias)
    MatMul        act @ const-weight (kernel is a Const; CMVM-able)
    ActMatMul     act @ act (both operands dynamic — attention Q·K^T, attn·V;
                  real multipliers, NOT CMVM-able; transpose_b for Q·K^T)
    Add           elementwise add (with broadcasting)
    Sub           elementwise port0 - port1 (with broadcasting)
    Mul           elementwise multiply (with broadcasting)
    ReLU          elementwise max(x, 0)
    UnaryLUT      elementwise unary function via lookup table (exp, inv, ...);
                  the HGQ2/ALIR LOOKUP pattern — softmax = MaxReduce + Sub +
                  UnaryLUT(exp) + SumReduce + UnaryLUT(inv) + Mul
    SumReduce     sum along one axis (lowering target for SumPool)
    MaxReduce     max along one axis (stable-softmax boundary)
    Output        exit point

Reductions carry ``keepdims``: with keepdims=True the reduced axis stays in
the output shape with extent 1, so downstream right-aligned broadcasting
(numpy-style) lines up — required by the softmax decomposition.

Non-commutative binary ops (ActMatMul, Sub) tag their incoming edges with
``port: 0|1`` in the edge pmap under 'op' (the Arch-IR convention, lifted).

All Op-IR data lives under pmap key 'op'.
"""
from typing import Literal
from pydantic import BaseModel, Field
from heterograph import HGraph
from ir.framework import Profile, Issue, Severity, VertexCommon, DataEdge
from ir.nn import QInt   # reuse the same quantization type


# ---------- vertex schemas --------------------------------------------------

class ConstProps(VertexCommon):
    op_type: Literal["Const"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    role: Literal["weight", "bias", "input"] = "weight"
    # Optional real values (row-major flattened, len == prod(shape)). When
    # present, the Op->Arch lowering emits them as scalar Const values so the
    # emit bridge can generate real (not placeholder) hardware.
    values: list[float] | None = None
    # Optional EXACT per-element value intervals [(min, max, step), ...] for
    # role="input" Consts (row-major, len == prod(shape)). A carved kernel's
    # cut-edge input carries its producer's emitted intervals here, so the
    # lowering's exact-interval tracker CONTINUES across the cut — otherwise
    # the declared-qint envelope resets it and interval-dependent semantics
    # (lookup-table domains/guards) silently diverge from the uncut graph.
    elem_iv: list[list[float]] | None = None
    qint: QInt


class MatMulProps(VertexCommon):
    op_type: Literal["MatMul"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    qint: QInt


class ActMatMulProps(VertexCommon):
    """Activation x activation matmul: out = a @ b (b transposed on its last
    two axes if transpose_b). Both operands dynamic — no Const kernel, so no
    CMVM/DA optimisation applies; every scalar product is a real multiplier."""
    op_type: Literal["ActMatMul"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    transpose_b: bool = False
    qint: QInt


class AddProps(VertexCommon):
    op_type: Literal["Add"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    qint: QInt


class SubProps(VertexCommon):
    op_type: Literal["Sub"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    qint: QInt


class MulProps(VertexCommon):
    op_type: Literal["Mul"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    qint: QInt


class ReLUProps(VertexCommon):
    op_type: Literal["ReLU"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    qint: QInt


# Table names the emit worker implements (mirror of TABLE_FNS in
# emit/alkaid_worker.py — keep in sync). 'exp'/'inv' are the legacy
# transformer pair; the rest are the HGQ2-faithful family for imported
# trained models. Validated by rule_lut_tables so an unknown name fails at
# the profile gate instead of as a KeyError inside the alkaid subprocess.
KNOWN_TABLES = {"exp", "inv", "sigmoid", "tanh", "exp_neg", "inv_eps"}


class UnaryLUTProps(VertexCommon):
    """Elementwise unary function realised as a lookup table (ALIR LOOKUP).
    `table` names the function (KNOWN_TABLES); real table contents are a
    backend/bridge concern, not carried in the IR.

    `round_mode`/`overflow_mode` are the quantization semantics of the TABLE
    CONTENT (HGQ's table-place oq): the worker grids each entry with exactly
    these modes. Defaults reproduce the historical behaviour (RND_CONV+SAT —
    what QSoftmax's tables force); a standalone QUnaryFunctionLUT defaults to
    RND+SAT_SYM in HGQ2, which differs on ties and the negative rail — where
    a tanh table lives — so the importer must carry the dumped modes.
    `fn_params` parameterises the function itself (exp_neg's scaler,
    inv_eps's eps)."""
    op_type: Literal["UnaryLUT"] = Field(alias="_type")
    table: str
    shape: list[int] = Field(min_length=1)
    round_mode: str = "RND_CONV"
    overflow_mode: str = "SAT"
    fn_params: dict[str, float] | None = None
    qint: QInt


class QuantizeProps(VertexCommon):
    """Explicit elementwise requantisation — HGQ's input quantizers made
    first-class. `qint` is the per-tensor envelope (max widths); `elem_kif`,
    when present, carries the learned PER-ELEMENT [keep_negative, int_bits,
    frac_bits] (row-major, len == prod(shape)) — the Op->Arch lowering stamps
    them as per-scalar qints, which is what makes emitted hardware match an
    HGQ model's trained function. Inserted on consumer edges (each consumer
    rounds its own copy — a shared producer-side qint cannot express that)."""
    op_type: Literal["Quantize"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    elem_kif: list[list[int]] | None = None
    qint: QInt


class GatherProps(VertexCommon):
    """Pure re-indexing view: output element e = input element index_map[e]
    (flat row-major on both sides; indices may REPEAT — overlapping conv
    windows duplicate source elements). An index of -1 is a CONSTANT ZERO tap
    ('same'-padding taps), materialised as a literal zero scalar / zero-filled
    bus slot. Carries no arithmetic: the Op->Arch lowering emits zero vertices
    and aliases scalars, so a spatial Gather is free wiring; the folded emitter
    renders it as a Graphite-owned wire permutation block between regions. This
    is the 'Op-IR Slice view' the region carve was missing (im2col windows,
    pool windows and Flatten are all instances). Never foldable — it changes
    the lane extent by design and always sits at a region boundary."""
    op_type: Literal["Gather"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)   # output shape
    index_map: list[int]                     # len == prod(shape); -1 = zero tap
    qint: QInt                               # inherited from the producer


class SumReduceProps(VertexCommon):
    op_type: Literal["SumReduce"] = Field(alias="_type")
    axis: int
    keepdims: bool = False
    scale_pow2: int = 0    # result x 2^scale_pow2 (HGQ QSum's post-sum scale)
    shape: list[int] = Field(min_length=1)   # output shape (after reduction)
    qint: QInt


class MaxReduceProps(VertexCommon):
    op_type: Literal["MaxReduce"] = Field(alias="_type")
    axis: int
    keepdims: bool = False
    shape: list[int] = Field(min_length=1)   # output shape (after reduction)
    qint: QInt


class OutputProps(VertexCommon):
    op_type: Literal["Output"] = Field(alias="_type")
    shape: list[int] = Field(min_length=1)
    qint: QInt


# ---------- structural rules ------------------------------------------------

ARITY_IN = {
    "Const":     0,
    "MatMul":    2,
    "ActMatMul": 2,
    "Add":       2,
    "Sub":       2,
    "Mul":       2,
    "ReLU":      1,
    "UnaryLUT":  1,
    "Quantize":  1,
    "Gather":    1,
    "SumReduce": 1,
    "MaxReduce": 1,
    "Output":    1,
}

# Binary ops where operand order matters; their in-edges carry port=0|1.
PORTED_OPS = {"ActMatMul", "Sub"}


def rule_arity(g: HGraph) -> list[Issue]:
    """Check each vertex's input count against ARITY_IN."""
    out = []
    for v in g.vertices:
        op = g.pmap[v].get("_type")
        if op not in ARITY_IN:
            continue
        want = ARITY_IN[op]
        n = len(g.in_vx(v))
        if n != want:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"{op} requires {want} inputs, has {n}"))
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


def rule_lut_tables(g: HGraph) -> list[Issue]:
    """Every UnaryLUT's table name must be one the emit worker implements —
    an unknown name otherwise sails through every IR gate, every fold pass
    and the spec serialisation, and dies as a KeyError in the alkaid
    subprocess."""
    issues = []
    for v in g.vertices:
        p = g.pmap[v]
        if p.get("_type") != "UnaryLUT":
            continue
        if p.get("table") not in KNOWN_TABLES:
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                f"unknown LUT table {p.get('table')!r} — "
                                f"known: {sorted(KNOWN_TABLES)}"))
    return issues


def rule_gather_indices(g: HGraph) -> list[Issue]:
    """Gather's index_map must cover its output shape exactly and every index
    must be either -1 (a constant-zero pad tap) or within the producer's
    element count (dangling indices would alias garbage scalars at
    Op->Arch)."""
    issues = []
    for v in g.vertices:
        p = g.pmap[v]
        if p.get("_type") != "Gather":
            continue
        idx = p["index_map"]
        want = _shape_size(p["shape"])
        if len(idx) != want:
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                f"Gather index_map has {len(idx)} entries, "
                                f"shape {p['shape']} needs {want}"))
        ins = list(g.in_vx(v))
        if ins:
            src_n = _shape_size(g.pmap[ins[0]].get("shape", []))
            bad = [i for i in idx if not (-1 <= i < src_n)]
            if bad:
                issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                    f"Gather index_map out of range for "
                                    f"producer size {src_n}: e.g. {bad[0]}"))
    return issues


def rule_ordered_ports(g: HGraph) -> list[Issue]:
    """Non-commutative binary ops (PORTED_OPS) must have their two in-edges
    tagged port=0 and port=1 in the edge pmap under 'op'."""
    issues = []
    for v in g.vertices:
        op = g.pmap[v].get("_type")
        if op not in PORTED_OPS:
            continue
        ports = []
        for u in g.in_vx(v):
            ep = g.pmap[(u, v)]
            ports.append(ep.get("port"))
        if sorted(p for p in ports if p is not None) != [0, 1] or len(ports) != 2:
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                f"{op} expects in-edges with port=0 and port=1, got {ports}"))
    return issues


def ported_inputs(g: HGraph, v: int) -> tuple[int, int]:
    """Return (port0_vertex, port1_vertex) for a PORTED_OPS vertex."""
    by_port: dict[int, int] = {}
    for u in g.in_vx(v):
        p = g.pmap[(u, v)].get("port")
        if p is not None:
            by_port[p] = u
    if set(by_port) != {0, 1}:
        raise RuntimeError(f"vertex {v}: expected in-edge ports {{0, 1}}, got {sorted(by_port)}")
    return by_port[0], by_port[1]


# ---------- analyses --------------------------------------------------------

def _shape_size(s: list[int]) -> int:
    """Product of a shape's dimensions (empty -> 1)."""
    n = 1
    for d in s: n *= d
    return n


def analysis_op_counts(g: HGraph) -> dict:
    """Per-op_type vertex counts plus vertex/edge totals."""
    counts: dict[str, int] = {}
    for v in g.vertices:
        op = g.pmap[v].get("_type")
        if op:
            counts[op] = counts.get(op, 0) + 1
    return {"op_counts": counts, "vertex_total": len(g.vertices), "edge_total": len(g.edges)}


def analysis_total_tensor_size(g: HGraph) -> dict:
    """Total element count across all non-Output vertex outputs (rough proxy
    for how much the graph will explode when scalar-expanded at Arch-IR)."""
    total = 0
    by_op: dict[str, int] = {}
    for v in g.vertices:
        p = g.pmap[v]
        op = p.get("_type")
        if op in (None, "Output"):
            continue
        sz = _shape_size(p.get("shape", []))
        total += sz
        by_op[op] = by_op.get(op, 0) + sz
    return {"total_elements": total, "by_op": by_op}


def _qint_bits(q: dict | None) -> int:
    """Total bit-width of a qint dict (None -> 0)."""
    if q is None: return 0
    return int(bool(q["signed"])) + q["int_bits"] + q["frac_bits"]


def analysis_flop_estimate(g: HGraph) -> dict:
    """Precise scalar mul/add count predicted from tensor ops + shapes.
    Identifies MatMul's weight input by role (the upstream Const(role=weight))
    so the K dimension is unambiguous."""
    muls = 0
    adds = 0
    for v in g.vertices:
        p = g.pmap[v]
        op = p.get("_type")
        if op == "MatMul":
            weight_v = None; act_v = None
            for u in g.in_vx(v):
                up = g.pmap[u]
                if up.get("_type") == "Const" and up.get("role") == "weight":
                    weight_v = u
                else:
                    act_v = u
            if weight_v is None or act_v is None:
                continue
            wshape = g.pmap[weight_v]["shape"]   # [K, N]
            K, N = wshape
            out_shape = p["shape"]                    # [..., N]
            leading = _shape_size(out_shape[:-1]) if len(out_shape) > 1 else 1
            muls += leading * N * K
            adds += leading * N * max(0, K - 1)
        elif op == "ActMatMul":
            # out [..., M, N]; K from the port-0 operand's last axis.
            try:
                a, _b = ported_inputs(g, v)
            except RuntimeError:
                continue   # missing ports — reported by rule_ordered_ports
            K = g.pmap[a]["shape"][-1]
            out_size = _shape_size(p["shape"])
            muls += out_size * K
            adds += out_size * max(0, K - 1)
        elif op in ("Add", "Sub"):
            adds += _shape_size(p["shape"])
        elif op == "Mul":
            muls += _shape_size(p["shape"])
        elif op in ("SumReduce", "MaxReduce"):
            ins = list(g.in_vx(v))
            if not ins: continue
            in_shape = g.pmap[ins[0]]["shape"]
            ax = p["axis"]
            K = in_shape[ax]
            out_size = _shape_size([d for i, d in enumerate(in_shape) if i != ax])
            # MaxReduce lowers to 2 AddSubs + 1 ReLU per pairwise max.
            per_step = 2 if op == "MaxReduce" else 1
            adds += out_size * max(0, K - 1) * per_step
    return {
        "scalar_muls":  muls,
        "scalar_adds":  adds,
        "macs":         muls,         # 1 MAC = 1 mul + 1 add (the matched add)
        "total_ops":    muls + adds,
    }


def analysis_weight_memory(g: HGraph) -> dict:
    """Sum of weight + bias storage. Both element count and total bits."""
    elements = 0
    bits = 0
    by_role: dict[str, int] = {}
    for v in g.vertices:
        p = g.pmap[v]
        if p.get("_type") != "Const":
            continue
        role = p.get("role", "weight")
        if role == "input":
            continue
        sz = _shape_size(p.get("shape", []))
        elements += sz
        bits += sz * _qint_bits(p.get("qint"))
        by_role[role] = by_role.get(role, 0) + sz
    return {"elements": elements, "bits": bits, "by_role": by_role}


def analysis_activation_memory(g: HGraph) -> dict:
    """Sum of intermediate tensor sizes (compute outputs)."""
    elements = 0
    bits = 0
    for v in g.vertices:
        p = g.pmap[v]
        op = p.get("_type")
        if op in (None, "Const", "Output"):
            continue
        sz = _shape_size(p.get("shape", []))
        elements += sz
        bits += sz * _qint_bits(p.get("qint"))
    return {"elements": elements, "bits": bits}


# ---------- profile bundle --------------------------------------------------

OP_IR = Profile(
    name="Op-IR",
    edge={"data": DataEdge},
    vertex={
        "Const":     ConstProps,
        "MatMul":    MatMulProps,
        "ActMatMul": ActMatMulProps,
        "Add":       AddProps,
        "Sub":       SubProps,
        "Mul":       MulProps,
        "ReLU":      ReLUProps,
        "UnaryLUT":  UnaryLUTProps,
        "Quantize":  QuantizeProps,
        "Gather":    GatherProps,
        "SumReduce": SumReduceProps,
        "MaxReduce": MaxReduceProps,
        "Output":    OutputProps,
    },
    rules=[rule_arity, rule_acyclic, rule_ordered_ports, rule_gather_indices,
           rule_lut_tables],
    analyses={
        "op_counts":          analysis_op_counts,
        "total_tensor_size":  analysis_total_tensor_size,
        "flop_estimate":      analysis_flop_estimate,
        "weight_memory":      analysis_weight_memory,
        "activation_memory":  analysis_activation_memory,
    },
    rewrites={},
)
