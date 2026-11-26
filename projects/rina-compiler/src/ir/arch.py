"""
Arch-IR profile — DAIS-flavored.

Modeled after the DA Instruction Set (DAIS) from da4ml
(https://github.com/calad0i/da4ml). Each vertex represents a *single scalar*
in an SSA-form, fully unrolled, combinational dataflow graph. No time, no
resource sharing. This is the level where distributed-arithmetic
optimization (replacing multiplications by shifted-add chains) would
operate; for v1 we only build the IR shell and validate it — the DA
optimization itself is a future within-Arch-IR rewrite.

Vertex types (each carries a `qint` describing its output value):
    Input(buf_idx)        — copies one element from the program input array
    Const(value)          — constant scalar (weight or bias element)
    AddSub(sign, shift)   — port0 + sign * port1 * 2^shift  (DA hallmark)
    AddConst(constant)    — port0 + constant * step
    Mul                   — port0 * port1
    ReLU(negate)          — max(±port0, 0)
    Quantize(negate)      — explicit requantization
    Lookup(table)         — unary function via lookup table (ALIR LOOKUP);
                            table names the function ('exp', 'inv', ...)

Edges between binary ops carry a `port: 0|1` annotation under namespace
'arch' to disambiguate non-commutative cases (subtract, mux selectors etc.).

Outputs are NOT vertices. They live in graph-level pmap as a list of
projections {vertex_id, shift, neg}, mirroring DAIS's `out_idxs / out_shifts
/ out_negs`.

All Arch-IR data lives under pmap key 'arch'.
"""
import json
from collections import deque
from typing import Literal
from pydantic import BaseModel, Field
from heterograph import HGraph
from ir.framework import Profile, Issue, Severity, VertexCommon, DataEdge
from ir.nn import QInt


# ---------- vertex schemas --------------------------------------------------

class InputProps(VertexCommon):
    op_type: Literal["Input"] = Field(alias="_type")
    buf_idx: int = Field(ge=0)        # which element of the program input array
    qint: QInt


class ConstProps(VertexCommon):
    op_type: Literal["Const"] = Field(alias="_type")
    value: float
    qint: QInt


class AddSubProps(VertexCommon):
    op_type: Literal["AddSub"] = Field(alias="_type")
    sign:  Literal[1, -1] = 1   # +1 -> add, -1 -> sub
    shift: int = 0              # shift on operand at port 1
    qint:  QInt


class AddConstProps(VertexCommon):
    op_type: Literal["AddConst"] = Field(alias="_type")
    constant: int               # in dtype's quantized step units
    qint: QInt


class MulProps(VertexCommon):
    op_type: Literal["Mul"] = Field(alias="_type")
    qint: QInt


class ReLUProps(VertexCommon):
    op_type: Literal["ReLU"] = Field(alias="_type")
    negate: bool = False
    qint: QInt


class QuantizeProps(VertexCommon):
    op_type: Literal["Quantize"] = Field(alias="_type")
    negate: bool = False
    qint: QInt


class LookupProps(VertexCommon):
    op_type: Literal["Lookup"] = Field(alias="_type")
    table: str
    # table-content quantization semantics + function parameters, threaded
    # from UnaryLUTProps to the emit worker (defaults = historical behaviour).
    # `qint` is the CONTENT envelope (what the ROM holds — keeps Alkaid's
    # inferred word width equal to the declared port width); `grid_qint` is
    # the oq's declared box, which the worker grids/saturates content to.
    round_mode: str = "RND_CONV"
    overflow_mode: str = "SAT"
    fn_params: dict[str, float] | None = None
    grid_qint: QInt | None = None
    qint: QInt


# ---------- graph-level schema ----------------------------------------------

class OutputProj(BaseModel):
    vertex_id: int = Field(ge=0)
    shift: int = 0
    neg: bool = False


class ArchProgram(BaseModel):
    spec_version: int = 0
    inp_shifts: list[int] = []                     # one entry per Input vertex
    outputs: list[OutputProj] = []                 # output projections


# ---------- structural rules ------------------------------------------------

ARITY_IN = {
    "Input":     0,
    "Const":     0,
    "AddSub":    2,
    "AddConst":  1,
    "Mul":       2,
    "ReLU":      1,
    "Quantize":  1,
    "Lookup":    1,
}

BINARY = {"AddSub", "Mul"}


def _vp(g: HGraph, v: int) -> dict:
    """The 'arch' pmap slice of vertex ``v`` (empty dict if absent)."""
    return g.pmap[v]


def rule_arity(g: HGraph) -> list[Issue]:
    """Every op vertex must have exactly its declared fan-in (ARITY_IN)."""
    out = []
    for v in g.vertices:
        op = _vp(g, v).get("_type")
        if op not in ARITY_IN:
            continue
        n = len(g.in_vx(v))
        want = ARITY_IN[op]
        if n != want:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"{op} requires {want} inputs, has {n}"))
    return out


def rule_acyclic(g: HGraph) -> list[Issue]:
    """The dataflow graph must be a DAG — flag any cycle."""
    color = {v: 0 for v in g.vertices}
    def dfs(v):
        """Three-colour DFS; returns True once a back-edge is found."""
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


def rule_binary_ports(g: HGraph) -> list[Issue]:
    """For every binary op, the two incoming edges must be tagged with port=0
    and port=1 in the edge pmap under 'arch'."""
    issues = []
    for v in g.vertices:
        op = _vp(g, v).get("_type")
        if op not in BINARY:
            continue
        ports = []
        for u in g.in_vx(v):
            ep = g.pmap[(u, v)]
            ports.append(ep.get("port"))
        if sorted(ports) != [0, 1]:
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                f"{op} expects edges with port=0 and port=1, got {ports}"))
    return issues


def rule_outputs_valid(g: HGraph) -> list[Issue]:
    """Graph-level outputs must reference existing vertices."""
    prog = g.pmap.get("arch", {})
    if not prog:
        return [Issue(Severity.ERROR, "graph",
                      f"missing graph-level 'arch' program metadata")]
    issues = []
    try:
        ArchProgram(**prog)
    except Exception as e:
        issues.append(Issue(Severity.ERROR, "graph",
                            f"graph-level program metadata invalid: {e}"))
        return issues
    outs = prog.get("outputs", [])
    if not outs:
        issues.append(Issue(Severity.ERROR, "graph", "no outputs declared"))
    for proj in outs:
        vid = proj["vertex_id"]
        if not g.check_vx(vid):
            issues.append(Issue(Severity.ERROR, "graph",
                                f"output projection references missing vertex {vid}"))
    # inp_shifts length sanity
    inputs = [v for v in g.vertices if _vp(g, v).get("_type") == "Input"]
    inp_shifts = prog.get("inp_shifts", [])
    if len(inp_shifts) != len(inputs):
        issues.append(Issue(Severity.ERROR, "graph",
                            f"inp_shifts length {len(inp_shifts)} != Input count {len(inputs)}"))
    return issues


# ---------- analyses --------------------------------------------------------

def analysis_op_counts(g: HGraph) -> dict:
    """Per-op-type vertex counts, plus total vertex/edge tallies."""
    counts: dict[str, int] = {}
    for v in g.vertices:
        op = _vp(g, v).get("_type")
        if op:
            counts[op] = counts.get(op, 0) + 1
    return {"op_counts": counts, "vertex_total": len(g.vertices), "edge_total": len(g.edges)}


def analysis_const_fusion_potential(g: HGraph) -> dict:
    """How many AddSubs are const-add-fusion candidates, and how many fold
    exactly into the 32-bit AddConst payload. Mirrors the JEDI census framing:
    the gap between `candidates` and `fusable` is the round-offset overflow
    tail that must stay Const+AddSub."""
    candidates = fusable = 0
    for v in g.vertices:
        p = _vp(g, v)
        if p.get("_type") != "AddSub":
            continue
        port_of: dict = {}
        for u in g.in_vx(v):
            ep = g.pmap[(u, v)]
            port_of[ep.get("port")] = u
        p0, p1 = port_of.get(0), port_of.get(1)
        if p0 is None or p1 is None:
            continue
        sign = int(p.get("sign", 1)); shift = int(p.get("shift", 0))
        out_frac = p["qint"]["frac_bits"]
        s0 = _vp(g, p0); s1 = _vp(g, p1)
        c1 = s1.get("_type") == "Const"
        c0 = s0.get("_type") == "Const"
        if not (c0 or c1):
            continue
        candidates += 1
        ok = False
        if c1 and _fold_constant(s1["value"], sign, shift, out_frac) is not None:
            ok = True
        elif c0 and sign == 1 and shift == 0 and \
                _fold_constant(s0["value"], 1, 0, out_frac) is not None:
            ok = True
        if ok:
            fusable += 1
    return {"addsub_const_candidates": candidates, "fusable": fusable,
            "unfusable_overflow": candidates - fusable}


def analysis_cse_potential(g: HGraph) -> dict:
    """Redundant vertices removable by global CSE: total non-root vertices
    minus the number of distinct value-equivalence classes. Read-only preview
    of ``rewrite_global_cse``'s reach (excludes the parallel-edge guard, so it
    is an upper bound)."""
    canon = _cse_canon(g)
    duplicates = sum(1 for v in canon if canon[v] != v)
    return {"duplicate_vertices": duplicates,
            "distinct_after_cse": len(g.vertices) - duplicates,
            "vertices": len(g.vertices)}


def analysis_dead_code(g: HGraph) -> dict:
    """Vertices not backward-reachable from the output projections, by op
    type. Inputs are reported but never removed by ``dce`` (positional
    ``inp_shifts`` / external ``buf_idx`` contract)."""
    live = _live_set(g)
    dead: dict[str, int] = {}
    for v in g.vertices:
        if v in live:
            continue
        op = _vp(g, v).get("_type")
        if op:
            dead[op] = dead.get(op, 0) + 1
    return {"dead_by_op": dict(sorted(dead.items())),
            "dead_total": sum(dead.values()),
            "live_total": len(live)}


def analysis_da_potential(g: HGraph) -> dict:
    """How much of the work is currently mul-heavy vs add-heavy. The DA pass
    should drive `mul_count` toward zero by replacing constant-multiplications
    with shifted-add chains."""
    mul_count = sum(1 for v in g.vertices if _vp(g, v).get("_type") == "Mul")
    addsub    = sum(1 for v in g.vertices if _vp(g, v).get("_type") == "AddSub")
    addconst  = sum(1 for v in g.vertices if _vp(g, v).get("_type") == "AddConst")
    return {
        "mul_count":      mul_count,
        "addsub_count":   addsub,
        "addconst_count": addconst,
    }


def analysis_width_distribution(g: HGraph) -> dict:
    """Histogram of qint.total_bits across all vertices — drives DSP/LUT mix."""
    hist: dict[int, int] = {}
    for v in g.vertices:
        q = _vp(g, v).get("qint")
        if not q: continue
        bits = int(bool(q["signed"])) + q["int_bits"] + q["frac_bits"]
        hist[bits] = hist.get(bits, 0) + 1
    return {"width_histogram": dict(sorted(hist.items()))}


def analysis_fanout_distribution(g: HGraph) -> dict:
    """Histogram of consumer counts — high fanout signals replication / buffer trees."""
    hist: dict[int, int] = {}
    max_fanout = 0
    max_v = None
    for v in g.vertices:
        n = len(g.out_vx(v))
        hist[n] = hist.get(n, 0) + 1
        if n > max_fanout:
            max_fanout = n; max_v = v
    return {"fanout_histogram": dict(sorted(hist.items())),
            "max_fanout": max_fanout,
            "max_fanout_vertex": max_v}


def analysis_parallelism_profile(g: HGraph) -> dict:
    """Vertices per dataflow depth — peak parallelism indicates available compute width."""
    visited = set(); order: list[int] = []
    def dfs(v):
        """Post-order DFS; ``order`` ends up reverse-topological."""
        visited.add(v)
        for u in g.out_vx(v):
            if u not in visited: dfs(u)
        order.append(v)
    for v in g.vertices:
        if v not in visited: dfs(v)
    order.reverse()
    depth: dict[int, int] = {}
    for v in order:
        ins = g.in_vx(v)
        depth[v] = 0 if not ins else 1 + max(depth[u] for u in ins)
    profile: dict[int, int] = {}
    for v, d in depth.items():
        profile[d] = profile.get(d, 0) + 1
    return {"vertices_per_depth": dict(sorted(profile.items())),
            "peak_parallelism": max(profile.values()) if profile else 0}


def analysis_weight_reuse(g: HGraph) -> dict:
    """Distribution of how many times each Const is read. High reuse on a Const
    drives weight replication or BRAM port pressure on FPGA."""
    reuse_hist: dict[int, int] = {}
    total_reads = 0
    n_consts = 0
    for v in g.vertices:
        if _vp(g, v).get("_type") != "Const":
            continue
        n_consts += 1
        n = len(g.out_vx(v))
        total_reads += n
        reuse_hist[n] = reuse_hist.get(n, 0) + 1
    avg = total_reads / n_consts if n_consts else 0
    return {"reuse_histogram":   dict(sorted(reuse_hist.items())),
            "total_const_reads": total_reads,
            "consts":            n_consts,
            "avg_reuse":         avg}


def analysis_dataflow_depth(g: HGraph) -> dict:
    """Max dataflow depth overall and at each declared output vertex."""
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
    depth: dict[int, int] = {}
    for v in order:
        ins = g.in_vx(v)
        depth[v] = 0 if not ins else 1 + max(depth[u] for u in ins)
    prog = g.pmap.get("arch", {})
    out_ids = [p["vertex_id"] for p in prog.get("outputs", [])]
    return {
        "max_depth_overall": max(depth.values()) if depth else 0,
        "depth_at_outputs":  {vid: depth[vid] for vid in out_ids if vid in depth},
    }


# ---------- rewrites --------------------------------------------------------

# Signed 32-bit range for the ALIR AddConst payload (opcode 4 packs `constant`
# into data_low; see arch_to_alkaid._alir_spec). A fusion whose folded constant
# falls outside this range must be left as Const + AddSub.
_ADDCONST_MIN = -(2 ** 31)
_ADDCONST_MAX = 2 ** 31 - 1


def _fold_constant(value: float, sign: int, shift: int, out_frac: int):
    """Fold a Const operand of an AddSub into an AddConst integer payload.

    The AddSub computes ``port0 + sign * value * 2^shift`` (value = the Const
    operand). AddConst computes ``port0 + constant * 2^-out_frac``. So the two
    agree iff ``constant = sign * value * 2^shift * 2^out_frac`` is an exact
    integer inside the 32-bit payload window.

    Returns the integer payload, or None when the fold is not exact / not
    representable (e.g. coarse rounding offsets whose payload overflows 32 bits
    — exactly why ``_emit_round_half`` emits Const+AddSub rather than AddConst).
    """
    delta = sign * value * (2.0 ** shift)
    k_float = delta * (2.0 ** out_frac)
    k = round(k_float)
    if abs(k_float - k) > 1e-9:
        return None                      # not an integer number of output steps
    if not (_ADDCONST_MIN <= k <= _ADDCONST_MAX):
        return None                      # overflows the ALIR payload
    # exact reconstruction check (dyadic operands are exact in float64)
    if float(k) * (2.0 ** -out_frac) != delta:
        return None
    return int(k)


def _normalized_copy(g: HGraph) -> HGraph:
    """Copy ``g``, compacting away any holes in the vertex numbering and
    remapping the graph-level output projections through the new ids.

    ``HGraph.copy`` renumbers vertices when the id space has gaps (which vertex
    removal leaves behind) but does *not* fix vertex-id references stored in the
    graph-level pmap, and it shares that pmap slice by reference. Both would
    silently corrupt Arch-IR's ``outputs`` on any downstream copy, so a rewrite
    that removes vertices must return a clean, self-consistent graph.
    """
    h, vmap = g.copy(ret_map=True)
    prog = dict(h.pmap.get("arch", {}))          # unshare from the source graph
    if "outputs" in prog:
        prog["outputs"] = [{**proj, "vertex_id": vmap[proj["vertex_id"]]}
                           for proj in prog["outputs"]]
    h.pmap["arch"] = prog
    return h


def rewrite_fuse_const_add(g: HGraph) -> HGraph:
    """Constant-add fusion: ``Const + AddSub`` -> ``AddConst``.

    An AddSub with one Const operand is a constant offset on the other operand
    — a bias term, a rounding half-LSB, a folded-batchnorm shift. Alkaid's own
    flow absorbs every such offset into an adjacent adder (its ``cadd``, ~free
    in the LUT cost model); Graphite's Op->Arch lowering instead materialises a
    Const scalar plus a full two-input AddSub. On the JEDI p8x3f census this
    accounts for the bulk of the LUT gap vs Alkaid (Graphite 0 AddConst vs
    Alkaid's 3,149).

    The output qint AND the exact ``qiv`` interval are preserved (fusion does
    not change the computed value), so downstream widths are unchanged and the
    transform is bit-exact (verified against ``evaluate_arch``). Non-exact or
    32-bit-overflowing folds are left untouched — correctness gates coverage.

    Fusable positions:
      * port1 is Const (any ``sign``, any ``shift``) -> keep port0;
      * port0 is Const with ``sign=+1, shift=0`` (plain commuted add) -> keep
        port1. ``sign=-1`` on a port0 Const is ``c - x`` (negates the variable),
        which AddConst cannot express, so it is skipped.

    Implemented as a rebuild (same skeleton as CSE/folding/DCE): a first
    read-only scan decides every fusion; the rebuild then skips Consts whose
    every consumer edge was consumed by a fusion (unless they are declared
    outputs), emits AddConsts for fused AddSubs, and copies everything else
    verbatim. The earlier mutate-in-place version (two ``HGraph.copy``s via
    ``_normalized_copy``) took ~134 s on the 185k-scalar p8x3f; the rebuild
    uses only add_vx/add_edge on a fresh graph. Ids are not preserved.
    """
    src = g

    # ---- scan: decide fusions on the source graph (read-only) --------------
    fused: dict[int, tuple[int, int]] = {}     # AddSub v -> (keep_src, payload)
    consumed: set[tuple[int, int]] = set()     # (const_vx, v) edges eaten
    for v in src.vertices:
        p = src.pmap[v]
        if p.get("_type") != "AddSub":
            continue
        port_of: dict[int, int] = {}
        for u in src.in_vx(v):
            ep = src.pmap[(u, v)]
            port_of[ep.get("port")] = u
        p0, p1 = port_of.get(0), port_of.get(1)
        if p0 is None or p1 is None:
            continue
        sign = int(p.get("sign", 1))
        shift = int(p.get("shift", 0))
        out_frac = p["qint"]["frac_bits"]
        s0 = src.pmap[p0]
        s1 = src.pmap[p1]
        # port1 Const: sign/shift fold into the payload
        if s1.get("_type") == "Const":
            k = _fold_constant(s1["value"], sign, shift, out_frac)
            if k is not None:
                fused[v] = (p0, k)
                consumed.add((p1, v))
                continue
        # else port0 Const, plain add only
        if s0.get("_type") == "Const" and sign == 1 and shift == 0:
            k = _fold_constant(s0["value"], 1, 0, out_frac)
            if k is not None:
                fused[v] = (p1, k)
                consumed.add((p0, v))

    # A Const is dropped iff every consumer edge was consumed and it is not
    # itself a declared output (output projections are graph-level pmap
    # entries, not edges, so out_vx does not see them).
    out_ids = {proj["vertex_id"] for proj in
               src.pmap.get("arch", {}).get("outputs", [])}
    dropped: set[int] = set()
    for c in src.vertices:
        if src.pmap[c].get("_type") != "Const" or c in out_ids:
            continue
        outs = src.out_vx(c)
        if outs and all((c, w) in consumed for w in outs):
            dropped.add(c)

    # ---- rebuild ------------------------------------------------------------
    new = HGraph()
    rep: dict[int, int] = {}
    for v in _topo_order(src):
        p = src.pmap[v]
        op = p.get("_type")
        if op is None or v in dropped:
            continue
        nv = new.add_vx()
        rep[v] = nv
        if v in fused:
            keep_src, payload = fused[v]
            slc = {"_type": "AddConst", "constant": int(payload),
                   "qint": p["qint"], "provenance": p.get("provenance")}
            if "qiv" in p:
                slc["qiv"] = list(p["qiv"])    # value unchanged: interval holds
            new.pmap[nv] = slc
            new.add_edge(rep[keep_src], nv)    # unary op: no port annotation
        else:
            new.pmap[nv] = dict(p)
            for u in src.in_vx(v):
                ep = src.pmap[(u, v)]
                new.add_edge(rep[u], nv)
                if ep is not None:
                    new.pmap[(rep[u], nv)] = dict(ep)

    prog = dict(src.pmap.get("arch", {}))
    if "outputs" in prog:
        prog["outputs"] = [{**proj, "vertex_id": rep[proj["vertex_id"]]}
                           for proj in prog["outputs"]]
    new.pmap["arch"] = prog
    return new


def _topo_order(g: HGraph) -> list[int]:
    """Kahn topological order (predecessors before successors). Iterative, so
    it is independent of graph depth — safe on the 185k-scalar unrolled graphs
    where a recursive DFS could approach the recursion limit."""
    indeg = {v: len(g.in_vx(v)) for v in g.vertices}
    q = deque(v for v in g.vertices if indeg[v] == 0)
    order: list[int] = []
    while q:
        v = q.popleft()
        order.append(v)
        for u in g.out_vx(v):
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    return order


def _op_key(p: dict) -> str:
    """Value-affecting signature of a vertex's op: the whole namespaced slice
    except ``provenance`` (which records lineage, not value). qint / qiv are
    included, so two ops that merely share inputs but declare different output
    grids (e.g. two Quantizes) are never conflated."""
    return json.dumps({k: v for k, v in p.items() if k != "provenance"},
                      sort_keys=True, default=str)


def _cse_canon(g: HGraph) -> dict[int, int]:
    """Map every vertex to its canonical representative under value-equivalence:
    same op signature AND same canonical inputs (by port for binary ops) =>
    same value. Processed in topological order so inputs are canonicalised
    first. Inputs (roots) are always kept distinct. The map is idempotent —
    representatives map to themselves, so there are no chains."""
    canon: dict[int, int] = {}
    seen: dict[tuple, int] = {}
    for v in _topo_order(g):
        p = g.pmap[v]
        op = p.get("_type")
        if op is None or op == "Input":
            canon[v] = v
            continue
        if op in BINARY:
            port_ids: dict = {}
            for u in g.in_vx(v):
                port = g.pmap[(u, v)].get("port")
                port_ids[port] = canon.get(u, u)
            in_key: tuple = (port_ids.get(0), port_ids.get(1))
        else:
            in_key = tuple(canon.get(u, u) for u in g.in_vx(v))
        canon[v] = seen.setdefault((in_key, _op_key(p)), v)
    return canon


def _clone_arch_vertex(new: HGraph, w: int) -> int:
    """Shallow clone of a vertex already built in ``new``: same op slice, same
    incoming edges (to the same, already-canonical inputs). Used only to satisfy
    the no-parallel-edges constraint for ``a+a`` twins."""
    nv = new.add_vx()
    new.pmap[nv] = dict(new.pmap[w])
    for u in list(new.in_vx(w)):
        new.add_edge(u, nv)
        ep = new.pmap[(u, w)]
        if ep is not None:
            new.pmap[(u, nv)] = dict(ep)
    return nv


def rewrite_global_cse(g: HGraph) -> HGraph:
    """Global common-subexpression elimination on Arch-IR.

    Alkaid's flow CSEs across the whole trace; Graphite's Op->Arch lowering and
    the per-CMVM-region splice both emit duplicate scalar subgraphs (the same
    weight Const materialised per row, identical shift-add fragments across
    output rows). This pass hash-conses value-equivalent vertices — identical
    op signature *and* identical canonical inputs — into a single representative.

    Implemented as a single **rebuild** in topological order: each source vertex
    is mapped to a canonical vertex in a fresh graph, keyed by its op signature
    and its inputs' already-canonical images. Because inputs are resolved before
    their consumers, multi-level redundancy collapses in one pass — no fixpoint,
    no in-place edge rewiring or vertex removal (which is why the earlier
    mutate-in-place version was pathologically slow on the 185k-scalar graph).
    The result graph is already compact, so ids are not preserved (correct for a
    dedup pass; callers use ``outputs`` / traversal, never hardcoded ids).

    Bit-exact: merged vertices compute the same value by construction (same op,
    same params incl. qint, same inputs), so ``evaluate_arch`` is unchanged;
    verified by regression + framework revalidation.

    Representability guard: HGraph has no parallel edges, so a binary op cannot
    read one vertex on both ports. If both operands canonicalise to the same
    vertex (an ``a+a`` twin), one is shallow-cloned so the op keeps two distinct
    predecessors — a single extra vertex, never an illegal graph. Roots (Input)
    are never merged, so ``inp_shifts`` stays positionally valid.
    """
    src = g
    new = HGraph()
    rep: dict[int, int] = {}                 # src vertex -> canonical new vertex
    seen: dict[tuple, int] = {}              # (in_key, op_key) -> new vertex

    for v in _topo_order(src):
        p = src.pmap[v]
        op = p.get("_type")
        if op is None:
            continue

        if op in BINARY:
            port_in: dict = {}
            for u in src.in_vx(v):
                port = src.pmap[(u, v)].get("port")
                port_in[port] = rep[u]
            in0, in1 = port_in.get(0), port_in.get(1)
        else:
            src_ins = list(src.in_vx(v))
            in0 = rep[src_ins[0]] if src_ins else None
            in1 = None

        # Input vertices are roots: never merged (keeps inp_shifts positional)
        if op == "Input":
            nv = new.add_vx()
            new.pmap[nv] = dict(p)
            rep[v] = nv
            continue

        key = ((in0, in1), _op_key(p))
        existing = seen.get(key)
        if existing is not None:
            rep[v] = existing
            continue

        if op in BINARY and in0 is not None and in0 == in1:
            in1 = _clone_arch_vertex(new, in1)   # twin: distinct 2nd operand

        nv = new.add_vx()
        new.pmap[nv] = dict(p)
        if op in BINARY:
            new.add_edge(in0, nv); new.pmap[(in0, nv)] = {"port": 0}
            new.add_edge(in1, nv); new.pmap[(in1, nv)] = {"port": 1}
        elif in0 is not None:
            new.add_edge(in0, nv)                # unary: no port annotation
        seen[key] = nv
        rep[v] = nv

    prog = dict(src.pmap.get("arch", {}))
    if "outputs" in prog:
        prog["outputs"] = [{**proj, "vertex_id": rep[proj["vertex_id"]]}
                           for proj in prog["outputs"]]
    new.pmap["arch"] = prog
    return new


def _const_props(val: float, max_frac: int = 48) -> tuple[dict, list] | None:
    """(qint, qiv) for a Const carrying ``val``, mirroring the lowering's
    ``const_x`` conventions (lower_op_to_arch.py — which imports this module,
    so the helper lives here): minimal per-value precision (the backend
    contract — blanket-wide const qints mis-compute in Alkaid's C++
    interpreter), qiv = (val, val, step) exact interval, and the documented
    zero-const workaround (0,3,1)/1-bit — a single-value zero interval emits
    zero-width wires that trip SELRANGE in shift_adder instantiations.

    ``max_frac`` is wider than ``_q_value``'s 16: folded products of two
    16-frac consts legitimately need up to 32 fractional bits. Returns None if
    ``val`` is not exactly representable within ``max_frac`` (never for dyadic
    inputs) or its payload would overflow a signed 32-bit spec data field.
    """
    if val == 0.0:
        # int_bits=2 = the envelope of the (0,3,1) workaround interval,
        # matching what const_x's _stamp_iv leaves on lowering-built zeros.
        return {"signed": False, "int_bits": 2, "frac_bits": 0}, [0.0, 3.0, 1.0]
    f = 0
    while f < max_frac and val * (1 << f) != int(val * (1 << f)):
        f += 1
    if val * (1 << f) != int(val * (1 << f)):
        return None
    payload = int(val * (1 << f))
    if not (_ADDCONST_MIN <= payload <= _ADDCONST_MAX):
        return None
    mag = abs(val)
    i = 0
    while (2.0 ** i - 2.0 ** (-f) if val > 0 else 2.0 ** i) < mag:
        i += 1
    step = 2.0 ** (-f)
    return ({"signed": val < 0, "int_bits": i, "frac_bits": f},
            [val, val, step])


def _grid_const(val: float, qint: dict) -> float:
    """A Const's runtime value per ``evaluate_arch``: rounded to its qint grid
    and clipped to its range. Identity for lowering-produced consts (built
    exactly representable); applied for robustness before folding."""
    step = 2.0 ** (-qint["frac_bits"])
    lo = -(2.0 ** qint["int_bits"]) if qint["signed"] else 0.0
    hi = 2.0 ** qint["int_bits"] - step
    return float(min(max(round(val / step) * step, lo), hi))


def rewrite_fold_constants(g: HGraph) -> HGraph:
    """Constant folding: an op whose inputs are all Consts becomes a Const.

    Folds only the ops whose semantics are EXACT and identical between
    ``evaluate_arch`` and ALIR (the arithmetic contract: declared intervals
    cover results, no narrowing): AddSub, AddConst, Mul, and ReLU
    (negate=False). Quantize and Lookup are deliberately not folded — their
    grid semantics differ between the reference (RND) and ALIR (truncation) by
    up to one step, so folding them could bake in the wrong rounding rule.

    Rebuild in topological order (same skeleton as ``rewrite_global_cse``), so
    folds cascade in one pass: a folded Const is visible to its consumers as a
    Const input. The folded Const carries the op's provenance and per-value
    minimal (qint, qiv) via ``_const_props``; a fold whose result is not
    exactly representable is skipped (kept as the original op). Consumed
    Consts may become dead — run ``dce`` afterwards (passes stay orthogonal).
    """
    src = g
    new = HGraph()
    rep: dict[int, int] = {}
    val_of: dict[int, float] = {}            # new Const vertex -> gridded value

    def emit_const(p_src: dict, value: float) -> int | None:
        """Materialise a folded value as a fresh Const vertex (None if not representable)."""
        props = _const_props(value)
        if props is None:
            return None
        cq, qiv = props
        nv = new.add_vx()
        new.pmap[nv] = {"_type": "Const", "value": value, "qint": cq,
                             "qiv": qiv, "provenance": p_src.get("provenance")}
        val_of[nv] = value                   # exactly representable => on-grid
        return nv

    for v in _topo_order(src):
        p = src.pmap[v]
        op = p.get("_type")
        if op is None:
            continue

        if op in BINARY:
            port_in: dict = {}
            for u in src.in_vx(v):
                port = src.pmap[(u, v)].get("port")
                port_in[port] = rep[u]
            in0, in1 = port_in.get(0), port_in.get(1)
            ins = [in0, in1]
        else:
            ins = [rep[u] for u in src.in_vx(v)]
            in0 = ins[0] if ins else None
            in1 = None

        folded = None
        if ins and all(i in val_of for i in ins):
            if op == "AddSub":
                folded = val_of[in0] + p.get("sign", 1) * val_of[in1] \
                    * 2.0 ** p.get("shift", 0)
            elif op == "AddConst":
                folded = val_of[in0] + p["constant"] \
                    * 2.0 ** (-p["qint"]["frac_bits"])
            elif op == "Mul":
                folded = val_of[in0] * val_of[in1]
            elif op == "ReLU" and not p.get("negate"):
                folded = max(val_of[in0], 0.0)
        if folded is not None:
            nv = emit_const(p, folded)
            if nv is not None:
                rep[v] = nv
                continue                     # fold succeeded; op replaced

        # not foldable: copy the vertex verbatim
        nv = new.add_vx()
        new.pmap[nv] = dict(p)
        if op == "Const":
            val_of[nv] = _grid_const(p["value"], p["qint"])
        if op in BINARY:
            new.add_edge(in0, nv); new.pmap[(in0, nv)] = {"port": 0}
            new.add_edge(in1, nv); new.pmap[(in1, nv)] = {"port": 1}
        else:
            for u in ins:
                new.add_edge(u, nv)
        rep[v] = nv

    prog = dict(src.pmap.get("arch", {}))
    if "outputs" in prog:
        prog["outputs"] = [{**proj, "vertex_id": rep[proj["vertex_id"]]}
                           for proj in prog["outputs"]]
    new.pmap["arch"] = prog
    return new


def _live_set(g: HGraph) -> set[int]:
    """Vertices backward-reachable from the declared output projections."""
    live: set[int] = set()
    stack = [proj["vertex_id"] for proj in
             g.pmap.get("arch", {}).get("outputs", [])]
    while stack:
        v = stack.pop()
        if v in live:
            continue
        live.add(v)
        stack.extend(g.in_vx(v))
    return live


def rewrite_dce(g: HGraph) -> HGraph:
    """Dead-code elimination: drop vertices not backward-reachable from the
    output projections.

    Input vertices are ALWAYS kept, dead or not: ``inp_shifts`` is positional
    (one entry per Input) and ``buf_idx`` indexes the external input array, so
    removing an Input would change the program interface, not just its
    internals. Everything else lives iff some output depends on it. Rebuild,
    same skeleton as CSE/folding; ids are not preserved.
    """
    src = g
    live = _live_set(src)
    new = HGraph()
    rep: dict[int, int] = {}

    for v in _topo_order(src):
        p = src.pmap[v]
        op = p.get("_type")
        if op is None:
            continue
        if op != "Input" and v not in live:
            continue
        nv = new.add_vx()
        new.pmap[nv] = dict(p)
        rep[v] = nv
        for u in src.in_vx(v):
            ep = src.pmap[(u, v)]
            new.add_edge(rep[u], nv)
            if ep is not None:
                new.pmap[(rep[u], nv)] = dict(ep)

    prog = dict(src.pmap.get("arch", {}))
    if "outputs" in prog:
        prog["outputs"] = [{**proj, "vertex_id": rep[proj["vertex_id"]]}
                           for proj in prog["outputs"]]
    new.pmap["arch"] = prog
    return new


def _distinct_copy(new: HGraph, w: int) -> int:
    """A distinct vertex equal in value to ``w``, for the parallel-edge twin
    guard. Non-Input vertices are shallow-cloned. Input vertices must NOT be
    cloned — ``buf_idx`` is the position in ``inp_shifts`` (lowering builds them
    1:1) and the input array size is the program interface, so a second Input
    would corrupt both. Instead emit ``AddConst(w, 0)``, which is exactly ``w``
    for any value (``val + 0·step``, no rounding) — a faithful passthrough on a
    fresh vertex."""
    if new.pmap[w]["_type"] != "Input":
        return _clone_arch_vertex(new, w)
    cp = new.add_vx()
    new.pmap[cp] = {"_type": "AddConst", "constant": 0,
                         "qint": dict(new.pmap[w]["qint"]), "provenance": None}
    new.add_edge(w, cp)
    return cp


def rewrite_algebraic_identities(g: HGraph) -> HGraph:
    """Algebraic identity simplification for ops with a special-constant
    operand — the cases constant folding cannot reach because the *other*
    operand is a variable:

        Mul(a, 0) -> 0          Mul(a, 1) -> a        (either port)
        AddSub(a, 0·2^s) -> a   (port1 Const 0, any sign/shift: 0·x = 0)
        AddSub(0, b) -> b       (port0 Const 0, sign=+1 shift=0 only)
        AddConst(a, 0) -> a

    These matter because HGQ's per-element pruning inserts `Const 0` on pruned
    edges (`insert_edge_quantizers`), so the live accumulator chains are full of
    `Mul(activation, 0)` and `AddSub(acc, 0)`. Folding turns the products into
    Const 0 only when *both* operands are const; this pass removes the
    variable-times-zero / plus-zero cases, and its Const-0 results cascade
    (`(x·0)+y → 0+y → y`) within the single topo-order pass. Run it before
    ``fold_constants``/``global_cse`` for the largest combined effect.

    Every rule is a value identity, so the transform is bit-exact. Realised as
    an alias in the rebuild — the op maps to an existing operand vertex (never a
    new one), so no interval question arises. The same twin guard as CSE applies
    when two operands alias to the same vertex.
    """
    src = g
    new = HGraph()
    rep: dict[int, int] = {}
    cval: dict[int, float] = {}              # new Const vertex -> its value

    for v in _topo_order(src):
        p = src.pmap[v]
        op = p.get("_type")
        if op is None:
            continue

        if op in BINARY:
            port_in: dict = {}
            for u in src.in_vx(v):
                port = src.pmap[(u, v)].get("port")
                port_in[port] = rep[u]
            in0, in1 = port_in.get(0), port_in.get(1)
            ins = [in0, in1]
        else:
            ins = [rep[u] for u in src.in_vx(v)]
            in0 = ins[0] if ins else None
            in1 = None

        alias = None
        if op == "Mul":
            if cval.get(in1) == 0.0:
                alias = in1                  # a·0 -> the zero const
            elif cval.get(in0) == 0.0:
                alias = in0
            elif cval.get(in0) == 1.0:
                alias = in1                  # 1·b -> b
            elif cval.get(in1) == 1.0:
                alias = in0
        elif op == "AddSub":
            sign = int(p.get("sign", 1)); shift = int(p.get("shift", 0))
            if cval.get(in1) == 0.0:
                alias = in0                  # a + sign·0·2^s = a  (any sign/shift)
            elif cval.get(in0) == 0.0 and sign == 1 and shift == 0:
                alias = in1                  # 0 + b = b
        elif op == "AddConst":
            if int(p.get("constant", 0)) == 0:
                alias = in0
        if alias is not None:
            rep[v] = alias
            continue

        nv = new.add_vx()
        new.pmap[nv] = dict(p)
        if op == "Const":
            cval[nv] = p["value"]
        if op in BINARY:
            if in0 is not None and in0 == in1:
                in1 = _distinct_copy(new, in1)       # twin: distinct operands
            new.add_edge(in0, nv); new.pmap[(in0, nv)] = {"port": 0}
            new.add_edge(in1, nv); new.pmap[(in1, nv)] = {"port": 1}
        else:
            for u in ins:
                new.add_edge(u, nv)
        rep[v] = nv

    prog = dict(src.pmap.get("arch", {}))
    if "outputs" in prog:
        prog["outputs"] = [{**proj, "vertex_id": rep[proj["vertex_id"]]}
                           for proj in prog["outputs"]]
    new.pmap["arch"] = prog
    return new


# ---------- profile bundle --------------------------------------------------

ARCH_IR = Profile(
    name="Arch-IR (DAIS-flavored)",
    edge={"data": DataEdge},
    vertex={
        "Input":     InputProps,
        "Const":     ConstProps,
        "AddSub":    AddSubProps,
        "AddConst":  AddConstProps,
        "Mul":       MulProps,
        "ReLU":      ReLUProps,
        "Quantize":  QuantizeProps,
        "Lookup":    LookupProps,
    },
    rules=[rule_arity, rule_acyclic, rule_binary_ports, rule_outputs_valid],
    analyses={
        "op_counts":              analysis_op_counts,
        "da_potential":           analysis_da_potential,
        "const_fusion_potential": analysis_const_fusion_potential,
        "cse_potential":          analysis_cse_potential,
        "dead_code":              analysis_dead_code,
        "dataflow_depth":         analysis_dataflow_depth,
        "width_distribution":     analysis_width_distribution,
        "fanout_distribution":    analysis_fanout_distribution,
        "parallelism_profile":    analysis_parallelism_profile,
        "weight_reuse":           analysis_weight_reuse,
    },
    rewrites={
        "fuse_const_add": rewrite_fuse_const_add,
        "global_cse":     rewrite_global_cse,
        "fold_constants": rewrite_fold_constants,
        "algebraic_identities": rewrite_algebraic_identities,
        "dce":            rewrite_dce,
    },
)
