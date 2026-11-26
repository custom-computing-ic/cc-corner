"""
Folding — an Op-IR optimization. Fold-axis detection, fold-group formation,
N/P/T policy, in-place annotation, validation, and fold analyses.

Folding is NOT an IR: it is an optimization *of* Op-IR. ``annotate_folds``
stamps the fold policy into the ``fold`` namespace of the SAME Op-IR graph —
no isomorphic graph copy, no lowering ceremony. (The earlier design carried a
separate "Fold-IR" profile that mirrored Op-IR 1:1 and copied its fields; per
the minimal-IRs principle — every IR must have a reason to exist, and each IR
owns its optimizations — that layer was removed. Everything here operates on,
and results in, the one Op-IR graph.)

Ported and adapted from STAIR (Vitta, MEng 2026): equation-aware fold-axis
detection (`einsum_axes.py`) + union-find fold grouping + the N/P/T formulation
(`fold_plan.py`). Two deliberate adaptations to Graphite's design:

  1. **Shape-based, not einsum-string-based.** STAIR reads explicit einsum
     labels (`bnf,fo->bno`) and folds an axis that is preserved input->output
     and does not index the weights. Graphite's Op-IR is tensor-level: each
     vertex carries only its output `shape`. The fold axis is therefore a
     *structural* axis — any axis except the last (feature) axis, of static
     extent > 1, that is preserved with equal extent across an edge. This is
     the shape-space image of STAIR's rule: the weight is a leaf Const whose
     tensor does not carry the structural axis, so weight/bias/input Consts are
     never folded (the kernel is shared across lanes).

  2. **Singletons fold too.** STAIR derives parallelism only from intra-group
     edges, so an isolated foldable layer is dropped. Graphite reads N from the
     node's own structural extent, so a lone foldable op still folds.

Public surface:

  - ``plan_folds(g, factor=|lanes=)``      pure analysis -> {vertex: fold fields}
  - ``annotate_folds(g, factor=|lanes=)``  the optimization: stamp fields into
                                           ``g.pmap[v][FOLD_NS]`` (validated)
  - ``validate_fold_annotation(g)``        N/P/T legality, group consistency +
                                           the two fold-semantic invariants
  - ``fold_summary / compute_instances / fold_latency_floor``  analyses
  - registered on OP_IR: rewrite ``"fold"`` (spatial baseline), the analyses

Consumers (scheduler, hardware report, binding, DSE, cost oracle, emitters)
take the annotated Op-IR graph.
"""
from __future__ import annotations

import math

from heterograph import HGraph

from ir.framework import Issue, Severity

# The fold annotation namespace on the Op-IR graph. (Kept as "fold" — the same
# key the retired Fold-IR profile used — so downstream readers are unchanged.)
FOLD_NS = "fold"

# Compute ops whose output preserves the structural (lane) axis, and which are
# therefore candidates for temporal folding. Const (weights/inputs) and Output
# are leaves; a SumReduce that *consumes* a fold axis is handled as a boundary.
#
# ActMatMul (attention Q·K^T / attn·V) is deliberately NOT foldable: its output
# rows depend on *all* rows of the port-1 operand, so it is all-to-all across
# the lane axis — a fold-group boundary, exactly like the paper story "fold
# groups terminate at attention". (Folding attention across the *head* axis is
# a future refinement; it needs per-head lane bookkeeping this planner does not
# yet model.)
#
# SumReduce/MaxReduce over a NON-fold axis (softmax's smax/ssum: axis=1 keepdims
# on [S, seq] -> [S, 1]) are per-lane ops — each lane reduces its own feature
# row — and JOIN their group as members. The output-shape predicate separates
# the two cases naturally: a fold-axis reduction's output LOSES the structural
# axis ([S,D] -> [D] or keepdims [1,D] with extent 1), so it never qualifies as
# a member; a feature-axis reduction keeps it ([S,1], axis 0 extent S). This is
# what makes the softmax chain a SINGLE-INPUT per-lane kernel (scores row in ->
# attn row out) — the enabler for the folded attention emit.
_FOLDABLE_OPS = {"MatMul", "Add", "Sub", "Mul", "ReLU", "UnaryLUT", "Quantize",
                 "SumReduce", "MaxReduce"}


# ---------- structural-axis helpers -----------------------------------------

def _op(g: HGraph, v: int) -> dict:
    """The Op-IR slice of a vertex — op_type, shape, axis, and friends."""
    return g.pmap[v]


def structural_axes(shape: list[int]) -> list[int]:
    """Axes that can carry lane identity: every axis except the last (feature)
    axis, with static extent > 1."""
    if not shape:
        return []
    return [i for i in range(len(shape) - 1) if shape[i] and shape[i] > 1]


def _axis_extents(shape: list[int]) -> dict[int, int]:
    """Map each structural (lane-carrying) axis to its extent."""
    return {a: shape[a] for a in structural_axes(shape)}


def shared_fold_axis(shape_s: list[int], shape_t: list[int]) -> int | None:
    """Lowest structural axis present with equal extent (>1) in both shapes.

    This is the lane-preserving predicate: an edge whose endpoints agree on a
    structural axis carries the same lane identity across that axis.
    """
    es, et = _axis_extents(shape_s), _axis_extents(shape_t)
    common = [a for a in es if et.get(a) == es[a]]
    return min(common) if common else None


# ---------- union-find (ported verbatim from STAIR) -------------------------

class _UnionFind:
    """Disjoint-set forest over vertices — fold grouping by union of edges."""

    def __init__(self, items):
        """Each item starts in its own singleton set."""
        self._parent = {item: item for item in items}

    def find(self, item):
        """Representative of item's set, with path halving."""
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, left, right) -> None:
        """Merge the sets containing left and right."""
        a, b = self.find(left), self.find(right)
        if a != b:
            self._parent[a] = b

    def groups(self) -> dict:
        """Map each representative to the list of members in its set."""
        out: dict = {}
        for item in self._parent:
            out.setdefault(self.find(item), []).append(item)
        return out


# ---------- N/P/T policy ----------------------------------------------------

def _npt(parallelism_n: int, factor: int | None, lanes: int | None) -> tuple[int, int]:
    """Resolve (P, T) for a group of logical parallelism N under one knob.

    ``lanes`` pins P directly; ``factor`` requests ~`factor` temporal steps and
    derives P = ceil(N / factor). Both are clamped to [1, N]. T = ceil(N / P).
    factor=1 (or lanes>=N) gives the fully spatial baseline P=N, T=1.
    """
    if lanes is not None:
        p = max(1, min(int(lanes), parallelism_n))
    else:
        steps = max(1, min(int(factor), parallelism_n))
        p = max(1, math.ceil(parallelism_n / steps))
    t = max(1, math.ceil(parallelism_n / p))
    return p, t


# ---------- the planner -----------------------------------------------------

def plan_folds(g: HGraph, *, factor: int | None = None,
               lanes: int | None = None) -> dict[int, dict]:
    """Return ``{vertex_id: fold-field dict}`` implementing the N/P/T policy.

    Exactly one of ``factor`` or ``lanes`` must be given. Every vertex gets a
    dict; ungrouped vertices get the unfolded default (N=P=T=1, fold_group=None).
    SumReduce vertices additionally get a ``reduce_mode``.
    """
    if (factor is None) == (lanes is None):
        raise ValueError("plan_folds requires exactly one of factor= or lanes=")
    if factor is not None and factor < 1:
        raise ValueError(f"fold factor must be >= 1, got {factor}")
    if lanes is not None and lanes < 1:
        raise ValueError(f"fold lanes must be >= 1, got {lanes}")

    # 1. Union foldable compute nodes joined by an axis-preserving edge.
    foldable = [
        v for v in g.vertices
        if _op(g, v).get("_type") in _FOLDABLE_OPS
        and structural_axes(_op(g, v).get("shape", []))
    ]
    fold_set = set(foldable)
    uf = _UnionFind(foldable)
    for s, t in g.edges:
        if s in fold_set and t in fold_set:
            if shared_fold_axis(_op(g, s)["shape"], _op(g, t)["shape"]) is not None:
                uf.union(s, t)

    # 2. Assemble groups, choose each group's common axis + parallelism N.
    fields: dict[int, dict] = {}
    node_group: dict[int, int] = {}
    group_meta: dict[int, tuple[int, int, int, int]] = {}   # gid -> (axis, N, P, T)
    gid = 0
    for members in uf.groups().values():
        members = sorted(members)
        # Common (axis, extent) shared by every member.
        common: set | None = None
        for v in members:
            ax = set(_axis_extents(_op(g, v)["shape"]).items())
            common = ax if common is None else (common & ax)
        if not common:
            continue   # no axis shared by all members -> not a coherent group
        axis, parallelism_n = sorted(common)[0]
        p, t = _npt(parallelism_n, factor, lanes)
        for v in members:
            node_group[v] = gid
            fields[v] = {
                "fold_axes": [axis],
                "fold_group": gid,
                "parallelism_N": parallelism_n,
                "lanes_P": p,
                "temporal_steps_T": t,
            }
        group_meta[gid] = (axis, parallelism_n, p, t)
        gid += 1

    # 3. Reduction boundaries: a SumReduce that reduces a producing group's
    #    fold axis becomes that group's synchronisation point.
    for v in g.vertices:
        p_slice = _op(g, v)
        if p_slice.get("_type") != "SumReduce":
            continue
        reduced_axis = p_slice.get("axis")
        chosen = None
        for u in g.in_vx(v):
            ggid = node_group.get(u)
            if ggid is None:
                continue
            axis, parallelism_n, lanes_p, steps_t = group_meta[ggid]
            if axis == reduced_axis:
                chosen = (ggid, parallelism_n, lanes_p, steps_t)
                break
        if chosen is None:
            continue
        ggid, parallelism_n, lanes_p, steps_t = chosen
        if steps_t == 1:
            mode = "spatial"
        elif lanes_p == 1:
            mode = "temporal_accumulate"
        else:
            mode = "hybrid"
        fields[v] = {
            "fold_axes": [reduced_axis],
            "fold_group": ggid,
            "parallelism_N": parallelism_n,
            "lanes_P": lanes_p,
            "temporal_steps_T": steps_t,
            "reduce_mode": mode,
        }

    # 4. Everything else is unfolded.
    for v in g.vertices:
        if v in fields:
            continue
        unfolded = {
            "fold_axes": [],
            "fold_group": None,
            "parallelism_N": 1,
            "lanes_P": 1,
            "temporal_steps_T": 1,
        }
        if _op(g, v).get("_type") == "SumReduce":
            unfolded["reduce_mode"] = "spatial"
        fields[v] = unfolded

    return fields


# ---------- the optimization: in-place fold annotation -----------------------

def _fold(g: HGraph, v: int) -> dict:
    """The fold-annotation slice of a vertex — N/P/T policy and reduce_mode."""
    return g.pmap[v].get(FOLD_NS, {})


def annotate_folds(g: HGraph, *, factor: int | None = None,
                   lanes: int | None = None) -> HGraph:
    """Fold the graph: stamp the N/P/T policy into ``g.pmap[v][FOLD_NS]``.

    This is Op-IR's folding optimization. It mutates ``g`` in place (replacing
    any previous fold annotation — a DSE sweep re-annotates the same graph per
    factor) and returns it. The annotation is validated before returning:
    a policy that fails N/P/T legality, group consistency, or either
    fold-semantic invariant raises rather than ships.
    """
    fields = plan_folds(g, factor=factor, lanes=lanes)
    for v in g.vertices:
        g.pmap[v][FOLD_NS] = fields[v]
    issues = validate_fold_annotation(g)
    if issues:
        lines = "\n".join(f"  {i}"
                          for i in issues)
        raise RuntimeError(f"fold annotation invalid:\n{lines}")
    return g


# ---------- validation -------------------------------------------------------
# The checks that make a fold policy a VALID one. The first two are the retired
# Fold-IR profile's structural rules; the last two are the fold-semantic
# invariants formerly enforced as lowering preservations (Graphite's
# contribution over STAIR's after-the-fact symbolic checker). The four
# structural-isomorphism preservations died with the graph copy they checked.

def check_npt_legal(g: HGraph) -> list[Issue]:
    """1 <= P <= N and T == ceil(N / P) — the folding arithmetic must close."""
    out = []
    for v in g.vertices:
        p = _fold(g, v)
        if "parallelism_N" not in p:
            continue
        N, P, T = p["parallelism_N"], p["lanes_P"], p["temporal_steps_T"]
        if not (1 <= P <= N):
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"lanes_P={P} outside [1, N={N}]"))
        want_t = math.ceil(N / P) if P else None
        if want_t is not None and T != want_t:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"temporal_steps_T={T} != ceil(N/P)={want_t}"))
    return out


def check_group_consistency(g: HGraph) -> list[Issue]:
    """All members of a fold group agree on (N, P, T) — lanes must line up."""
    groups: dict[int, set] = {}
    for v in g.vertices:
        p = _fold(g, v)
        gid = p.get("fold_group")
        if gid is None:
            continue
        groups.setdefault(gid, set()).add(
            (p["parallelism_N"], p["lanes_P"], p["temporal_steps_T"]))
    out = []
    for gid, npts in groups.items():
        if len(npts) > 1:
            out.append(Issue(Severity.ERROR, f"fold_group {gid}",
                             f"inconsistent N/P/T across members: {sorted(npts)}"))
    return out


def check_fold_axis_extent(g: HGraph) -> list[Issue]:
    """A folded compute op's parallelism_N must equal the real extent of its
    fold axis — folding may not invent or mis-size parallelism."""
    out = []
    for v in g.vertices:
        p = _fold(g, v)
        if p.get("fold_group") is None:
            continue
        if p.get("reduce_mode") is not None:
            continue   # reduction BOUNDARY: its output drops the fold axis
                       # (member reductions — feature-axis smax/ssum — carry no
                       # reduce_mode and keep the fold axis, so they are checked)
        shape = _op(g, v).get("shape") or []
        for a in p.get("fold_axes") or []:
            if a >= len(shape) or shape[a] != p.get("parallelism_N"):
                out.append(Issue(
                    Severity.ERROR, f"vertex {v}",
                    f"parallelism_N={p.get('parallelism_N')} != shape[{a}]="
                    f"{shape[a] if a < len(shape) else 'oob'}"))
    return out


def check_reduction_consumes_axis(g: HGraph) -> list[Issue]:
    """A temporalised SumReduce must reduce its own group's fold axis and be
    fed by a member of that group — the reduction-boundary contract."""
    out = []
    group_of = {v: _fold(g, v).get("fold_group") for v in g.vertices}
    for v in g.vertices:
        p = _fold(g, v)
        if _op(g, v).get("_type") != "SumReduce":
            continue
        if p.get("reduce_mode", "spatial") == "spatial":
            continue
        gid = p.get("fold_group")
        if gid is None:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             "temporalised reduction has no fold_group"))
            continue
        if _op(g, v).get("axis") not in (p.get("fold_axes") or []):
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"reduce axis {_op(g, v).get('axis')} not the "
                             f"group fold axis {p.get('fold_axes')}"))
        if not any(group_of.get(u) == gid for u in g.in_vx(v)):
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"reduction boundary for group {gid} has no "
                             f"producer in that group"))
    return out


def validate_fold_annotation(g: HGraph) -> list[Issue]:
    """All fold-policy checks on an annotated Op-IR graph."""
    return (check_npt_legal(g) + check_group_consistency(g)
            + check_fold_axis_extent(g) + check_reduction_consumes_axis(g))


# ---------- analyses ---------------------------------------------------------
# Fold analyses over an annotated Op-IR graph (moved verbatim from the retired
# Fold-IR profile; op_type now read from the Op-IR slice).

_COMPUTE_OPS = {"MatMul", "ActMatMul", "Add", "Sub", "Mul", "ReLU",
                "UnaryLUT", "Quantize", "SumReduce", "MaxReduce"}


def fold_summary(g: HGraph) -> dict:
    """Per-group view: fold axis, N/P/T, members, reduction boundaries."""
    groups: dict[int, dict] = {}
    for v in g.vertices:
        p = _fold(g, v)
        gid = p.get("fold_group")
        if gid is None:
            continue
        d = groups.setdefault(gid, {
            "axis": None,
            "N": p["parallelism_N"],
            "P": p["lanes_P"],
            "T": p["temporal_steps_T"],
            "members": [],
            "reductions": [],
        })
        d["members"].append(v)
        axes = set(p.get("fold_axes") or [])
        d["axis"] = axes if d["axis"] is None else (d["axis"] & axes)
        if (_op(g, v).get("_type") == "SumReduce"
                and p.get("reduce_mode", "spatial") != "spatial"):
            d["reductions"].append(v)
    for d in groups.values():
        d["axis"] = sorted(d["axis"] or [])
        d["members"].sort()
    return {"num_groups": len(groups), "groups": dict(sorted(groups.items()))}


def compute_instances(g: HGraph) -> dict:
    """Physical compute kernels under folding vs fully unrolled.

    At Op-IR a tensor op stands in for N lane-applications. Fully unrolled
    instantiates N kernels; folded instantiates P and reuses them over T steps.
    Summing P (vs N) across compute vertices is the first-order area proxy.
    """
    folded = 0
    unrolled = 0
    for v in g.vertices:
        if _op(g, v).get("_type") not in _COMPUTE_OPS:
            continue
        p = _fold(g, v)
        folded += p.get("lanes_P", 1)
        unrolled += p.get("parallelism_N", 1)
    return {
        "physical_instances_folded": folded,
        "physical_instances_unrolled": unrolled,
        "instances_saved": unrolled - folded,
        "reuse_ratio": (unrolled / folded) if folded else 1.0,
    }


def fold_latency_floor(g: HGraph) -> dict:
    """Temporal-reuse latency floor: max group T (extra cycles forced by reuse).

    A floor, not the schedule length — the real number comes from the
    II/latency scheduler that consumes the annotation. Here it flags how much
    serial pressure the chosen fold policy introduces.
    """
    per_group: dict[int, int] = {}
    max_t = 1
    for v in g.vertices:
        T = _fold(g, v).get("temporal_steps_T", 1)
        max_t = max(max_t, T)
        gid = _fold(g, v).get("fold_group")
        if gid is not None:
            per_group[gid] = max(per_group.get(gid, 1), T)
    return {"max_temporal_steps": max_t, "per_group_steps": dict(sorted(per_group.items()))}


# ---------- output-neuron tiling (a sibling fold, on the FEATURE axis) --------
# Particle folding (above) reuses one physical kernel across the STRUCTURAL
# (lane) axis, where every lane shares the SAME baked-constant kernel. Output-
# neuron tiling is its sibling on the FEATURE (last) axis of an unfolded dense
# op: compute Q of the F output neurons per cycle and reuse one MAC block over
# ceil(F/Q) steps. It is a SEPARATE annotation (own namespace) because the two
# folds differ in kind — the feature axis is excluded from `structural_axes`
# precisely because each output neuron has DIFFERENT weights, so tiling it needs
# a weight-ROM + MAC (runtime weights), not a shared baked-constant kernel. Only
# UNFOLDED dense MatMuls are eligible; a lane-folded op is left to particle
# folding. Emitter (fold_dense.py) is future work — this is the IR annotation.

NEURON_FOLD_NS = "neuron_fold"

_NEURON_TILEABLE_OPS = {"MatMul"}


def _is_unfolded_dense(g: HGraph, v: int) -> int | None:
    """Out-feature count F if `v` is an unfolded dense MatMul worth tiling, else
    None. Unfolded = no FOLD_NS lane group; dense = a flat feature vector (no
    structural axis) with last-axis extent > 1. Independent of whether particle
    folding has run: a MatMul carrying a structural axis is excluded either way.
    """
    op = _op(g, v)
    if op.get("_type") not in _NEURON_TILEABLE_OPS:
        return None
    shape = op.get("shape") or []
    if structural_axes(shape):        # has a lane axis -> particle folding's job
        return None
    if g.pmap[v].get(FOLD_NS, {}).get("fold_group") is not None:
        return None
    if not shape or not shape[-1] or shape[-1] <= 1:
        return None
    return int(shape[-1])


def _neuron_npt(out_features: int, q: int | None) -> tuple[int, int]:
    """Resolve (Q, steps) for F output neurons. q=None or q>=F is fully spatial
    (Q=F, steps=1, today's tail); otherwise Q is clamped to [1, F] and
    steps = ceil(F / Q)."""
    qq = out_features if q is None else max(1, min(int(q), out_features))
    return qq, max(1, math.ceil(out_features / qq))


def plan_neuron_folds(g: HGraph, *,
                      neurons_per_step: int | None = None) -> dict[int, dict]:
    """Return ``{vertex_id: neuron-fold fields}`` for every unfolded dense
    MatMul. ``neurons_per_step`` (Q) is the count computed per cycle; None (or
    >= a vertex's out-feature extent) means fully spatial (steps=1). Vertices
    that are not unfolded dense ops are omitted — an absent annotation means
    "not tiled"."""
    fields: dict[int, dict] = {}
    for v in g.vertices:
        f = _is_unfolded_dense(g, v)
        if f is None:
            continue
        q, steps = _neuron_npt(f, neurons_per_step)
        fields[v] = {"out_features": f, "neurons_per_step_Q": q,
                     "neuron_steps": steps}
    return fields


def _neuron_fold(g: HGraph, v: int) -> dict:
    """The neuron-fold slice of a vertex (empty if not tiled)."""
    return g.pmap[v].get(NEURON_FOLD_NS, {})


def annotate_neuron_folds(g: HGraph, *,
                          neurons_per_step: int | None = None) -> HGraph:
    """Tile the unfolded dense ops: stamp ``g.pmap[v][NEURON_FOLD_NS]``.

    Mutates ``g`` in place and returns it. Composes with particle folding — it
    only ever annotates vertices particle folding left unfolded, in a disjoint
    namespace. Validated before returning; an illegal policy raises."""
    fields = plan_neuron_folds(g, neurons_per_step=neurons_per_step)
    for v in fields:
        g.pmap[v][NEURON_FOLD_NS] = fields[v]
    issues = validate_neuron_fold_annotation(g)
    if issues:
        lines = "\n".join(f"  {i}" for i in issues)
        raise RuntimeError(f"neuron-fold annotation invalid:\n{lines}")
    return g


def validate_neuron_fold_annotation(g: HGraph) -> list[Issue]:
    """Neuron-fold legality: 1 <= Q <= F, steps == ceil(F/Q), the tiled vertex
    is unfolded (no lane group), and out_features matches the real last-axis
    extent."""
    out: list[Issue] = []
    for v in g.vertices:
        p = _neuron_fold(g, v)
        if not p:
            continue
        F, Q, steps = (p.get("out_features"), p.get("neurons_per_step_Q"),
                       p.get("neuron_steps"))
        if not (isinstance(F, int) and isinstance(Q, int) and 1 <= Q <= F):
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"neurons_per_step_Q={Q} outside [1, F={F}]"))
            continue
        want = math.ceil(F / Q)
        if steps != want:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"neuron_steps={steps} != ceil(F/Q)={want}"))
        if g.pmap[v].get(FOLD_NS, {}).get("fold_group") is not None:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             "neuron-folded op is also lane-folded (unsupported)"))
        shape = _op(g, v).get("shape") or []
        real = shape[-1] if shape else None
        if real != F:
            out.append(Issue(Severity.ERROR, f"vertex {v}",
                             f"out_features={F} != shape[-1]={real}"))
    return out


def neuron_fold_summary(g: HGraph) -> dict:
    """Per-vertex neuron-tiling view + a reuse proxy (spatial neurons vs
    physical PEs = sum F / sum Q over tiled vertices)."""
    tiled: dict[int, dict] = {}
    spatial = folded = 0
    for v in g.vertices:
        p = _neuron_fold(g, v)
        if not p:
            continue
        tiled[v] = {"F": p["out_features"], "Q": p["neurons_per_step_Q"],
                    "steps": p["neuron_steps"]}
        spatial += p["out_features"]
        folded += p["neurons_per_step_Q"]
    return {"num_tiled": len(tiled), "tiled": dict(sorted(tiled.items())),
            "neuron_reuse_ratio": (spatial / folded) if folded else 1.0}


# ---------- Op-IR registration ------------------------------------------------
# Folding is Op-IR's optimization: invocable as OP_IR.optimize("fold", g)
# (spatial baseline; parameterized folds call annotate_folds(g, factor=K)
# directly), with the fold analyses on the profile's analysis registry.

def _register_on_op_ir() -> None:
    """Register the fold rewrite + fold analyses on the Op-IR profile."""
    from ir.op import OP_IR
    OP_IR.rewrites.setdefault("fold", lambda g: annotate_folds(g, factor=1))
    OP_IR.analyses.setdefault("fold_summary", fold_summary)
    OP_IR.analyses.setdefault("compute_instances", compute_instances)
    OP_IR.analyses.setdefault("fold_latency_floor", fold_latency_floor)
    OP_IR.analyses.setdefault("neuron_fold_summary", neuron_fold_summary)


_register_on_op_ir()
