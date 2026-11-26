"""Graph-driven region segmentation for the folded RTL emitter.

Consumes the FOLD-ANNOTATED Op-IR graph (folding is Op-IR's optimization —
`optimisation.plan.annotate_folds`) plus the extracted spec/kernels, and produces the
pass/region plan the folded assembler emits — with NO hardcoded layer names.
This replaces the hand-wired JEDI-specific assembly in `fold_network.py`.

Structure produced (`segment(...)` -> `NetworkPlan`):

  * `FoldPass` — one folded-reduce hardware pass: an alternating sequence of
    `LaneChain` (a fused run of per-lane layers -> one single-input Alkaid
    kernel) and `Interaction` (broadcast-add of the per-lane value with a
    global value), terminated by a reduction (sum-pool over the fold axis).
    A fold group with K reduction boundaries yields K passes; per-lane
    intermediates are NOT stored across passes, so a later pass REPLAYS its
    upstream lane layers from the network input (fan-out by replication —
    e.g. JEDI's emb0 is fused into the pass-2 emb0+emb1 chain kernel).
  * `GlobalChain` — a maximal run of unfolded layers, fed from a pass's
    reduction via a (lossless) requant. Its role is either `broadcast` (feeds
    a later pass's Interaction) or `output` (the network tail).

Edge quantizers are resolved generically by the extraction convention
`kernels[f"{consumer}__iqkif{j}"]` (j = producer's index in the consumer's
`inbound` list) — the same convention `graph_import.insert_edge_quantizers`
uses. All rounding happens inside the Alkaid kernels via these per-feature
quants; the glue stays lossless (the bit-exactness fix, generalized).

Env: a library imported by the `heterograph`-env folded-emit scripts
(`fold_network.py`, `fold_network_op.py`); it reads graphs, not hardware.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from heterograph import HGraph

from optimisation.plan import FOLD_NS, fold_summary
from ir.op import OP_IR
from ir.framework import stamp


# ---------- plan data model --------------------------------------------------

@dataclass
class LaneChain:
    """A fused run of per-lane layers -> one single-input Alkaid chain kernel."""
    layers: list[str]                      # forward order
    out_quant: tuple[str, int] | None      # (consumer layer, inbound j) edge quant
    in_quant: tuple[str, int] | None       # own input edge quant (wide port); None = network input


@dataclass
class Interaction:
    """Broadcast-add: per-lane operand (preceding LaneChain) + global operand."""
    add_layer: str
    global_chain: str                      # GlobalChain id supplying the broadcast
    lane_quant: tuple[str, int]            # (add_layer, j) for the lane operand
    global_quant: tuple[str, int]          # (add_layer, j) for the global operand


@dataclass
class FoldPass:
    """One folded-reduce pass: a lane step sequence ending at a reduction."""
    id: str
    group: int                             # fold group id
    N: int
    axis: int
    steps: list                            # [LaneChain, Interaction, LaneChain, ...]
    reduction: str                         # the sum-pool layer this pass reduces at


@dataclass
class GlobalChain:
    """A maximal run of unfolded layers fed from a pass reduction (broadcast/output)."""
    id: str
    layers: list[str]                      # forward order
    source_pass: str                       # FoldPass id whose reduction feeds this
    in_quant: tuple[str, int]              # (layers[0], j) input edge quant (wide port)
    role: str                              # 'broadcast' | 'output'
    out_quant: tuple[str, int] | None      # for 'broadcast': the interaction's global quant


@dataclass
class NetworkPlan:
    """The spec-level folded-emit plan: fold passes + global chains + out arity."""
    passes: list[FoldPass]                 # dependency order
    globals_: list[GlobalChain]
    out_features: int

    def describe(self) -> dict:
        """Compact, assertable summary (for tests + humans)."""
        return {
            "passes": [{
                "id": p.id, "group": p.group, "N": p.N,
                "steps": [(f"chain:{'+'.join(s.layers)}"
                           if isinstance(s, LaneChain)
                           else f"interact:{s.add_layer}<-{s.global_chain}")
                          for s in p.steps],
                "reduction": p.reduction,
            } for p in self.passes],
            "globals": [{
                "id": c.id, "layers": c.layers, "source": c.source_pass,
                "role": c.role,
            } for c in self.globals_],
            "out_features": self.out_features,
        }


# ---------- segmentation ------------------------------------------------------

def _op(g: HGraph, v: int) -> dict:
    """Op-IR property slice of vertex v."""
    return g.pmap[v]


def _fold(g: HGraph, v: int) -> dict:
    """Fold-annotation property slice of vertex v."""
    return g.pmap[v].get(FOLD_NS, {})


def segment(g: HGraph, name_of: dict, spec: dict, kernels: dict) -> NetworkPlan:
    """Segment a fold-annotated Op-IR graph into the folded-emit plan.

    Args:
        g: Op-IR graph annotated by `optimisation.plan.annotate_folds`.
        name_of: {nn vertex: layer name} from `build_nn_ir_from_graph` —
            composed with each op vertex's provenance to name its layer.
        spec/kernels: the extracted graph (for `inbound` edge-quant indexing
            and existence checks; weights are NOT read here).
    """
    nodes = {n["name"]: n for n in spec["nodes"]}
    layer_rank = {n["name"]: i for i, n in enumerate(spec["nodes"])}

    def layer_of(v: int) -> str | None:
        """Source layer name of op vertex v (via its provenance), or None."""
        return name_of.get(_op(g, v).get("provenance"))

    def quant_ref(consumer: str, producer: str) -> tuple[str, int] | None:
        """(consumer, j) if the trained edge quantizer exists, else None."""
        inbound = nodes[consumer].get("inbound", [])
        if producer not in inbound:
            return None
        j = inbound.index(producer)
        return (consumer, j) if f"{consumer}__iqkif{j}" in kernels else None

    summary = fold_summary(g)

    # ---- classify group members / reductions by vertex ----
    member_group = {v: _fold(g, v).get("fold_group") for v in g.vertices}

    def in_group(v: int, gid: int) -> bool:
        """True if vertex v is a member of fold group `gid`."""
        return member_group.get(v) == gid

    def lane_producers(v: int, gid: int) -> list[int]:
        """In-group, non-Const producers of v (the lane dataflow)."""
        return [u for u in g.in_vx(v)
                if in_group(u, gid) and _op(g, u).get("_type") != "Const"]

    def global_producer(v: int) -> int | None:
        """A non-Const producer OUTSIDE any fold group (a broadcast value)."""
        outs = [u for u in g.in_vx(v)
                if member_group.get(u) is None
                and _op(g, u).get("_type") != "Const"]
        return outs[0] if outs else None

    # ---- build passes: one per (group, reduction), topological order ----
    passes: list[FoldPass] = []
    # global src vertex -> every interaction it feeds (a replicated lane walk
    # revisits earlier interactions, so one source can feed several passes)
    globals_needed: dict[int, list[Interaction]] = {}

    for gid, info in summary["groups"].items():
        axis = info["axis"][0] if info["axis"] else 0
        # Reduction boundaries directly from the annotation: fold_summary's
        # `reductions` lists only NON-spatial ones (empty at P=N), but the
        # pass structure is fold-factor-independent.
        reductions = sorted(
            (v for v in g.vertices
             if _op(g, v).get("_type") == "SumReduce"
             and _fold(g, v).get("fold_group") == gid),
            key=lambda v: layer_rank.get(layer_of(v), 1 << 30))
        for k, red_v in enumerate(reductions):
            pass_id = f"pass{len(passes) + 1}"
            # Backward lane walk from the reduction's in-group producer to the
            # network input, splicing interactions, collecting layer names.
            steps_rev: list = []
            chain_layers_rev: list[str] = []
            cur = lane_producers(red_v, gid)
            assert len(cur) == 1, f"reduction {red_v}: expected one in-group producer"
            v = cur[0]
            # the chain feeding the reduction is quantized to the pool's edge
            pending_out_quant = quant_ref(layer_of(red_v), layer_of(v))
            while True:
                gv = global_producer(v)
                lps = lane_producers(v, gid)
                if gv is not None and _op(g, v).get("_type") == "Add" and lps:
                    # interaction: close the chain ABOVE it, splice the add
                    add_layer = layer_of(v)
                    lane_layer = layer_of(lps[0])
                    glob_layer = layer_of(gv)
                    if chain_layers_rev:
                        steps_rev.append(LaneChain(
                            layers=list(reversed(chain_layers_rev)),
                            out_quant=pending_out_quant,
                            # chain after an interaction reads the add output
                            # through its own first layer's edge quant (wide port)
                            in_quant=quant_ref(list(reversed(chain_layers_rev))[0], add_layer),
                        ))
                        chain_layers_rev = []
                    ia = Interaction(
                        add_layer=add_layer,
                        global_chain="?",           # resolved below
                        lane_quant=quant_ref(add_layer, lane_layer),
                        global_quant=quant_ref(add_layer, glob_layer),
                    )
                    steps_rev.append(ia)
                    globals_needed.setdefault(gv, []).append(ia)
                    pending_out_quant = ia.lane_quant
                    v = lps[0]
                    continue
                ln = layer_of(v)
                if ln is not None and (not chain_layers_rev or chain_layers_rev[-1] != ln):
                    chain_layers_rev.append(ln)
                if not lps:
                    break                            # reached the network input
                assert len(lps) == 1, f"vertex {v}: unexpected lane fan-in {lps}"
                v = lps[0]
            if chain_layers_rev:
                steps_rev.append(LaneChain(layers=list(reversed(chain_layers_rev)),
                                           out_quant=pending_out_quant,
                                           in_quant=None))
            passes.append(FoldPass(
                id=pass_id, group=gid, N=info["N"], axis=axis,
                steps=list(reversed(steps_rev)),
                reduction=layer_of(red_v),
            ))

    # ---- global chains: maximal runs of unfolded compute layers ----
    # An unfolded compute vertex belongs to a global run; runs are delimited by
    # pool sources (upstream) and by interaction consumers / Output (downstream).
    lane_layers = {l for p in passes for s in p.steps
                   if isinstance(s, LaneChain) for l in s.layers}
    pool_layers = {p.reduction: p.id for p in passes}
    globals_: list[GlobalChain] = []

    visited: set[str] = set()
    for n in spec["nodes"]:
        nm = n["name"]
        if n["op"] not in ("dense", "embedding") or nm in lane_layers or nm in visited:
            continue
        # start of a run? its producer must NOT be an unfolded dense/embedding
        prod = n["inbound"][0] if n.get("inbound") else None
        if prod and nodes.get(prod, {}).get("op") in ("dense", "embedding") \
                and prod not in lane_layers:
            continue                                  # middle of a run
        run = [nm]
        visited.add(nm)
        # extend forward while the sole consumer is another unfolded dense
        while True:
            consumers = [c["name"] for c in spec["nodes"]
                         if run[-1] in c.get("inbound", [])]
            if (len(consumers) == 1
                    and nodes[consumers[0]]["op"] in ("dense", "embedding")
                    and consumers[0] not in lane_layers):
                run.append(consumers[0])
                visited.add(consumers[0])
            else:
                break
        src_pool = prod
        assert src_pool in pool_layers, \
            f"global chain {run}: source {src_pool!r} is not a pass reduction"
        # role: does the run's last layer feed interaction(s)? (a replicated
        # walk means one global chain can feed the same add in several passes)
        gc_id = f"g{len(globals_)}"
        role, out_q = "output", None
        for gv, ias in globals_needed.items():
            if layer_of(gv) == run[-1]:
                for ia in ias:
                    role, out_q = "broadcast", ia.global_quant
                    ia.global_chain = gc_id
        globals_.append(GlobalChain(
            id=gc_id, layers=run, source_pass=pool_layers[src_pool],
            in_quant=quant_ref(run[0], src_pool), role=role, out_quant=out_q,
        ))

    unresolved = [ia for p in passes for s in p.steps
                  if isinstance(s, Interaction) and (ia := s).global_chain == "?"]
    assert not unresolved, f"interactions with unresolved global source: {unresolved}"

    out_features = nodes[spec["nodes"][-1]["name"]].get("out",
                    spec["nodes"][-1]["out_shape"][-1])
    return NetworkPlan(passes=passes, globals_=globals_, out_features=out_features)


# ============================================================================
# Op-IR-NATIVE segmentation (Phase 3 foundation: no spec, no layer names)
# ============================================================================
#
# For graphs built directly at Op-IR (the transformer bench), regions must be
# derived from the graph + fold annotation alone. Two new region kinds appear
# beyond the spec-level vocabulary:
#
#   * a fold-group segment can end at an ALL-CONSUME boundary (an out-of-group
#     consumer that mixes lanes — attention's ActMatMul), not only at a
#     reduction: the segment's N per-lane outputs must all be materialised
#     (fold_emit.emit_folded_region holding registers), kind="collect".
#   * an UNFOLDED BLOCK (the attention core: ActMatMul + softmax LUT chain)
#     sits between folded segments and is emitted as one combinational kernel.
#
# `segment_op` returns this structural plan. The RTL emit for these kinds is
# the remaining Phase-3 work (packed single-input lane kernels need an Op-IR
# Slice view to address {q|K|V}-style packed operands).

@dataclass
class OpSegment:
    """A weakly-connected slice of one fold group (per-lane compute)."""
    id: str
    group: int
    N: int
    vertices: list[int]                    # topo order
    kind: str                              # 'reduce' | 'collect'
    boundary: int | None                   # SumReduce vertex (reduce) or None
    consumers: list[int]                   # out-of-group consumers (collect)


@dataclass
class UnfoldedBlock:
    """A maximal connected block of unfolded compute vertices."""
    id: str
    vertices: list[int]                    # topo order
    feeds: list[str]                       # segment/block ids consuming it


@dataclass
class OpPlan:
    """The Op-IR-native region plan: fold segments + unfolded blocks."""
    segments: list[OpSegment]
    blocks: list[UnfoldedBlock]

    def describe(self, g: HGraph) -> dict:
        """Compact, assertable summary of the segments + blocks (for tests + humans)."""
        def tag(v):
            """Label a vertex as 'op_type:id'."""
            return f"{_op(g, v).get('_type')}:{v}"
        return {
            "segments": [{
                "id": s.id, "group": s.group, "N": s.N, "kind": s.kind,
                "ops": [tag(v) for v in s.vertices],
                "boundary": tag(s.boundary) if s.boundary is not None else None,
            } for s in self.segments],
            "blocks": [{
                "id": b.id, "ops": [tag(v) for v in b.vertices],
                "feeds": b.feeds,
            } for b in self.blocks],
        }


def segment_op(g: HGraph) -> OpPlan:
    """Op-IR-native segmentation from the fold annotation alone.

    Fold groups are split into weakly-connected segments; each segment is
    classified 'reduce' (ends at the group's SumReduce boundary) or 'collect'
    (its outputs cross to out-of-group consumers — an all-consume boundary).
    Unfolded compute vertices form UnfoldedBlocks (connected components).
    """
    topo = list(g.topo_sort()) if hasattr(g, "topo_sort") else sorted(g.vertices)
    rank = {v: i for i, v in enumerate(topo)}

    def is_compute(v):
        """True if v is a compute vertex (not a Const/Output/Gather).

        Gather is excluded: it carries no arithmetic (its Op->Arch lowering is
        scalar aliasing), so a Gather alone in an UnfoldedBlock would carve
        into an EMPTY Alkaid kernel. The folded emitter renders every Gather
        as a permuted wire bus between regions instead.
        """
        return _op(g, v).get("_type") not in ("Const", "Output", "Gather")

    member_group = {v: _fold(g, v).get("fold_group") for v in g.vertices}
    # A vertex whose per-element quantizer rows (elem_kif) DIFFER across lanes
    # cannot fold onto shared lanes: the per-lane carve keeps a single lane's
    # row for the shared kernel, silently mis-quantizing every other lane
    # (JEDI's learned per-particle input quantizer, bug #3 of the oracle
    # debugging). Keep such vertices unrolled — they fall through to the
    # UnfoldedBlock pass below (spatial, per-lane exact).
    for v in g.vertices:
        if member_group.get(v) is None:
            continue
        ek = _op(g, v).get("elem_kif")
        shape = _op(g, v).get("shape") or [1]
        n = _fold(g, v).get("parallelism_N", 1)
        if not ek or n <= 1 or not shape or shape[0] != n or len(ek) % n:
            continue
        n_lane = len(ek) // n
        row0 = ek[:n_lane]
        if any(ek[k * n_lane:(k + 1) * n_lane] != row0 for k in range(1, n)):
            member_group[v] = None
    groups: dict[int, list[int]] = {}
    for v in g.vertices:
        gid = member_group.get(v)
        if gid is not None:
            groups.setdefault(gid, []).append(v)

    segments: list[OpSegment] = []
    seg_of_vertex: dict[int, str] = {}
    for gid, members in sorted(groups.items()):
        mset = set(members)
        # Segment terminators are reduction BOUNDARIES only (fold-axis
        # reductions, marked by reduce_mode). Member reductions — feature-axis
        # smax/ssum, which keep the lane axis and carry no reduce_mode — are
        # ordinary per-lane compute and stay inside their segment.
        reductions = {v for v in members
                      if _op(g, v).get("_type") == "SumReduce"
                      and _fold(g, v).get("reduce_mode") is not None}
        # union-find over in-group edges, EXCLUDING boundary reductions as
        # connectors (a boundary terminates its segment)
        parent = {v: v for v in members}

        def find(a):
            """Union-find root of a (path-compressing)."""
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for s, t in g.edges:
            if s in mset and t in mset and s not in reductions and t not in reductions:
                ra, rb = find(s), find(t)
                if ra != rb:
                    parent[ra] = rb
        comp: dict[int, list[int]] = {}
        for v in members:
            if v in reductions:
                continue
            comp.setdefault(find(v), []).append(v)
        for i, (root, vs) in enumerate(sorted(comp.items(),
                                              key=lambda kv: min(rank[x] for x in kv[1]))):
            vs = sorted(vs, key=rank.get)
            # reduce if some member feeds one of the group's reductions
            red = next((t for s, t in g.edges if s in vs and t in reductions), None)
            out_consumers = sorted({t for s, t in g.edges
                                    if s in vs and t not in mset
                                    and is_compute(t)}, key=rank.get)
            seg = OpSegment(
                id=f"g{gid}s{i}", group=gid,
                N=_fold(g, vs[0]).get("parallelism_N", 1),
                vertices=vs,
                kind="reduce" if red is not None else "collect",
                boundary=red, consumers=out_consumers)
            segments.append(seg)
            for v in vs:
                seg_of_vertex[v] = seg.id

    # unfolded blocks: connected components of ungrouped compute vertices
    unfolded = [v for v in g.vertices
                if member_group.get(v) is None and is_compute(v)]
    uset = set(unfolded)
    parent = {v: v for v in unfolded}

    def ufind(a):
        """Union-find root of a (path-compressing)."""
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s, t in g.edges:
        if s in uset and t in uset:
            ra, rb = ufind(s), ufind(t)
            if ra != rb:
                parent[ra] = rb
    bcomp: dict[int, list[int]] = {}
    for v in unfolded:
        bcomp.setdefault(ufind(v), []).append(v)
    blocks: list[UnfoldedBlock] = []
    for i, (root, vs) in enumerate(sorted(bcomp.items(),
                                          key=lambda kv: min(rank[x] for x in kv[1]))):
        vs = sorted(vs, key=rank.get)
        feeds = sorted({seg_of_vertex[t] for s, t in g.edges
                        if s in vs and t in seg_of_vertex})
        blocks.append(UnfoldedBlock(id=f"u{i}", vertices=vs, feeds=feeds))
    return OpPlan(segments=segments, blocks=blocks)


# ============================================================================
# The carve: segment -> standalone Op-IR kernel graph (Phase 3, increment 2)
# ============================================================================
#
# A fold segment becomes a per-lane PE kernel by carving it out of its parent
# graph into a STANDALONE Op-IR graph: cut edges become Const(role="input") /
# Output vertices, outside weight/bias Consts are copied in, and (per_lane)
# the lane axis is dropped from every member shape. From there the kernel goes
# through the NORMAL pipeline — LOWER_OP_TO_ARCH -> Arch-IR -> Alkaid's
# emitter — exactly like the name-built kernels of the extraction path.
#
# Verification philosophy (mirrors fold-invariance): carve the segment TWICE —
# per_lane=False (all N lanes, shapes kept) and per_lane=True (single lane) —
# lower both through the same Op->Arch lowering, and check evaluate_arch of
# the N-lane subgraph row-wise against N evaluations of the single-lane
# kernel. Lowering/interpreter semantics cancel; the check isolates the
# carve's lane slicing.

@dataclass
class CarvedKernel:
    """A segment carved into a standalone Op-IR kernel graph + its I/O manifests."""
    graph: HGraph
    inputs: list[dict]                     # [{source, shape, size}] in buf order
    outputs: list[dict]                    # [{source, shape, size}] in emit order
    per_lane: bool


def carve_segment(g: HGraph, seg: OpSegment, *, per_lane: bool,
                  input_qint_override: dict | None = None,
                  input_iv_override: dict | None = None) -> CarvedKernel:
    """Carve `seg` out of `g` into a standalone Op-IR kernel graph.

    `input_qint_override`: {source vertex: qint} — declare an in-cut's input
    Const at this qint instead of the producer vertex's declared one. The
    assembly passes each producer's EMITTED envelope here so consumer port
    widths match the producer bus by construction (a consumer declared
    narrower than what the producer can emit would silently clip)."""
    members = set(seg.vertices)
    N = seg.N
    rank = {v: i for i, v in enumerate(sorted(g.vertices))}

    def lane_shape(shape: list[int]) -> list[int]:
        """Drop the leading lane axis (N) when carving per-lane; else pass through."""
        if not per_lane:
            return list(shape)
        assert shape and shape[0] == N, f"member shape {shape} lacks lane axis N={N}"
        return list(shape[1:]) or [1]

    def has_lane_axis(shape: list[int]) -> bool:
        """True if `shape` carries the lane axis N as its leading (>1-D) dim."""
        return bool(shape) and len(shape) > 1 and shape[0] == N

    h = HGraph()
    new_id: dict[int, int] = {}

    def add(props: dict) -> int:
        """Add a vertex with `props` to the carved graph; return its id."""
        v = h.add_vx()
        h.pmap[v] = props
        return v

    # ---- 1. in-cuts (deterministic order) -> Const(role="input") -----------
    in_cuts: list[int] = []
    for s, t in sorted(g.edges, key=lambda e: (rank[e[0]], rank[e[1]])):
        if t in members and s not in members:
            if _op(g, s).get("_type") == "Const" and _op(g, s).get("role") in ("weight", "bias"):
                continue                    # weights/biases are copied, not fed
            if s not in in_cuts:
                in_cuts.append(s)
    inputs = []
    for s in in_cuts:
        sp = _op(g, s)
        shp = list(sp.get("shape") or [1])
        if per_lane and has_lane_axis(shp):
            shp = list(shp[1:]) or [1]      # lane slice of a lane-carrying feeder
        # a feeder without the lane axis (a broadcast/global value) keeps shape
        q_in = (input_qint_override or {}).get(s, sp.get("qint"))
        props = {"_type": "Const", "shape": shp, "role": "input",
                 "qint": q_in}
        iv = (input_iv_override or {}).get(s)
        if iv is not None:
            props["elem_iv"] = [list(map(float, e)) for e in iv]
        new_id[s] = add(props)
        inputs.append({"source": s, "shape": shp,
                       "size": int(np.prod(shp))})

    # ---- 2. members (+ their weight/bias Consts) ----------------------------
    for v in sorted(members, key=rank.get):
        # copy outside weight/bias Consts feeding this member
        for u in g.in_vx(v):
            if u in members or u in new_id:
                continue
            up = _op(g, u)
            if up.get("_type") == "Const" and up.get("role") in ("weight", "bias"):
                # weights/biases are lane-free by definition (fold_plan: Consts
                # never fold) — copied verbatim, shared across lanes. NB their
                # first dim may coincidentally equal N (embed W [F,D] with F=N).
                new_id[u] = add(dict(up))
        p = dict(_op(g, v))
        p["shape"] = lane_shape(list(p.get("shape") or [1]))
        if per_lane and p.get("_type") in ("SumReduce", "MaxReduce"):
            assert p.get("axis", 0) > 0, \
                f"member reduction {v} reduces the lane axis — not carvable"
            p["axis"] = p["axis"] - 1
        if per_lane and p.get("elem_kif") is not None:
            n_lane = int(np.prod(p["shape"]))
            if len(p["elem_kif"]) == N * n_lane:
                # keeping one lane's row is only sound if every lane's row is
                # identical — otherwise the shared kernel mis-quantizes all
                # other lanes (the planner keeps such vertices unrolled)
                row0 = p["elem_kif"][:n_lane]
                assert all(p["elem_kif"][k * n_lane:(k + 1) * n_lane] == row0
                           for k in range(1, N)), \
                    (f"vertex {v}: elem_kif differs across lanes — not foldable "
                     f"onto shared lanes; segment_op should have kept it unrolled")
                p["elem_kif"] = row0   # lane row (verified lane-uniform)
        new_id[v] = add(p)

    # ---- 3. edges (with port annotations) ----------------------------------
    for s, t in g.edges:
        if t in members and s in new_id:
            h.add_edge(new_id[s], new_id[t])
            try:
                ann = g.pmap[(s, t)]
            except Exception:
                ann = None
            if ann:
                h.pmap[(new_id[s], new_id[t])] = dict(ann)

    # ---- 4. out-cuts -> Output ----------------------------------------------
    outputs = []
    for v in sorted(members, key=rank.get):
        outside = [t for s, t in g.edges if s == v and t not in members
                   and _op(g, t).get("_type") != "Const"]
        if not outside:
            continue
        p = _op(g, v)
        shp = lane_shape(list(p.get("shape") or [1]))
        o = add({"_type": "Output", "shape": shp, "qint": p.get("qint")})
        h.add_edge(new_id[v], o)
        outputs.append({"source": v, "shape": shp, "size": int(np.prod(shp))})

    assert inputs, f"segment {seg.id}: no inputs after carve"
    assert outputs, f"segment {seg.id}: no outputs after carve"
    stamp(h, OP_IR)
    return CarvedKernel(graph=h, inputs=inputs, outputs=outputs, per_lane=per_lane)


# ============================================================================
# Acyclic region plan: split segments at unfolded-block cuts (increment 3)
# ============================================================================
#
# A fold segment can both FEED an unfolded block and CONSUME its result — the
# transformer's residual group wraps around the attention core (embed/q/k/v
# feed scores/ctx; o/res1/ffn consume ctx; the residual edge h0->res1 ties
# them into one weakly-connected segment). At region granularity that is a
# cycle (segment -> block -> segment), which no hardware schedule can realise
# with one folded pass over the segment. `split_segments_at_blocks` restores
# a DAG generically: for every segment S and block B with S->B and B->S
# edges, S splits at the cut — members with a path INTO B stay in the "pre"
# sub-segment, members reachable FROM B form the "post" sub-segment. Values
# crossing the cut inside S (the residual h0) become ordinary out-cuts of
# "pre" (collected in holding registers) and in-cuts of "post" — the carve
# already handles them like any other cut edge.

def split_segments_at_blocks(g: HGraph, plan: OpPlan) -> OpPlan:
    """Return an equivalent OpPlan whose region dependency graph is acyclic."""
    # forward reachability over the whole graph, restricted queries later
    succ: dict[int, set[int]] = {v: set(g.out_vx(v)) for v in g.vertices}

    # fold-axis reduction boundaries (same predicate segment_op uses): a split
    # half is a 'reduce' region if it feeds ANY of these, not only the parent
    # segment's originally-recorded boundary.
    reductions = {v for v in g.vertices
                  if _op(g, v).get("_type") == "SumReduce"
                  and _fold(g, v).get("reduce_mode") is not None}

    def reachable_from(sources: set[int]) -> set[int]:
        """Set of vertices forward-reachable from `sources` (inclusive)."""
        seen, stack = set(sources), list(sources)
        while stack:
            v = stack.pop()
            for u in succ.get(v, ()):
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        return seen

    out_segments: list[OpSegment] = []
    for seg in plan.segments:
        members = set(seg.vertices)
        # blocks on a REGION-LEVEL cycle through this segment: reachable from
        # the segment (vertex-level, through any intermediate regions — the
        # Linformer's cycle runs g0 -> scores -> softmax -> ctx -> g0, so a
        # pairwise segment<->block test misses it) AND reaching back into it
        reach_from_seg = reachable_from(members)
        cyclic_blocks: set[int] = set()
        for b in plan.blocks:
            bset = set(b.vertices)
            if not (bset & reach_from_seg):
                continue
            if reachable_from(bset) & members:
                cyclic_blocks.update(bset)
        if not cyclic_blocks:
            out_segments.append(seg)
            continue
        downstream = reachable_from(cyclic_blocks)
        post = [v for v in seg.vertices if v in downstream]
        pre = [v for v in seg.vertices if v not in downstream]
        assert pre and post, f"{seg.id}: cut produced an empty side"
        rank = {v: i for i, v in enumerate(seg.vertices)}
        for suffix, verts in (("a", pre), ("b", post)):
            verts = sorted(verts, key=rank.get)
            # generic per-half boundary: the fold-axis reduction this half
            # feeds (if any). A segment straddling two pools (JEDI's aggregate
            # branch -> pool-1, main stream -> pool-2) keeps BOTH boundaries
            # across the split instead of orphaning the second reduce.
            red = next((t for s, t in g.edges
                        if s in set(verts) and t in reductions), None)
            out_consumers = sorted({t for s, t in g.edges
                                    if s in set(verts) and t not in set(verts)
                                    and _op(g, t).get("_type") not in ("Const", "Output")})
            out_segments.append(OpSegment(
                id=f"{seg.id}{suffix}", group=seg.group, N=seg.N,
                vertices=verts,
                kind="reduce" if red is not None else "collect",
                boundary=red, consumers=out_consumers))
    return OpPlan(segments=out_segments, blocks=plan.blocks)


def split_dual_mode_segments(g: HGraph, plan: OpPlan) -> OpPlan:
    """Split a reduce segment that ALSO has per-lane (collect) consumers so that
    every emitted region is single-mode (reduce XOR collect).

    A fan-out producer (e.g. JEDI's emb0) can feed both a fold-axis reduction
    (the aggregate pool) AND a per-lane downstream (the main stream). Its kernel
    would then emit two outputs — one reduced, one collected — which the
    single-mode emitter cannot wire. We cut at the fan-out point: the shared
    prefix that both branches depend on becomes its OWN collect region, and the
    reduce and collect suffixes each consume it (clean SSA, no vertex
    duplication). Segments that are pure-reduce or pure-collect pass through
    unchanged, so the transformer path (no dual-mode segments) is unaffected.

    Args:
        g: the fold-annotated Op-IR graph.
        plan: the region plan (post split_segments_at_blocks).

    Returns:
        An OpPlan whose reduce segments have no per-lane consumers.
    """
    def back_reach(targets: set[int], members: set[int]) -> set[int]:
        """In-segment predecessors of `targets` (inclusive)."""
        seen, stack = set(), list(targets)
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            for u in g.in_vx(v):
                if u in members and u not in seen:
                    stack.append(u)
        return seen

    out: list[OpSegment] = []
    for seg in plan.segments:
        collect_cons = [c for c in seg.consumers if c != seg.boundary]
        if seg.boundary is None or not collect_cons:
            out.append(seg)
            continue
        mset = set(seg.vertices)
        rank = {v: i for i, v in enumerate(seg.vertices)}
        bfeed = {s for s, t in g.edges if t == seg.boundary and s in mset}
        cfeed = {s for s, t in g.edges if t in collect_cons and s in mset}
        red_path = back_reach(bfeed, mset)
        col_path = back_reach(cfeed, mset)
        shared = red_path & col_path
        red_only = red_path - shared
        col_only = col_path - shared

        def mk(vids, kind, boundary, cons, suffix):
            """Build one single-mode OpSegment from a vertex subset."""
            outc = sorted({t for s, t in g.edges
                           if s in vids and t not in vids}) if cons is None else cons
            return OpSegment(id=f"{seg.id}{suffix}", group=seg.group, N=seg.N,
                             vertices=sorted(vids, key=rank.get), kind=kind,
                             boundary=boundary, consumers=outc)

        if shared and red_only and col_only:
            # clean 3-way: shared prefix (collect) -> reduce suffix + collect suffix
            out.append(mk(shared, "collect", None, None, "s"))
            out.append(mk(red_only, "reduce", seg.boundary, [seg.boundary], "r"))
            out.append(mk(col_only, "collect", None, collect_cons, "c"))
        else:
            # degenerate (no shared fan-out, or a branch is empty): 2-way by path
            out.append(mk(red_path, "reduce", seg.boundary, [seg.boundary], "r"))
            out.append(mk(col_path, "collect", None, collect_cons, "c"))
    return OpPlan(segments=out, blocks=plan.blocks)
