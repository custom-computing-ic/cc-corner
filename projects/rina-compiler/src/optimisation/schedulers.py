"""
Scheduling — Op-IR's optimization (like folding, not an IR).

Scheduling assigns each op a firing cycle. It operates on the tensor/lane
structure, which is explicit at Op-IR and gone at Arch-IR (already unrolled
to scalars) — so, exactly like folding, it is an **annotation on the Op-IR
graph itself**, not a separate isomorphic IR. ``annotate_schedule(g, ...)``
stamps ``{"time_slot": t}`` into the ``sched`` namespace of the SAME graph,
validated before returning; the former Sched-IR profile + Op->Sched lowering
(12 schema copies + an isomorphic-copy lowering whose preservations only
checked that the copy copied) are removed per the minimal-IRs principle.

Two algorithms:

- ``asap_schedule``    — As Soon As Possible. Unconstrained baseline; every
                         op fires in its earliest possible cycle. Schedule
                         length equals the dataflow depth.
- ``list_schedule``    — Resource-constrained list scheduling. Per-slot caps
                         per resource class force serialisation of contended
                         ops, trading area (fewer PEs) for latency.

Convention shared by both:
- ``Output`` shares its predecessor's slot (it's a wire, not a compute op).
- ``Const`` is at slot 0 (weights/inputs always available).
- Compute ops fire at ``1 + max(pred slot)`` (or later, under constraints).

Registered on the Op-IR profile: ``OP_IR.optimize("schedule", g)`` (ASAP) and
the analyses ``schedule_length`` / ``time_slot_histogram`` /
``resource_usage_per_slot`` / ``weight_reuse_under_folding``.
"""
from __future__ import annotations

from heterograph import HGraph

from ir.framework import Issue, Severity

# All schedule annotation data lives under this pmap namespace (alongside
# op_ir's OP_NS and fold_plan's FOLD_NS on the same graph).
SCHED_NS = "sched"

# Sentinel: caps that mean "unlimited".
_UNCAP = 10**9


# ---------- resource classes --------------------------------------------------

RESOURCE_CLASS: dict[str, str | None] = {
    "Const":     None,    # wire / ROM
    "Output":    None,    # graph-level marker
    "MatMul":    "mul",
    "ActMatMul": "mul",   # act x act — real multipliers, same bucket
    "Add":       "add",
    "Sub":       "add",
    "Mul":       "mul",
    "SumReduce": "add",
    "MaxReduce": "add",   # lowers to addsub+relu chains
    "ReLU":      "relu",
    "UnaryLUT":  "lut",   # table lookup (ROM/LUT6 cascade)
    "Quantize":  None,    # bit-select / wire
}


def resource_class(op_type: str | None) -> str | None:
    """Return the resource bucket an op_type competes in (or None if free)."""
    return RESOURCE_CLASS.get(op_type) if op_type else None


# ---------- topological order ------------------------------------------------

def _topo_order(g: HGraph) -> list[int]:
    """Standard DFS post-order topological sort."""
    visited = set()
    order: list[int] = []

    def dfs(v):
        """Recurse into unvisited successors, then append `v` (post-order)."""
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


def _op_type(g: HGraph, v: int) -> str | None:
    """The `_type` of vertex `v` (None if unannotated)."""
    return g.pmap[v].get("_type")


# ---------- ASAP -------------------------------------------------------------

def asap_schedule(g: HGraph) -> dict[int, int]:
    """As-Soon-As-Possible scheduling.

    Args:
        g: Op-IR graph (validated by the lowering before this is called).

    Returns:
        ``{vertex_id: time_slot}`` covering every vertex. Const and other
        no-pred vertices land at slot 0. Output shares its predecessor's
        slot. All other compute ops fire at ``1 + max(pred slot)``.
    """
    slot: dict[int, int] = {}
    for v in _topo_order(g):
        preds = list(g.in_vx(v))
        op = _op_type(g, v)
        if not preds:
            slot[v] = 0
        elif op == "Output":
            slot[v] = max(slot[u] for u in preds)
        else:
            slot[v] = 1 + max(slot[u] for u in preds)
    return slot


# ---------- list scheduling --------------------------------------------------

def list_schedule(g: HGraph,
                  caps: dict[str, int],
                  priority: str = "fifo") -> dict[int, int]:
    """Resource-constrained list scheduling.

    Iterates slot-by-slot. At each slot, every ready op whose resource class
    has remaining capacity is scheduled; the rest defer. Successors of
    scheduled ops join the ready set after their last predecessor fires.

    Args:
        g: Op-IR graph.
        caps: Per-resource-class capacity. Keys are 'mul', 'add', 'relu'
            (matching ``RESOURCE_CLASS`` above). Missing keys are
            treated as unlimited. A value of 0 is an error.
        priority: Ready-queue ordering. ``'fifo'`` is the default (vertex-id
            order); ``'longest_path'`` weights by distance to deepest sink
            (TODO — currently aliased to FIFO).

    Returns:
        ``{vertex_id: time_slot}`` covering every vertex.

    Raises:
        ValueError: if any cap is 0 for a class that has compute ops in g,
            because the schedule would never terminate.
        RuntimeError: if the algorithm detects deadlock at runtime (defensive
            check — should be unreachable given the cap-0 pre-check).
    """
    # Pre-check: any cap that's 0 for a class with ops present is fatal.
    present_classes = {resource_class(_op_type(g, v))
                       for v in g.vertices} - {None}
    for cls, cap in caps.items():
        if cap == 0 and cls in present_classes:
            raise ValueError(
                f"caps[{cls!r}] == 0 but graph has ops of that class — "
                f"schedule cannot make progress"
            )

    # Effective caps: missing entries are unlimited.
    def _cap(cls: str | None) -> int:
        """Effective cap for a resource class — unlimited if free or unset."""
        return _UNCAP if cls is None else caps.get(cls, _UNCAP)

    # Pending-pred counters used to detect when each vertex becomes ready.
    pending = {v: len(list(g.in_vx(v))) for v in g.vertices}
    scheduled: dict[int, int] = {}
    # Ready queue: vertices with zero pending preds, not yet scheduled.
    if priority not in ("fifo", "longest_path"):
        raise ValueError(f"unknown priority {priority!r}")
    ready = sorted([v for v, n in pending.items() if n == 0])

    slot = 0
    safety_bound = max(1, len(g.vertices)) * 10  # runaway backstop

    while ready or len(scheduled) < len(g.vertices):
        if slot > safety_bound:
            raise RuntimeError(
                f"scheduler runaway at slot={slot}; "
                f"{len(scheduled)}/{len(g.vertices)} scheduled, ready={ready}"
            )

        used: dict[str, int] = {}
        fits_this_slot: list[int] = []
        deferred: list[int] = []

        # Special handling: Output should share its predecessor's slot.
        # Scan ready for Output ops first — they have cls=None so they always
        # fit, but we set their slot directly to pred's slot rather than the
        # current slot counter (which may have advanced past it).
        non_output_ready = []
        for v in ready:
            if _op_type(g, v) == "Output":
                preds = list(g.in_vx(v))
                pred_slot = max((scheduled[u] for u in preds), default=0)
                scheduled[v] = pred_slot
                fits_this_slot.append(v)
            else:
                non_output_ready.append(v)

        # Schedule non-Output ready ops subject to caps.
        for v in non_output_ready:
            op = _op_type(g, v)
            cls = resource_class(op)
            cap = _cap(cls)
            n_used = used.get(cls, 0) if cls is not None else 0
            if cls is None or n_used < cap:
                scheduled[v] = slot
                if cls is not None:
                    used[cls] = n_used + 1
                fits_this_slot.append(v)
            else:
                deferred.append(v)

        if not fits_this_slot and deferred:
            # Should be unreachable because cap==0 was pre-checked and any
            # non-zero cap admits at least one op per slot. Defensive raise.
            raise RuntimeError(
                f"deadlock at slot {slot}: deferred={deferred} caps={caps}"
            )

        # Promote successors whose preds are all scheduled.
        newly_ready: list[int] = []
        for v in fits_this_slot:
            for u in g.out_vx(v):
                pending[u] -= 1
                if pending[u] == 0:
                    newly_ready.append(u)

        ready = sorted(set(deferred + newly_ready))
        slot += 1

    return scheduled


# ============================================================================
# Scheduling as Op-IR's optimization: annotate / validate / analyses
# (mirrors fold_plan's annotate_folds — no isomorphic-copy IR)
# ============================================================================

def validate_sched_annotation(g: HGraph) -> list[Issue]:
    """Validate the ``sched`` annotation on an Op-IR graph.

    What actually mattered from the former Sched-IR profile survives here:
      * coverage    — every vertex carries a non-negative integer time_slot
      * causality   — for every edge, the consumer fires strictly after its
                      producer (Output is a wire: same-slot is allowed)
    Structural rules (arity, acyclicity) are Op-IR's own validation and are
    NOT re-checked — they only existed on Sched-IR because the isomorphic
    copy had to be re-validated.
    """
    issues: list[Issue] = []
    for v in g.vertices:
        ts = g.pmap[v].get(SCHED_NS, {}).get("time_slot")
        if ts is None:
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                "missing time_slot annotation"))
        elif not isinstance(ts, int) or ts < 0:
            issues.append(Issue(Severity.ERROR, f"vertex {v}",
                                f"time_slot must be a non-negative int, got {ts!r}"))
    for s, t in g.edges:
        ts_s = g.pmap[s].get(SCHED_NS, {}).get("time_slot")
        ts_t = g.pmap[t].get(SCHED_NS, {}).get("time_slot")
        if ts_s is None or ts_t is None:
            continue
        if _op_type(g, t) == "Output":
            if ts_s > ts_t:
                issues.append(Issue(Severity.ERROR, f"edge ({s},{t})",
                                    f"Output slot must be >= pred slot: {ts_t} < {ts_s}"))
        elif ts_s >= ts_t:
            issues.append(Issue(Severity.ERROR, f"edge ({s},{t})",
                                f"time_slot[{s}]={ts_s} must be < time_slot[{t}]={ts_t}"))
    return issues


def annotate_schedule(g: HGraph, *, algorithm: str = "asap",
                      caps: dict[str, int] | None = None) -> HGraph:
    """Stamp a schedule into the ``sched`` namespace of the SAME Op-IR graph.

    ``algorithm``: ``"asap"`` (default) or ``"list"`` (requires ``caps``).
    Re-annotation is allowed (a fresh schedule replaces the previous one).
    Raises RuntimeError with the Issue list if the annotation fails
    validation — mirroring optimisation.plan.annotate_folds.
    """
    if algorithm == "asap":
        sched = asap_schedule(g)
    elif algorithm == "list":
        if caps is None:
            raise ValueError("algorithm='list' requires caps=")
        sched = list_schedule(g, caps)
    else:
        raise ValueError(f"unknown scheduling algorithm {algorithm!r}")
    missing = [v for v in g.vertices if v not in sched]
    if missing:
        raise RuntimeError(f"scheduler returned partial schedule; missing: {missing}")
    for v, ts in sched.items():
        slc = dict(g.pmap[v].get(SCHED_NS, {}))
        slc["time_slot"] = ts
        g.pmap[v][SCHED_NS] = slc
    issues = validate_sched_annotation(g)
    if issues:
        raise RuntimeError("schedule annotation invalid:\n" +
                           "\n".join(str(i) for i in issues))
    return g


# ---------- analyses (op fields from OP_NS, time_slot from SCHED_NS) --------

def _slot_of(g: HGraph, v: int) -> int | None:
    """The scheduled time_slot of vertex `v` from SCHED_NS (None if unset)."""
    return g.pmap[v].get(SCHED_NS, {}).get("time_slot")


def schedule_length(g: HGraph) -> dict:
    """Total cycle count: max(time_slot) + 1 (empty graph -> 0)."""
    slots = [ts for v in g.vertices if (ts := _slot_of(g, v)) is not None]
    return {
        "schedule_length": (max(slots) + 1) if slots else 0,
        "first_slot": min(slots) if slots else None,
        "last_slot":  max(slots) if slots else None,
    }


def time_slot_histogram(g: HGraph) -> dict:
    """Per-slot breakdown by op_type — what runs in each cycle."""
    hist: dict[int, dict[str, int]] = {}
    for v in g.vertices:
        ts, op = _slot_of(g, v), _op_type(g, v)
        if ts is None or op is None:
            continue
        slot = hist.setdefault(ts, {})
        slot[op] = slot.get(op, 0) + 1
    return {
        "by_slot": dict(sorted(hist.items())),
        "peak_ops_per_slot": max((sum(c.values()) for c in hist.values()), default=0),
    }


def resource_usage_per_slot(g: HGraph) -> dict:
    """Peak per-resource-class concurrency in each slot.

    Drives the throughput-area trade-off: lower peak = fewer PEs needed at
    that resource class, at the cost of (possibly) more cycles.
    """
    usage: dict[int, dict[str, int]] = {}
    for v in g.vertices:
        ts, op = _slot_of(g, v), _op_type(g, v)
        if ts is None or op is None:
            continue
        cls = resource_class(op)
        if cls is None:
            continue
        slot = usage.setdefault(ts, {})
        slot[cls] = slot.get(cls, 0) + 1
    peak_per_class: dict[str, int] = {}
    for slot_use in usage.values():
        for cls, n in slot_use.items():
            peak_per_class[cls] = max(peak_per_class.get(cls, 0), n)
    return {
        "by_slot": dict(sorted(usage.items())),
        "peak_per_class": peak_per_class,
    }


def weight_reuse_under_folding(g: HGraph) -> dict:
    """Estimate how often each Const(role='weight'|'bias') would be re-read
    under the current schedule (consumers spanning M distinct slots => M
    fetches on a single PE). Reported per-Const and averaged."""
    reuses: list[int] = []
    per_const: dict[int, int] = {}
    for v in g.vertices:
        op_slice = g.pmap[v]
        if op_slice.get("_type") != "Const" or op_slice.get("role") == "input":
            continue
        slots_used = {ts for cons in g.out_vx(v)
                      if (ts := _slot_of(g, cons)) is not None}
        per_const[v] = len(slots_used)
        reuses.append(len(slots_used))
    avg = (sum(reuses) / len(reuses)) if reuses else 0.0
    return {
        "per_const": per_const,
        "mean_reuse": avg,
        "max_reuse": max(reuses) if reuses else 0,
    }


# Scheduling is Op-IR's optimization: invocable as OP_IR.optimize("schedule", g)
def _register_on_op_ir() -> None:
    """Register scheduling as Op-IR's optimize('schedule') plus its analyses."""
    from ir.op import OP_IR
    OP_IR.rewrites.setdefault("schedule", lambda g: annotate_schedule(g))
    OP_IR.analyses.setdefault("schedule_length", schedule_length)
    OP_IR.analyses.setdefault("time_slot_histogram", time_slot_histogram)
    OP_IR.analyses.setdefault("resource_usage_per_slot", resource_usage_per_slot)
    OP_IR.analyses.setdefault("weight_reuse_under_folding", weight_reuse_under_folding)


_register_on_op_ir()
