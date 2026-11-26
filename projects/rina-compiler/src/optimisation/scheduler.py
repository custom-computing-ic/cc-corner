"""
Cycle-model scheduler for the folded Op-IR graph.

Stage 2 of the folding mission. The fold annotation (`optimisation.plan.annotate_folds`
— folding is Op-IR's optimization, not an IR) records *how much* each region is
folded (N/P/T); this module turns that policy into **cycle-accurate latency**
by expanding folded vertices into temporal tasks and scheduling them under
resource + dependency constraints. Together with the fold area analyses
(physical kernels ∝ P), it closes the area–latency trade-off: more folding
means fewer lanes (less area) but more temporal steps (more latency).

Ported from STAIR (Vitta, MEng 2026): the token-based earliest-start list
scheduler (`scheduling/scheduler.py`) and temporal task expansion
(`scheduling/expand.py`, `task_ir.py`). Two adaptations:

  1. **Consumes the validated fold annotation** on the Op-IR graph, not
     STAIR's property dicts. The N/P/T policy and reduce_mode come from
     `annotate_folds` (which raises on an invalid policy).
  2. **Latency/II come from a pluggable cost model.** Real per-op latency needs
     the Alkaid backend (Stage 4); until then `default_cost` is an explicit,
     documented proxy — exactly as STAIR uses an analytic proxy for the ops
     da4ml doesn't trace. Swap it out by passing `cost=`.

This is a *separate* scheduler from `schedulers.py` (the Op-IR capacity-cap,
unit-latency list scheduler). That one caps ops-per-cycle per resource class;
this one models per-resource initiation interval + latency and the temporal
reuse folding introduces. They are two scheduling models; this is the
folding-aware, cycle-accurate one.

Token model (STAIR's, in fold-annotation terms):
  - A folded vertex with T steps emits one task per step, all bound to the same
    physical resource ``r{v}`` (its P-lane kernel); the resource's II serialises
    the T reuses.
  - An edge inside a fold group is **lane-wise**: task (v, step) consumes the
    producer's matching step. An edge crossing a fold boundary is **all-consume**:
    the consumer waits for every step of the producer (synchronisation).
  - A temporalised reduction (temporal_accumulate / hybrid) becomes a serial
    accumulator chain of T tasks — the reduction-boundary latency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from heterograph import HGraph

from optimisation.plan import FOLD_NS


# ---------- cost model (pluggable proxy; real numbers arrive with Alkaid) ---

# Proxy per-op pipeline latency in cycles. II=1 (fully pipelined) for compute.
_PROXY_LATENCY = {
    "MatMul": 3,
    "ActMatMul": 3,   # act x act product + adder tree, same order as MatMul
    "Add": 1,
    "Sub": 1,
    "Mul": 1,
    "ReLU": 1,
    "UnaryLUT": 1,    # combinational ROM lookup
    "Quantize": 0,    # bit-select / wire
    "SumReduce": 1,   # per-step accumulator add; spatial tree handled separately
    "MaxReduce": 1,   # pairwise-max tree; proxy like SumReduce's per-step cost
    "Const": 0,
    "Output": 0,
}


def default_cost(op_slice: dict) -> tuple[int, int]:
    """Return (latency_cycles, initiation_interval) for a merged op+fold slice.

    A documented placeholder. Replace via ``cost=`` (e.g. an Alkaid-backed
    model) once real per-kernel latencies are available.
    """
    return _PROXY_LATENCY.get(op_slice.get("_type"), 1), 1


# ---------- task + schedule records -----------------------------------------

@dataclass(frozen=True)
class Task:
    task_id: str
    source_vertex: int
    step: int
    resource_id: str
    input_tokens: tuple[str, ...]
    output_tokens: tuple[str, ...]
    latency: int
    ii: int
    kind: str = "compute"   # "compute" | "temporal_accumulator" | "wire"


@dataclass(frozen=True)
class ScheduledTask:
    task: Task
    start: int
    end: int


@dataclass
class FoldSchedule:
    tasks: dict[str, ScheduledTask]
    ii_proxy: int   # design initiation interval ~ max temporal reuse (max T)

    @property
    def length(self) -> int:
        """Total schedule latency in cycles (max task end)."""
        return max((s.end for s in self.tasks.values()), default=0)

    def metrics(self) -> dict:
        """Schedule summary — length, task count, II proxy, throughput proxy."""
        return {
            "schedule_length": self.length,
            "num_tasks": len(self.tasks),
            "initiation_interval_proxy": self.ii_proxy,
            "throughput_proxy": (1.0 / self.ii_proxy) if self.ii_proxy else 1.0,
        }


# ---------- task-graph construction -----------------------------------------

def _fold(g: HGraph, v: int) -> dict:
    """Merged op + fold view of a vertex on the annotated Op-IR graph.

    Folding is an annotation on the Op-IR graph itself (`fold_plan.FOLD_NS`),
    so op fields (op_type, shape, axis, ...) live in the ``op`` slice and the
    N/P/T policy in the ``fold`` slice; this scheduler reads both.
    """
    return {**g.pmap[v], **g.pmap[v].get(FOLD_NS, {})}


def _same_group(g: HGraph, u: int, v: int) -> bool:
    """True if u and v share a fold group — i.e. a lane-wise edge."""
    gu = _fold(g, u).get("fold_group")
    gv = _fold(g, v).get("fold_group")
    return gu is not None and gu == gv


def _tok(u: int, step: int) -> str:
    """Token id for vertex u's output at temporal step."""
    return f"t{u}:{step}"


def build_tasks(g: HGraph, cost=default_cost) -> list[Task]:
    """Expand a fold-annotated Op-IR graph into temporal tasks with token deps."""
    steps = {v: _fold(g, v).get("temporal_steps_T", 1) for v in g.vertices}
    tasks: list[Task] = []

    def _consumer_inputs(v: int, step: int) -> list[str]:
        """Input tokens for task (v, step): lane-wise within a group,
        all-consume across a fold boundary."""
        ins: list[str] = []
        for u in g.in_vx(v):
            if _same_group(g, u, v):
                ins.append(_tok(u, step))
            else:
                ins.extend(_tok(u, s) for s in range(steps[u]))
        return ins

    for v in g.vertices:
        fs = _fold(g, v)
        op = fs.get("_type")
        T = steps[v]
        base_lat, ii = cost(fs)

        temporalised = (op == "SumReduce"
                        and fs.get("reduce_mode", "spatial") != "spatial"
                        and T > 1)

        if temporalised:
            # Serial accumulator chain: step k adds the k-th partial to the
            # running sum. Latency of the reduction boundary is ~T cycles.
            for step in range(T):
                ins = []
                for u in g.in_vx(v):
                    ins.append(_tok(u, step))   # matching partial (same group)
                if step > 0:
                    ins.append(_tok(v, step - 1))   # running accumulator
                tasks.append(Task(
                    task_id=f"{v}#{step}", source_vertex=v, step=step,
                    resource_id=f"r{v}", input_tokens=tuple(ins),
                    output_tokens=(_tok(v, step),), latency=1, ii=1,
                    kind="temporal_accumulator"))
            continue

        # Spatial reduction latency ~ log2(N) tree depth; other ops use proxy.
        lat = base_lat
        if op == "SumReduce":
            N = fs.get("parallelism_N", 1)
            lat = max(1, math.ceil(math.log2(N))) if N > 1 else 1
        kind = "wire" if op in ("Const", "Output") else "compute"

        for step in range(T):
            tasks.append(Task(
                task_id=f"{v}#{step}", source_vertex=v, step=step,
                resource_id=f"r{v}", input_tokens=tuple(_consumer_inputs(v, step)),
                output_tokens=(_tok(v, step),), latency=lat, ii=ii, kind=kind))

    return tasks


# ---------- scheduler (STAIR's earliest-start token list scheduler) ---------

def schedule(g: HGraph, cost=default_cost) -> FoldSchedule:
    """Schedule a fold-annotated Op-IR graph into a cycle-accurate FoldSchedule.

    Each task starts at the later of (its inputs ready, its resource free); a
    resource frees for its next task ``ii`` cycles after the previous one
    started, so the T reuses of a folded vertex are serialised at interval II.
    """
    tasks = build_tasks(g, cost)
    by_id = {t.task_id: t for t in tasks}

    # Topological order by token readiness (empty-input tasks are the roots).
    ready_tokens: set[str] = set()
    remaining = dict(by_id)
    order: list[Task] = []
    while remaining:
        cand = next((t for t in remaining.values()
                     if set(t.input_tokens) <= ready_tokens), None)
        if cand is None:
            missing = {tok for t in remaining.values()
                       for tok in t.input_tokens} - ready_tokens
            raise ValueError(f"unresolved or cyclic token dependencies: {sorted(missing)}")
        order.append(cand)
        ready_tokens.update(cand.output_tokens)
        del remaining[cand.task_id]

    token_ready: dict[str, int] = {}
    resource_next: dict[str, int] = {}
    scheduled: dict[str, ScheduledTask] = {}
    for t in order:
        input_ready = max((token_ready[tok] for tok in t.input_tokens), default=0)
        resource_ready = resource_next.get(t.resource_id, 0)
        start = max(input_ready, resource_ready)
        end = start + t.latency
        resource_next[t.resource_id] = start + t.ii
        for tok in t.output_tokens:
            token_ready[tok] = end
        scheduled[t.task_id] = ScheduledTask(t, start, end)

    ii_proxy = max((_fold(g, v).get("temporal_steps_T", 1) for v in g.vertices),
                   default=1)
    return FoldSchedule(scheduled, ii_proxy=ii_proxy)
