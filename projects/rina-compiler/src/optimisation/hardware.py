"""
Hardware-realisation metadata for a folded, scheduled design (Stage 5).

The "Hardware IR" of Wayne's target stack: resource binding, value live ranges,
storage/register requirements, and multiplexing — the metadata that turns a
schedule into a bindable circuit. Derived from the fold annotation on the
Op-IR graph (Stage 1; folding is Op-IR's optimization, not an IR) + the cycle
schedule (Stage 2); like the schedule it is a computed *result*
(a `HardwareReport`), not a persisted typed profile.

It exposes the third cost of folding, beyond area and latency: reusing P lanes
over T steps forces a T:1 input multiplexer per port and holds intermediate
values live across temporal steps, raising register pressure. A fully spatial
design (T=1) needs neither. So Stage 5 is what makes "folding isn't free"
quantitative on the storage/mux axis.

Definitions:
  - **Binding**: each folded vertex's T temporal tasks share one physical
    resource of P lanes (N = P·T logical lane-ops mapped to P lanes over T
    steps).
  - **Live range** of a value: [production cycle, last-consumer cycle]. A value
    whose range spans a cycle boundary occupies a register that cycle.
  - **Register pressure**: peak simultaneously-live values (and bits) over the
    schedule — the storage the design must provide.
  - **Muxing**: a resource reused over T>1 steps needs a T:1 mux on each input
    port (proxied as (T-1) two-input muxes per port, each `width` bits).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from heterograph import HGraph

from optimisation.plan import FOLD_NS
from optimisation.scheduler import FoldSchedule, default_cost, schedule as run_schedule

_COMPUTE_OPS = {"MatMul", "ActMatMul", "Add", "Sub", "Mul", "ReLU",
                "UnaryLUT", "SumReduce", "MaxReduce"}
_ARITY = {"MatMul": 2, "ActMatMul": 2, "Add": 2, "Sub": 2, "Mul": 2,
          "ReLU": 1, "UnaryLUT": 1, "Quantize": 1, "SumReduce": 1, "MaxReduce": 1}


def _fold(g: HGraph, v: int) -> dict:
    """Merged op + fold view on the fold-annotated Op-IR graph."""
    return {**g.pmap[v], **g.pmap[v].get(FOLD_NS, {})}


def _width_bits(qint: dict | None) -> int:
    """Total bit width of a fixed-point qint — sign + int + frac; 0 if absent."""
    if not qint:
        return 0
    return int(bool(qint["signed"])) + qint["int_bits"] + qint["frac_bits"]


# ---------- records ---------------------------------------------------------

@dataclass(frozen=True)
class ResourceBinding:
    """One physical resource — a P-lane kernel reused over T steps by its tasks."""
    resource_id: str
    source_vertex: int
    op_type: str
    lanes_P: int
    temporal_steps_T: int
    task_ids: tuple[str, ...]


@dataclass(frozen=True)
class LiveRange:
    """A value's occupancy window [born, last_use] on the schedule."""
    token: str
    producer_vertex: int
    width_bits: int
    born: int          # cycle the value is produced
    last_use: int      # last cycle a consumer needs it (== born if never used)


@dataclass
class HardwareReport:
    """Binding + liveness + register pressure + mux cost of a folded design."""
    bindings: dict[str, ResourceBinding]
    live_ranges: list[LiveRange]
    peak_live_values: int
    peak_live_bits: int
    mux_bits: int

    def metrics(self) -> dict:
        """Resource, liveness, register-pressure, and mux totals for the report."""
        return {
            "num_resources": len(self.bindings),
            "num_live_values": len(self.live_ranges),
            "peak_live_values": self.peak_live_values,
            "peak_live_bits": self.peak_live_bits,
            "mux_bits": self.mux_bits,
        }


# ---------- the analysis ----------------------------------------------------

def hardware_report(g_fold: HGraph, sched: FoldSchedule | None = None,
                    cost=default_cost) -> HardwareReport:
    """Compute binding + liveness + storage + muxing for a fold-annotated Op-IR graph.

    Schedules the graph (Stage 2) if a schedule isn't supplied.
    """
    if sched is None:
        sched = run_schedule(g_fold, cost=cost)

    # --- resource binding: group tasks by physical resource ---
    tasks_by_resource: dict[str, list[str]] = {}
    for st in sched.tasks.values():
        tasks_by_resource.setdefault(st.task.resource_id, []).append(st.task.task_id)

    bindings: dict[str, ResourceBinding] = {}
    for v in g_fold.vertices:
        fs = _fold(g_fold, v)
        if fs.get("_type") not in _COMPUTE_OPS:
            continue
        rid = f"r{v}"
        bindings[rid] = ResourceBinding(
            resource_id=rid,
            source_vertex=v,
            op_type=fs["_type"],
            lanes_P=fs.get("lanes_P", 1),
            temporal_steps_T=fs.get("temporal_steps_T", 1),
            task_ids=tuple(sorted(tasks_by_resource.get(rid, []))),
        )

    # --- live ranges: [born, last_use] per produced token ---
    born: dict[str, int] = {}
    producer: dict[str, int] = {}
    uses: dict[str, list[int]] = {}
    for st in sched.tasks.values():
        for tok in st.task.output_tokens:
            born[tok] = st.end
            producer[tok] = st.task.source_vertex
        for tok in st.task.input_tokens:
            uses.setdefault(tok, []).append(st.start)

    live_ranges: list[LiveRange] = []
    for tok, b in born.items():
        pv = producer[tok]
        width = _width_bits(_fold(g_fold, pv).get("qint"))
        last = max(uses.get(tok, [b]))
        live_ranges.append(LiveRange(tok, pv, width, b, last))

    # --- register pressure: peak simultaneously-live values/bits ---
    horizon = max((lr.last_use for lr in live_ranges), default=0)
    peak_values = 0
    peak_bits = 0
    for cycle in range(horizon + 1):
        live = [lr for lr in live_ranges if lr.born <= cycle < lr.last_use]
        peak_values = max(peak_values, len(live))
        peak_bits = max(peak_bits, sum(lr.width_bits for lr in live))

    # --- muxing: T:1 input mux per port on each reused resource ---
    mux_bits = 0
    for b in bindings.values():
        if b.temporal_steps_T > 1:
            width = _width_bits(_fold(g_fold, b.source_vertex).get("qint"))
            ports = _ARITY.get(b.op_type, 1)
            mux_bits += (b.temporal_steps_T - 1) * ports * width

    return HardwareReport(
        bindings=bindings,
        live_ranges=live_ranges,
        peak_live_values=peak_values,
        peak_live_bits=peak_bits,
        mux_bits=mux_bits,
    )
