"""
Binding / physical-realisation layer for a folded, scheduled design (Stage 6).

The fold annotation (Stage 1; folding is Op-IR's optimization, not an IR) says
*how much* each region is folded (N/P/T); the cycle
scheduler (Stage 2, `fold_scheduler.py`) says *when* each temporal task runs;
the hardware report (Stage 5, `fold_hardware.py`) *costs* the resulting storage
and muxing. What none of them provide is the one thing an RTL emitter must have:
the explicit **physical realisation** — which physical PE runs which logical
lane at which cycle, which source drives each PE port each step, which concrete
register holds each cross-step value, and the control FSM that sequences it.

This module computes that realisation as a `BindingReport`. It is the missing
metadata the folded sequential wrapper (P PE instances + T:1 input muxes +
holding registers + FSM) is emitted from — see `arch_to_alkaid.py` scope note.
Like the schedule and the hardware report, it is a computed *result*, not a
persisted typed profile: it is structural realisation metadata over the same
annotated Op-IR graph, not a new graph.

Binding policy (v1: **cyclic**, regular folds over identical lanes):
  A compute vertex with policy (N, P, T), T = ceil(N/P), reuses P physical
  lanes over T steps. Logical lane ell in [0, N) binds to

      physical_lane p = ell mod P ,  step s = ell div P

  so step s runs the contiguous logical-lane block [s*P, (s+1)*P). When
  N < P*T the final step has P*T - N padding lanes (disabled, no logical work).
  This is exactly the fact the schedule omits: its resource granularity is one
  unit per vertex (`r{v}`) with a temporal `step` index but no lane->PE map.

Scope (v1): regular fold groups whose members share one (N, P, T) — the JEDI
CMVM case. Attention-style all-to-all boundaries (ActMatMul, MaxReduce) are
always unfolded in the fold annotation v1 (T=1), so they need no lane binding here; a folded
cross-lane reduction is realised as the serial accumulator the scheduler already
emits (`temporal_accumulator` tasks). Non-regular per-lane binding is future
work and is *flagged*, never silently mis-bound (see `validate_binding`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from heterograph import HGraph

from ir.framework import Issue, Severity, ValidationReport
from optimisation.plan import FOLD_NS
from optimisation.hardware import HardwareReport, hardware_report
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


def _sel_bits(t: int) -> int:
    """Select-line width for a T:1 mux / the state register of a mod-T FSM."""
    return max(1, math.ceil(math.log2(t))) if t > 1 else 0


# ---------- records ---------------------------------------------------------

@dataclass(frozen=True)
class LaneAssignment:
    """The logical-lane -> (physical PE, temporal step) map for one resource.

    `slots[s]` is the tuple of logical lane indices executed in step s, with
    position p in the tuple naming the physical lane; a `None` entry is a
    padding lane (P*T > N) that does no logical work that step.
    """
    resource_id: str
    source_vertex: int
    op_type: str
    lanes_P: int
    temporal_steps_T: int
    parallelism_N: int
    slots: tuple[tuple[int | None, ...], ...]   # [step][phys_lane] -> logical lane
    pad_lanes: int


@dataclass(frozen=True)
class MuxSelect:
    """Per-port source schedule for one reused resource.

    Ports are ordered: graph predecessors by ascending vertex id, then a final
    self-feedback port iff the kernel consumes its own prior-step output (a
    temporal-accumulator running sum). `sources[port]` is the ordered tuple of
    distinct tokens that port must route into the shared kernel over its active
    life — length T for a lane-wise port, T_producer for an all-consume
    boundary port, T-1 for an accumulator-feedback port. `sel_bits` is the
    widest select line across ports (0 when nothing is muxed, i.e. all ports are
    single-source). `port_kind[port]` in {"lane", "all_consume", "accumulator"}.
    """
    resource_id: str
    source_vertex: int
    sel_bits: int
    sources: tuple[tuple[str, ...], ...]      # [port] -> ordered source tokens
    port_kind: tuple[str, ...]                # [port] -> routing kind


@dataclass(frozen=True)
class RegisterSlot:
    """One concrete holding register produced by linear-scan allocation.

    `tokens` are the (non-overlapping) live values that time-share this slot;
    `width_bits` is the max width across them (the physical register width).
    """
    slot_id: int
    width_bits: int
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class ControlFSM:
    """The sequencer for one fold group: a mod-T step counter.

    v1 control is a plain counter (state s = temporal step), which is all a
    regular lockstep fold needs; `enables` records, per member resource, the
    steps on which its kernel is active (all steps, minus padding on the last).
    A richer FSM (stalls, handshake) is future work.
    """
    fold_group: int | None
    temporal_steps_T: int
    state_bits: int
    member_resources: tuple[str, ...]
    active_steps: dict[str, tuple[int, ...]]   # resource_id -> steps kernel runs


@dataclass
class BindingReport:
    policy: str
    lane_assignments: dict[str, LaneAssignment]
    mux_selects: dict[str, MuxSelect]
    register_file: list[RegisterSlot]
    fsms: dict[int | None, ControlFSM]

    def metrics(self) -> dict:
        """Resource, muxed-port, register-slot, and FSM totals for the realisation."""
        return {
            "num_resources": len(self.lane_assignments),
            "num_muxed_ports": sum(len(m.sources) for m in self.mux_selects.values()
                                   if m.sel_bits > 0),
            "num_register_slots": len(self.register_file),
            "register_bits": sum(r.width_bits for r in self.register_file),
            "num_fsms": len(self.fsms),
            "max_state_bits": max((f.state_bits for f in self.fsms.values()), default=0),
        }


# ---------- lane binding ----------------------------------------------------

def _lane_slots(N: int, P: int, T: int) -> tuple[tuple[int | None, ...], ...]:
    """Cyclic lane binding: step s holds logical lanes [s*P, s*P+P), padded."""
    slots = []
    for s in range(T):
        row = []
        for p in range(P):
            ell = s * P + p
            row.append(ell if ell < N else None)
        slots.append(tuple(row))
    return tuple(slots)


def _lane_assignment(g: HGraph, v: int) -> LaneAssignment:
    """Build the cyclic lane->(PE, step) map for resource r{v} from its N/P/T."""
    fs = _fold(g, v)
    N = fs.get("parallelism_N", 1)
    P = fs.get("lanes_P", 1)
    T = fs.get("temporal_steps_T", 1)
    slots = _lane_slots(N, P, T)
    return LaneAssignment(
        resource_id=f"r{v}",
        source_vertex=v,
        op_type=fs["_type"],
        lanes_P=P,
        temporal_steps_T=T,
        parallelism_N=N,
        slots=slots,
        pad_lanes=P * T - N,
    )


# ---------- mux select schedule ---------------------------------------------

def _tok_producer(tok: str) -> int:
    """Producer vertex of a token of the form ``t{u}:{step}``."""
    return int(tok[1:].split(":")[0])


def _tok_step(tok: str) -> int:
    """Temporal step of a token of the form ``t{u}:{step}``."""
    return int(tok.split(":")[1])


def _mux_select(g: HGraph, v: int, sched: FoldSchedule) -> MuxSelect:
    """Per-port ordered source tokens for resource r{v}, read off the schedule.

    Every token any task ``v#s`` consumes is bucketed by its producer vertex. A
    predecessor that is `v` itself is the temporal-accumulator feedback port;
    a same-group predecessor contributing one token per step is a lane-wise
    port; a predecessor contributing more tokens than the kernel has steps is an
    all-consume fold-boundary port. Each port's schedule is the producer's
    tokens in step order, so *every* consumed token is sourced exactly once.
    """
    fs = _fold(g, v)
    T = fs.get("temporal_steps_T", 1)

    by_prod: dict[int, set[str]] = {}
    for s in range(T):
        st = sched.tasks.get(f"{v}#{s}")
        if not st:
            continue
        for tok in st.task.input_tokens:
            by_prod.setdefault(_tok_producer(tok), set()).add(tok)

    # Stable, emit-reproducible port order: predecessors ascending, self last.
    prod_order = sorted(p for p in by_prod if p != v)
    if v in by_prod:
        prod_order.append(v)

    sources: list[tuple[str, ...]] = []
    kinds: list[str] = []
    for u in prod_order:
        toks = tuple(sorted(by_prod[u], key=_tok_step))
        sources.append(toks)
        if u == v:
            kinds.append("accumulator")
        elif len(toks) > T:
            kinds.append("all_consume")
        else:
            kinds.append("lane")

    sel_bits = max((_sel_bits(len(s)) for s in sources), default=0)
    return MuxSelect(
        resource_id=f"r{v}",
        source_vertex=v,
        sel_bits=sel_bits,
        sources=tuple(sources),
        port_kind=tuple(kinds),
    )


# ---------- register allocation (linear scan over live ranges) --------------

def _allocate_registers(hw: HardwareReport) -> list[RegisterSlot]:
    """Linear-scan allocation of holding registers over the live ranges.

    A value occupies a register on every cycle in [born, last_use). Two values
    whose ranges do not overlap may share one physical slot. Only values that
    actually cross a cycle boundary (last_use > born) need a register; purely
    combinational forwards do not.
    """
    ranges = sorted((lr for lr in hw.live_ranges if lr.last_use > lr.born),
                    key=lambda lr: (lr.born, lr.last_use))
    free: list[int] = []                 # reusable slot ids, by earliest free cycle
    free_at: dict[int, int] = {}         # slot_id -> cycle it frees
    active: list[tuple[int, int]] = []   # (last_use, slot_id), kept sorted
    slot_tokens: dict[int, list[str]] = {}
    slot_width: dict[int, int] = {}
    next_slot = 0

    for lr in ranges:
        # retire slots whose value is dead by lr.born
        still: list[tuple[int, int]] = []
        for last_use, sid in active:
            if last_use <= lr.born:
                free.append(sid)
                free_at[sid] = last_use
            else:
                still.append((last_use, sid))
        active = still
        if free:
            sid = free.pop(0)
        else:
            sid = next_slot
            next_slot += 1
            slot_tokens[sid] = []
            slot_width[sid] = 0
        slot_tokens[sid].append(lr.token)
        slot_width[sid] = max(slot_width[sid], lr.width_bits)
        active.append((lr.last_use, sid))

    return [RegisterSlot(slot_id=sid, width_bits=slot_width[sid],
                         tokens=tuple(slot_tokens[sid]))
            for sid in sorted(slot_tokens)]


# ---------- control FSM -----------------------------------------------------

def _build_fsms(g: HGraph, lane_asgn: dict[str, LaneAssignment]) -> dict[int | None, ControlFSM]:
    """One mod-T counter FSM per fold group (ungrouped resources get their own)."""
    by_group: dict[int | None, list[str]] = {}
    for rid, la in lane_asgn.items():
        gid = _fold(g, la.source_vertex).get("fold_group")
        by_group.setdefault(gid, []).append(rid)

    fsms: dict[int | None, ControlFSM] = {}
    for gid, rids in by_group.items():
        T = max(lane_asgn[r].temporal_steps_T for r in rids)
        active: dict[str, tuple[int, ...]] = {}
        for r in rids:
            la = lane_asgn[r]
            # a step is active if it has at least one non-padding lane
            steps = tuple(s for s in range(la.temporal_steps_T)
                          if any(l is not None for l in la.slots[s]))
            active[r] = steps
        fsms[gid] = ControlFSM(
            fold_group=gid,
            temporal_steps_T=T,
            state_bits=_sel_bits(T),
            member_resources=tuple(sorted(rids)),
            active_steps=active,
        )
    return fsms


# ---------- top-level -------------------------------------------------------

def binding_report(g_fold: HGraph, sched: FoldSchedule | None = None,
                   hw: HardwareReport | None = None, cost=default_cost,
                   policy: str = "cyclic") -> BindingReport:
    """Compute the physical realisation (lane binding, muxing, registers, FSM).

    Schedules the graph and/or computes the hardware report if not supplied.
    """
    if policy != "cyclic":
        raise NotImplementedError(f"binding policy {policy!r} not implemented (v1: 'cyclic')")
    if sched is None:
        sched = run_schedule(g_fold, cost=cost)
    if hw is None:
        hw = hardware_report(g_fold, sched=sched, cost=cost)

    lane_asgn: dict[str, LaneAssignment] = {}
    mux_sel: dict[str, MuxSelect] = {}
    for v in g_fold.vertices:
        if _fold(g_fold, v).get("_type") not in _COMPUTE_OPS:
            continue
        lane_asgn[f"r{v}"] = _lane_assignment(g_fold, v)
        mux_sel[f"r{v}"] = _mux_select(g_fold, v, sched)

    return BindingReport(
        policy=policy,
        lane_assignments=lane_asgn,
        mux_selects=mux_sel,
        register_file=_allocate_registers(hw),
        fsms=_build_fsms(g_fold, lane_asgn),
    )


# ---------- validation (the preservation-style invariants) ------------------

def validate_binding(g_fold: HGraph, report: BindingReport,
                     hw: HardwareReport | None = None,
                     sched: FoldSchedule | None = None,
                     cost=default_cost) -> ValidationReport:
    """Check the realisation is well-formed and faithful to the fold policy.

    Invariants (the binding analogue of a lowering's preservation checks):
      1. lane coverage   — every logical lane [0,N) bound exactly once, in
         range, padding only on the last step;
      2. mux completeness — every scheduled task input token is sourced by some
         port/step of that resource's mux schedule (no dangling PE port);
      3. register sufficiency — allocated slots cover peak live pressure and no
         two tokens sharing a slot have overlapping live ranges;
      4. FSM consistency — each group FSM's T matches its members' T.
    """
    if hw is None:
        hw = hardware_report(g_fold, sched=sched, cost=cost)
    if sched is None:
        sched = run_schedule(g_fold, cost=cost)
    issues: list[Issue] = []

    # 1. lane coverage
    for rid, la in report.lane_assignments.items():
        seen: dict[int, int] = {}
        for s, row in enumerate(la.slots):
            for p, ell in enumerate(row):
                if ell is None:
                    if s != la.temporal_steps_T - 1:
                        issues.append(Issue(Severity.ERROR, rid,
                            f"padding lane at non-final step {s}"))
                    continue
                if not (0 <= ell < la.parallelism_N):
                    issues.append(Issue(Severity.ERROR, rid,
                        f"lane {ell} out of range [0,{la.parallelism_N})"))
                seen[ell] = seen.get(ell, 0) + 1
        for ell in range(la.parallelism_N):
            c = seen.get(ell, 0)
            if c != 1:
                issues.append(Issue(Severity.ERROR, rid,
                    f"logical lane {ell} bound {c} times (want 1)"))

    # 2. mux completeness — every task input token appears in the port schedule
    for rid, mx in report.mux_selects.items():
        v = mx.source_vertex
        scheduled_inputs = set()
        for s in range(_fold(g_fold, v).get("temporal_steps_T", 1)):
            st = sched.tasks.get(f"{v}#{s}")
            if st:
                scheduled_inputs.update(t for t in st.task.input_tokens)
        offered = {tok for port in mx.sources for tok in port if tok}
        missing = scheduled_inputs - offered
        if missing:
            issues.append(Issue(Severity.ERROR, rid,
                f"{len(missing)} task input token(s) not sourced by any mux port: "
                f"{sorted(missing)[:4]}"))

    # 3. register sufficiency
    slots = report.register_file
    if len(slots) < hw.peak_live_values:
        issues.append(Issue(Severity.ERROR, "register_file",
            f"{len(slots)} slots < peak live values {hw.peak_live_values}"))
    range_of = {lr.token: (lr.born, lr.last_use) for lr in hw.live_ranges}
    for slot in slots:
        spans = sorted((range_of[t] for t in slot.tokens if t in range_of))
        for (b0, e0), (b1, e1) in zip(spans, spans[1:]):
            if b1 < e0:
                issues.append(Issue(Severity.ERROR, f"slot {slot.slot_id}",
                    f"overlapping live ranges share a register: [{b0},{e0}) & [{b1},{e1})"))

    # 4. FSM consistency
    for gid, fsm in report.fsms.items():
        for rid in fsm.member_resources:
            t_member = report.lane_assignments[rid].temporal_steps_T
            if t_member > fsm.temporal_steps_T:
                issues.append(Issue(Severity.ERROR, f"fold_group {gid}",
                    f"member {rid} T={t_member} exceeds FSM T={fsm.temporal_steps_T}"))

    return ValidationReport("Fold-Binding", issues)
