"""
Design-space exploration over fold policies.

Stage 3 of the folding mission. Stages 1+2 give, for a *single* fold policy,
its area (physical kernels, ∝ P) and its latency/II (from the cycle scheduler).
This module sweeps the fold knob across an Op-IR graph, evaluates each policy,
and surfaces the **Pareto frontier** of the area↔latency trade-off — the point
of the whole exercise: "for larger models, sweep schedules and folding ratios,
surface the Pareto frontier of area / latency / throughput" (Alkaid future-work
mission).

Each design point is one validated fold annotation on the Op-IR graph (Stage 1;
folding is Op-IR's optimization, not an IR) plus one cycle-accurate schedule
(Stage 2). The frontier is the set of policies not dominated on (area,
latency): a policy is dominated if another achieves no more area *and* no more
latency, with at least one strictly less.

Area and latency inherit their Stage-1/Stage-2 caveats — physical-kernel count
and proxy-cost latency, not synthesised LUTs/ns. Real numbers arrive when the
Alkaid bridge replaces the proxy cost model (Stage 4); the DSE machinery is
unchanged by that swap.
"""
from __future__ import annotations

from dataclasses import dataclass

from heterograph import HGraph

from optimisation.plan import annotate_folds, compute_instances, fold_summary, plan_folds
from optimisation.scheduler import default_cost, schedule


@dataclass(frozen=True)
class DesignPoint:
    factor: int          # the fold knob (requested temporal steps)
    area: int            # physical compute kernels (folded)
    latency: int         # scheduled cycles
    ii: int              # initiation-interval proxy (max temporal reuse)
    throughput: float    # 1 / ii
    num_groups: int      # fold groups exercised at this factor

    def dominates(self, other: "DesignPoint") -> bool:
        """True if self is at least as good on both axes and strictly better on
        one (minimise area and latency)."""
        no_worse = self.area <= other.area and self.latency <= other.latency
        strictly_better = self.area < other.area or self.latency < other.latency
        return no_worse and strictly_better


def _max_parallelism(g_op: HGraph) -> int:
    """Largest fold-group parallelism N in the graph (1 if nothing folds)."""
    fields = plan_folds(g_op, factor=1)
    return max((f.get("parallelism_N", 1) for f in fields.values()), default=1)


def design_point(g_op: HGraph, *, factor: int, cost=default_cost) -> DesignPoint:
    """Evaluate a single fold factor: annotate the fold, schedule, collect."""
    g_fold = annotate_folds(g_op, factor=factor)
    area = compute_instances(g_fold)["physical_instances_folded"]
    summary = fold_summary(g_fold)
    sched = schedule(g_fold, cost=cost).metrics()
    return DesignPoint(
        factor=factor,
        area=area,
        latency=sched["schedule_length"],
        ii=sched["initiation_interval_proxy"],
        throughput=sched["throughput_proxy"],
        num_groups=summary["num_groups"],
    )


def sweep(g_op: HGraph, *, factors=None, cost=default_cost) -> list[DesignPoint]:
    """Evaluate a range of fold factors.

    Args:
        factors: explicit factors to try. Default: 1..max-parallelism (every
            distinct fold depth reachable in this graph).
        cost: latency/II model passed to the scheduler.

    Returns:
        Design points, deduplicated by (area, latency, ii) — when several
        factors collapse to the same policy (e.g. any factor >= N gives P=1),
        the smallest factor is kept. Sorted by increasing area.
    """
    if factors is None:
        factors = range(1, _max_parallelism(g_op) + 1)
    points: list[DesignPoint] = []
    seen: set[tuple[int, int, int]] = set()
    for factor in factors:
        p = design_point(g_op, factor=factor, cost=cost)
        key = (p.area, p.latency, p.ii)
        if key in seen:
            continue
        seen.add(key)
        points.append(p)
    points.sort(key=lambda p: (p.area, p.latency))
    return points


def pareto_frontier(points: list[DesignPoint]) -> list[DesignPoint]:
    """Return the non-dominated design points, sorted by increasing area."""
    frontier = [p for p in points
                if not any(q is not p and q.dominates(p) for q in points)]
    frontier.sort(key=lambda p: (p.area, p.latency))
    return frontier


def explore(g_op: HGraph, *, factors=None, cost=default_cost) -> dict:
    """Full DSE: every evaluated point plus the Pareto frontier."""
    points = sweep(g_op, factors=factors, cost=cost)
    return {"points": points, "frontier": pareto_frontier(points)}


# ---------- resource-constrained exploration --------------------------------
# "Fold until it fits": given a device area budget, find the least-folded (=
# lowest-latency) design that fits under it. This is where folding earns its
# keep — for a model whose fully-unrolled cost exceeds the device, folding is
# not an optimisation but the only way to map it at all (cf. FINN-R, which
# incrementally unfolds until targets are met).


@dataclass(frozen=True)
class FitResult:
    chosen: DesignPoint | None    # least-folded design meeting the budget, or None
    feasible: bool                # did anything fit under the budget?
    area_budget: int
    unrolled_area: int            # fully-unrolled (fold factor 1) area
    min_area: int                 # most-folded area (best achievable)
    considered: tuple[DesignPoint, ...]

    def summary(self) -> str:
        """One-line verdict — infeasible, fits unrolled, or the chosen fold."""
        if not self.feasible:
            return (f"INFEASIBLE: even maximal folding needs {self.min_area} "
                    f"> budget {self.area_budget}")
        c = self.chosen
        if c.factor == 1:
            return (f"fits unrolled: {self.unrolled_area} <= budget "
                    f"{self.area_budget} (no folding needed)")
        return (f"fold factor {c.factor} (P-lanes reduce area {self.unrolled_area}"
                f"->{c.area} <= {self.area_budget}) at latency {c.latency}, II {c.ii}")


def fold_to_fit(points: list[DesignPoint], *, area_budget: int,
                area_of=None) -> FitResult:
    """Pick the least-folded design whose area fits the budget.

    Args:
        points: design points (from ``sweep`` or ``alkaid_explore``).
        area_budget: device area ceiling, in the same unit as ``area_of``.
        area_of: area accessor; default uses ``DesignPoint.area``.

    Returns:
        FitResult. ``chosen`` is the smallest fold factor (lowest latency) that
        fits; ``feasible`` is False if even maximal folding overshoots.
    """
    area_of = area_of or (lambda p: p.area)
    ordered = sorted(points, key=lambda p: p.factor)
    areas = [area_of(p) for p in ordered]
    unrolled = next((a for p, a in zip(ordered, areas) if p.factor == 1), max(areas, default=0))
    fitting = [p for p, a in zip(ordered, areas) if a <= area_budget]
    chosen = min(fitting, key=lambda p: p.factor) if fitting else None
    return FitResult(
        chosen=chosen,
        feasible=bool(fitting),
        area_budget=area_budget,
        unrolled_area=unrolled,
        min_area=min(areas, default=0),
        considered=tuple(ordered),
    )


def explore_with_budget(g_op: HGraph, *, area_budget: int, factors=None,
                        cost=default_cost) -> FitResult:
    """Sweep fold factors, then pick the least-folded design fitting the budget."""
    return fold_to_fit(sweep(g_op, factors=factors, cost=cost),
                       area_budget=area_budget)


# ---------- Phase B: joint throughput-area DSE (OQ-thr-001) ------------------
# The excess-hardware direction of the mission's "throughput-area trade-offs":
# sweep fold factor x pipeline cutoff (x replicas, x an analytic dense-tail
# tile Q), cost every point with the REAL emitters (Alkaid's white-box
# surrogate per carved kernel, read off the kern records), and surface the
# throughput frontier under a device budget. The deficit direction
# (fold_to_fit above) is unchanged and composes: both consume the same points.
#
# Model, stated explicitly (every term overridable from the CLI):
#   area:   LUTs  = sum over regions P * kernel_luts        (assembly glue is
#           NOT modelled -- measured f36: glue ~ mask/mux/requant logic; treat
#           LUT totals as kernel-dominated lower bounds)
#           FFs   = sum P * kernel_reg_bits (pipeline regs)
#                 + wrapper estimate (collect: N*ob result regs;
#                   reduce: n_out * (out_pitch + clog2 N) accumulator)
#   cycles: latency  = sum over folded regions (1 start + T + L)
#           interval = same (today's one-sample-per-run contract), or
#                      sum (1 + T) under --overlap (the prospective
#                      wrapper-overlap contract: retire drain hidden by the
#                      next sample's issue; regions still sequential)
#   clock:  period_ns = max(kernel term, glue_floor_ns), where the kernel term
#           is comb_delay_ns for combinational kernels and the cutoff for
#           pipelined ones; fmax = 1000 / (period_ns * derate). derate=1 is
#           the surrogate (VU13P-class) domain; the measured ECP5-85 anchor
#           is ~6.7 (stage6 30.05 MHz vs the 5 ns target). glue_floor_ns
#           defaults to 5.0 -- the f36 measurement showed wrapper glue binding
#           at ~ the cutoff-5 stage target on ECP5.
#   throughput_msps = replicas * fmax_mhz / interval;  latency_us = latency/fmax.

import math as _math


@dataclass(frozen=True)
class TailSpec:
    """Analytic dense-tail tiling overlay (the --fold-neurons Q knob's model).

    dims = ((f_in, f_out), ...) per tail layer. At Q output neurons/cycle:
      multipliers = sum min(Q, f_out) * f_in     (each active PE needs f_in)
      cycles      = sum ceil(f_out / min(Q, f_out))
    This is the formula behind the (P,Q) sweep table in
    questions/dense-output-neuron-fold; it is an OVERLAY (added to a point's
    DSP-ish multiplier count and cycle count), not an emitted design.
    """
    dims: tuple[tuple[int, int], ...]

    def multipliers(self, q: int) -> int:
        return sum(min(q, fo) * fi for fi, fo in self.dims)

    def cycles(self, q: int) -> int:
        return sum(_math.ceil(fo / min(q, fo)) for fi, fo in self.dims)


@dataclass(frozen=True)
class ThroughputPoint:
    """One evaluated joint design point (per replica unless noted)."""
    factor: int
    cutoff: float            # -1 = combinational kernels
    tail_q: int              # 0 = no tail overlay
    luts: float              # kernel-dominated estimate, one replica
    ffs: int                 # kernel pipeline regs + wrapper estimate
    mults: int               # analytic tail multipliers (0 without overlay)
    latency_cycles: int
    interval_cycles: int
    period_ns: float
    fmax_mhz: float
    replicas: int            # how many copies the budget sustains (>=1)
    throughput_msps: float   # replicas * fmax / interval
    latency_us: float
    kernel_latencies: tuple  # (region_id, L) for the record
    quarantined: tuple       # regions whose pipelined emit fell back to comb

    def dominates(self, other: "ThroughputPoint") -> bool:
        """Minimise total area, maximise throughput, minimise latency."""
        a_self, a_other = self.luts * self.replicas, other.luts * other.replicas
        no_worse = (a_self <= a_other
                    and self.throughput_msps >= other.throughput_msps
                    and self.latency_us <= other.latency_us)
        strictly = (a_self < a_other
                    or self.throughput_msps > other.throughput_msps
                    or self.latency_us < other.latency_us)
        return no_worse and strictly


def meta_costs(meta: dict) -> dict:
    """Aggregate a folded emit's meta into the DSE cost terms."""
    luts = 0.0
    ffs = 0
    lat_cycles = 0
    issue_cycles = 0
    max_comb = 0.0
    kernel_lat = []
    quarantined = []
    pipelined_any = False
    for rid in meta["order"]:
        rec = meta["regions"][rid]
        kern = rec["kern"]
        p_lanes = rec["P"]
        luts += p_lanes * kern.get("luts", 0.0)
        ffs += p_lanes * kern.get("reg_bits", 0)
        L = kern.get("latency", 0)
        if rec["kind"] == "block":
            max_comb = max(max_comb, kern.get("comb_delay_ns", 0.0))
            continue
        # folded region: 1 arm cycle + T issue cycles + L drain
        lat_cycles += 1 + rec["T"] + L
        issue_cycles += 1 + rec["T"]
        kernel_lat.append((rid, L))
        if L:
            pipelined_any = True
        else:
            max_comb = max(max_comb, kern.get("comb_delay_ns", 0.0))
        if rec.get("pipe_requested") and L == 0:
            quarantined.append(rid)   # worker A/B fell back to combinational
        # wrapper FF estimate
        n_el = kern["ob"] // kern["out_pitch"]
        if rec["kind"] == "collect":
            ffs += rec["N"] * kern["ob"]
        else:  # reduce accumulator
            ffs += n_el * (kern["out_pitch"]
                           + max(1, _math.ceil(_math.log2(max(rec["N"], 2)))))
    return {"luts": luts, "ffs": ffs, "latency_cycles": lat_cycles,
            "interval_cycles_overlap": issue_cycles,
            "max_comb_ns": max_comb, "kernel_latencies": tuple(kernel_lat),
            "quarantined": tuple(quarantined),
            "pipelined_any": pipelined_any}


def joint_point(g_op, plan, em, work, *, factor: int, cutoff: float = -1,
                optimize: bool = False, cmvm: bool = False,
                tail: TailSpec | None = None, tail_q: int = 0,
                overlap: bool = False, glue_floor_ns: float = 5.0,
                derate: float = 1.0,
                budget_luts: float | None = None) -> ThroughputPoint:
    """Emit one (factor, cutoff) point via the general emitter and cost it.

    Uses the REAL `emit_folded_opnet` (so DA + the pipeline quarantine apply
    exactly as they would in production; a quarantined kernel is costed as
    what it actually emitted -- combinational). The tail overlay, replicas,
    and the clock model are applied analytically on top.
    """
    from optimisation.network_op import emit_folded_opnet
    meta = emit_folded_opnet(g_op, plan, em, work, factor=factor,
                             optimize=optimize, cmvm=cmvm,
                             latency_cutoff=cutoff)
    c = meta_costs(meta)
    luts, ffs = c["luts"], c["ffs"]
    lat_cyc = c["latency_cycles"]
    int_cyc = c["interval_cycles_overlap"] if overlap else lat_cyc
    mults = 0
    if tail is not None and tail_q > 0:
        mults = tail.multipliers(tail_q)
        tail_cyc = tail.cycles(tail_q)
        lat_cyc += tail_cyc
        int_cyc += tail_cyc
    kernel_term = cutoff if (cutoff > 0 and c["pipelined_any"]) else c["max_comb_ns"]
    if cutoff > 0 and c["max_comb_ns"] > 0:
        # quarantined / block kernels stay combinational at their full depth
        kernel_term = max(kernel_term, c["max_comb_ns"])
    period = max(kernel_term, glue_floor_ns)
    fmax = 1000.0 / (period * derate)
    replicas = 1
    if budget_luts is not None and luts > 0:
        replicas = max(int(budget_luts // luts), 0)
    thr = replicas * fmax / int_cyc if int_cyc else 0.0
    return ThroughputPoint(
        factor=factor, cutoff=cutoff, tail_q=tail_q,
        luts=luts, ffs=ffs, mults=mults,
        latency_cycles=lat_cyc, interval_cycles=int_cyc,
        period_ns=period, fmax_mhz=fmax,
        replicas=replicas, throughput_msps=thr,
        latency_us=lat_cyc / fmax if fmax else float("inf"),
        kernel_latencies=c["kernel_latencies"],
        quarantined=c["quarantined"])


def joint_explore(g_op, plan, em, work, *, factors, cutoffs,
                  optimize: bool = False, cmvm: bool = False,
                  tail: TailSpec | None = None, tail_qs=(0,),
                  overlap: bool = False, glue_floor_ns: float = 5.0,
                  derate: float = 1.0,
                  budget_luts: float | None = None) -> dict:
    """Grid sweep over factor x cutoff (x tail Q); frontier + budget verdicts.

    Returns {points, frontier, best_throughput, fit} where best_throughput is
    the feasible (replicas >= 1) point with the highest throughput (the
    EXCESS direction) and fit reuses fold_to_fit on total LUTs (the DEFICIT
    direction). Emits every grid point through the real emitter -- budget
    minutes, not seconds; pass a scratch dir as `work`.
    """
    from pathlib import Path
    work = Path(work)
    points: list[ThroughputPoint] = []
    for f in factors:
        for cu in cutoffs:
            for q in tail_qs:
                sub = work / f"f{f}_c{cu if cu > 0 else 'comb'}_q{q}"
                points.append(joint_point(
                    g_op, plan, em, sub, factor=f, cutoff=cu,
                    optimize=optimize, cmvm=cmvm, tail=tail, tail_q=q,
                    overlap=overlap, glue_floor_ns=glue_floor_ns,
                    derate=derate, budget_luts=budget_luts))
    frontier = [p for p in points
                if not any(q is not p and q.dominates(p) for q in points)]
    frontier.sort(key=lambda p: p.luts * p.replicas)
    feasible = [p for p in points if p.replicas >= 1]
    best = max(feasible, key=lambda p: p.throughput_msps) if feasible else None
    fit = None
    if budget_luts is not None:
        fit = fold_to_fit(points, area_budget=budget_luts,
                          area_of=lambda p: p.luts)
    return {"points": points, "frontier": frontier,
            "best_throughput": best, "fit": fit}


# ---------- CLI --------------------------------------------------------------

def _load_bench(bench_dir):
    """CNN-family bench (graph/ + learned profile) -> (g_op, plan, emitter)."""
    from pathlib import Path

    from emit.alkaid import AlkaidEmitter
    from ir.graph_import import (build_nn_ir_from_graph, insert_edge_quantizers,
                                 load_graph, stamp_values_on_op_consts)
    from lower.nn_to_op import LOWER_NN_TO_OP
    from optimisation.regions import segment_op, split_segments_at_blocks
    d = Path(bench_dir)
    spec, kernels = load_graph(d / "graph" if (d / "graph").exists() else d)
    g_nn, name_of = build_nn_ir_from_graph(spec, kernels, qint_profile="learned")
    g = LOWER_NN_TO_OP.run(g_nn)
    insert_edge_quantizers(g, name_of, spec, kernels)
    stamp_values_on_op_consts(g, name_of, kernels)
    annotate_folds(g, factor=1)
    plan = split_segments_at_blocks(g, segment_op(g))
    em = AlkaidEmitter()
    assert em.available(), "alkaid venv not available"
    return g, plan, em


def _fmt_point(p: ThroughputPoint) -> str:
    quar = f" quarantined={','.join(p.quarantined)}" if p.quarantined else ""
    tail = f" Q={p.tail_q} mults={p.mults}" if p.tail_q else ""
    return (f"f={p.factor:<3} cutoff={p.cutoff if p.cutoff > 0 else 'comb':<5} "
            f"luts={p.luts:8.0f} ffs={p.ffs:6d} cyc={p.interval_cycles:4d} "
            f"period={p.period_ns:5.1f}ns fmax={p.fmax_mhz:6.1f}MHz "
            f"reps={p.replicas:2d} thr={p.throughput_msps:7.3f}Msps "
            f"lat={p.latency_us:6.2f}us{tail}{quar}")


def main(argv=None) -> int:
    """Joint throughput-area DSE over fold factor x pipeline cutoff.

    python -m optimisation.dse --bench bench/cnn_digits_v2 \
        --factors 1,4,36 --cutoffs -1,5 [--da] [--overlap] \
        [--budget-luts 83640] [--derate 6.7] [--glue-floor-ns 5] \
        [--tail 64:32,32:5 --tail-qs 1,4,16] [--work DIR]
    """
    import argparse
    import shutil
    import sys as _sys
    from pathlib import Path
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--bench", required=True,
                    help="bench dir holding graph/ (CNN-family import chain)")
    ap.add_argument("--factors", default="1,4,36")
    ap.add_argument("--cutoffs", default="-1,5",
                    help="latency cutoffs in ns; -1 = combinational kernels")
    ap.add_argument("--da", action="store_true", help="DA-optimize kernels")
    ap.add_argument("--cmvm", action="store_true")
    ap.add_argument("--overlap", action="store_true",
                    help="model the prospective wrapper-overlap contract "
                         "(interval excludes retire drain)")
    ap.add_argument("--budget-luts", type=float, default=None)
    ap.add_argument("--derate", type=float, default=1.0,
                    help="fabric delay derate vs the surrogate (ECP5-85 "
                         "measured anchor: ~6.7)")
    ap.add_argument("--glue-floor-ns", type=float, default=5.0)
    ap.add_argument("--tail", default=None,
                    help="analytic dense-tail overlay: fin:fout,fin:fout,...")
    ap.add_argument("--tail-qs", default="0")
    ap.add_argument("--work", default=None)
    args = ap.parse_args(argv)

    g, plan, em = _load_bench(args.bench)
    work = (Path(args.work) if args.work
            else Path(args.bench) / "out" / "dse_sweep").resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    tail = None
    if args.tail:
        dims = tuple(tuple(int(x) for x in pair.split(":"))
                     for pair in args.tail.split(","))
        tail = TailSpec(dims=dims)
    res = joint_explore(
        g, plan, em, work,
        factors=[int(f) for f in args.factors.split(",")],
        cutoffs=[float(c) for c in args.cutoffs.split(",")],
        optimize=args.da, cmvm=args.cmvm, tail=tail,
        tail_qs=[int(q) for q in args.tail_qs.split(",")],
        overlap=args.overlap, glue_floor_ns=args.glue_floor_ns,
        derate=args.derate, budget_luts=args.budget_luts)
    print(f"{len(res['points'])} points "
          f"(derate {args.derate}, glue floor {args.glue_floor_ns} ns, "
          f"overlap={'on' if args.overlap else 'off'}"
          + (f", budget {args.budget_luts:.0f} LUTs" if args.budget_luts else "")
          + "):")
    for p in sorted(res["points"], key=lambda p: (p.factor, p.cutoff, p.tail_q)):
        mark = " *" if p in res["frontier"] else "  "
        print(mark + _fmt_point(p))
    print("(* = Pareto frontier on total-area / throughput / latency)")
    if res["best_throughput"] is not None:
        print("BEST THROUGHPUT: " + _fmt_point(res["best_throughput"]))
    if res["fit"] is not None:
        print("FIT (deficit direction): " + res["fit"].summary())
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
