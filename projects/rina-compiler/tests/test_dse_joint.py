"""Pure-math tests for the Phase B joint DSE layer (no emits, no Alkaid).

The emit-dependent path (joint_point / joint_explore over the real emitter)
is exercised by the CLI sweep and the fold gates; here we pin the analytic
models: the tail overlay formula, the schedule aggregation, the clock model
interactions, replica fill, and frontier domination.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from optimisation.dse import (TailSpec, ThroughputPoint, fold_to_fit,
                              meta_costs)


def _mkpoint(**kw):
    base = dict(factor=1, cutoff=-1, tail_q=0, luts=100.0, ffs=10, mults=0,
                latency_cycles=10, interval_cycles=10, period_ns=10.0,
                fmax_mhz=100.0, replicas=1, throughput_msps=10.0,
                latency_us=0.1, kernel_latencies=(), quarantined=())
    base.update(kw)
    return ThroughputPoint(**base)


def test_tail_model_endpoints():
    """Q=1 costs sum(f_in) mults and sum(f_out) cycles; Q >= max f_out is the
    spatial endpoint: sum(f_in*f_out) mults, one cycle per layer."""
    tail = TailSpec(dims=((64, 32), (32, 32), (32, 5)))
    assert tail.multipliers(1) == 64 + 32 + 32
    assert tail.cycles(1) == 32 + 32 + 5
    assert tail.multipliers(64) == 64 * 32 + 32 * 32 + 32 * 5
    assert tail.cycles(64) == 3
    # monotone: more Q never fewer mults, never more cycles
    for q1, q2 in [(1, 2), (2, 4), (4, 32), (32, 64)]:
        assert tail.multipliers(q1) <= tail.multipliers(q2)
        assert tail.cycles(q1) >= tail.cycles(q2)


def _region(rid, kind, N, P, T, *, luts=50.0, reg_bits=0, latency=0,
            comb=20.0, ob=16, pitch=8, pipe_requested=False):
    return rid, {"kind": kind, "N": N, "P": P, "T": T,
                 "pipe_requested": pipe_requested,
                 "kern": {"luts": luts, "reg_bits": reg_bits,
                          "latency": latency, "comb_delay_ns": comb,
                          "ob": ob, "out_pitch": pitch}}


def _meta(*regions):
    return {"order": [r[0] for r in regions],
            "regions": {r[0]: r[1] for r in regions}}


def test_meta_costs_schedule_and_area():
    """Latency counts 1+T+L per folded region; overlap interval drops L;
    LUTs and pipeline FFs scale by P."""
    m = _meta(_region("a", "collect", N=8, P=2, T=4, luts=100, reg_bits=30,
                      latency=3, pipe_requested=True),
              _region("b", "reduce", N=8, P=2, T=4, luts=60, comb=25.0))
    c = meta_costs(m)
    assert c["latency_cycles"] == (1 + 4 + 3) + (1 + 4 + 0)
    assert c["interval_cycles_overlap"] == (1 + 4) + (1 + 4)
    assert c["luts"] == 2 * 100 + 2 * 60
    # a: pipeline regs 2*30 + collect y_out 8*16; b: reduce acc 2*(8+3)
    assert c["ffs"] == 2 * 30 + 8 * 16 + 2 * (8 + 3)
    assert c["max_comb_ns"] == 25.0          # only the comb kernel contributes
    assert c["kernel_latencies"] == (("a", 3), ("b", 0))
    assert c["quarantined"] == ()


def test_meta_costs_flags_quarantined():
    """A region that requested pipelining but emitted L=0 is the worker
    fallback -- surfaced, never silent."""
    m = _meta(_region("k", "collect", N=4, P=4, T=1, latency=0,
                      pipe_requested=True))
    assert meta_costs(m)["quarantined"] == ("k",)


def test_block_regions_cost_area_but_no_cycles():
    m = _meta(_region("blk", "block", N=1, P=1, T=1, luts=40, comb=30.0))
    c = meta_costs(m)
    assert c["latency_cycles"] == 0
    assert c["luts"] == 40
    assert c["max_comb_ns"] == 30.0          # block comb depth binds the clock


def test_frontier_domination():
    small_slow = _mkpoint(luts=100, throughput_msps=1.0, latency_us=1.0)
    big_fast = _mkpoint(luts=200, throughput_msps=5.0, latency_us=0.5)
    dominated = _mkpoint(luts=250, throughput_msps=4.0, latency_us=0.6)
    assert big_fast.dominates(dominated)
    assert not small_slow.dominates(big_fast)
    assert not big_fast.dominates(small_slow)


def test_fit_reuses_fold_to_fit_on_luts():
    pts = [_mkpoint(factor=1, luts=1000.0), _mkpoint(factor=4, luts=300.0),
           _mkpoint(factor=36, luts=120.0)]
    fit = fold_to_fit(pts, area_budget=350, area_of=lambda p: p.luts)
    assert fit.feasible and fit.chosen.factor == 4
    fit2 = fold_to_fit(pts, area_budget=50, area_of=lambda p: p.luts)
    assert not fit2.feasible
