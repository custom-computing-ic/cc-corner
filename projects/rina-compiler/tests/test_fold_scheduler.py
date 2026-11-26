"""Tests for the Fold-IR cycle-model scheduler (Stage 2).

Uses the synthetic JEDI graph: the per-particle region (N=4) folds, and
SumPool -> SumReduce(axis=0) is its reduction boundary. Folding harder (higher
fold factor) must trade area for latency — this is the axis Stage 1 could not
show.
"""
from __future__ import annotations

import math

import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.plan import annotate_folds
from optimisation.scheduler import (
    build_tasks,
    default_cost,
    schedule,
)


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


def _fold(g, factor=None, lanes=None):
    return annotate_folds(g, factor=factor, lanes=lanes)


# ---------- basic schedule sanity -------------------------------------------

def test_schedule_covers_every_vertex_as_at_least_one_task(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, factor=1)
    sched = schedule(g)
    sources = {st.task.source_vertex for st in sched.tasks.values()}
    assert sources == set(g.vertices)


def test_spatial_baseline_has_one_task_per_vertex(jedi_op_graph) -> None:
    """factor=1 => T=1 everywhere => exactly one task per vertex."""
    g = _fold(jedi_op_graph, factor=1)
    sched = schedule(g)
    assert len(sched.tasks) == len(g.vertices)


def test_causality_producer_before_consumer(jedi_op_graph) -> None:
    """Every task starts no earlier than each input token becomes ready."""
    g = _fold(jedi_op_graph, factor=2)
    sched = schedule(g)
    ready = {tok: st.end for st in sched.tasks.values() for tok in st.task.output_tokens}
    for st in sched.tasks.values():
        for tok in st.task.input_tokens:
            assert st.start >= ready[tok], f"{st.task.task_id} starts before {tok} ready"


# ---------- folding expands into temporal tasks -----------------------------

def test_folded_vertex_expands_into_T_tasks(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, lanes=1)   # N=4, P=1 => T=4
    sched = schedule(g)
    # A grouped ReLU should have 4 temporal tasks.
    relu = next(v for v in g.vertices if g.pmap[v].get("_type") == "ReLU")
    relu_tasks = [st for st in sched.tasks.values() if st.task.source_vertex == relu]
    assert len(relu_tasks) == 4


def test_resource_ii_serialises_reuse(jedi_op_graph) -> None:
    """The T reuses of one folded vertex are spaced >= II apart on its resource."""
    g = _fold(jedi_op_graph, lanes=1)
    sched = schedule(g)
    relu = next(v for v in g.vertices if g.pmap[v].get("_type") == "ReLU")
    starts = sorted(st.start for st in sched.tasks.values()
                    if st.task.source_vertex == relu)
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    assert all(gap >= 1 for gap in gaps), f"reuses not serialised: {starts}"


def test_temporal_reduction_becomes_accumulator_chain(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, lanes=1)   # T=4, P=1 => temporal_accumulate
    sched = schedule(g)
    sr = next(v for v in g.vertices if g.pmap[v].get("_type") == "SumReduce")
    sr_tasks = [st for st in sched.tasks.values() if st.task.source_vertex == sr]
    assert len(sr_tasks) == 4
    assert all(st.task.kind == "temporal_accumulator" for st in sr_tasks)
    # The accumulator is serial: each step ends strictly after the previous.
    ordered = sorted(sr_tasks, key=lambda st: st.task.step)
    ends = [st.end for st in ordered]
    assert ends == sorted(ends) and len(set(ends)) == len(ends)


# ---------- the area<->latency trade-off ------------------------------------

def test_folding_increases_latency(jedi_op_graph) -> None:
    """Folding trades area for latency: latency is non-decreasing in fold
    factor and strictly grows once temporal reuse dominates.

    (It need not grow at *every* step — at low fold factors the spatial
    reduction tree can be as costly as the folded path, so light folding is
    ~free on latency. That non-linearity is exactly what makes the schedule,
    not just the lane count, worth exposing.)"""
    l1 = schedule(_fold(jedi_op_graph, factor=1)).length
    l2 = schedule(_fold(jedi_op_graph, factor=2)).length
    l4 = schedule(_fold(jedi_op_graph, factor=4)).length
    assert l1 <= l2 <= l4, f"latency should be non-decreasing, got {l1}, {l2}, {l4}"
    assert l4 > l1, f"aggressive folding should cost latency, got {l1} -> {l4}"


def test_ii_proxy_tracks_max_temporal_steps(jedi_op_graph) -> None:
    assert schedule(_fold(jedi_op_graph, factor=1)).ii_proxy == 1
    assert schedule(_fold(jedi_op_graph, factor=2)).ii_proxy == 2
    assert schedule(_fold(jedi_op_graph, lanes=1)).ii_proxy == 4
    # throughput proxy is the reciprocal.
    assert schedule(_fold(jedi_op_graph, lanes=1)).metrics()["throughput_proxy"] == 0.25


# ---------- pluggable cost model --------------------------------------------

def test_cost_model_is_pluggable(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, factor=1)
    base = schedule(g).length
    slow = schedule(g, cost=lambda s: (default_cost(s)[0] * 10, 1)).length
    assert slow > base


# ---------- end-to-end ------------------------------------------------------

def test_end_to_end_metrics(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_fold = annotate_folds(g_op, factor=2)
    m = schedule(g_fold).metrics()
    assert m["schedule_length"] > 0
    assert m["num_tasks"] >= len(g_fold.vertices)
    assert m["initiation_interval_proxy"] == 2
