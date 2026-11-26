"""Tests for resource-constrained DSE: fold until it fits (Stage 3+)."""
from __future__ import annotations

import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.dse import (
    DesignPoint,
    explore_with_budget,
    fold_to_fit,
    sweep,
)


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


def _pts():
    # area decreases as fold factor rises (more temporal reuse).
    return [
        DesignPoint(factor=1, area=18, latency=11, ii=1, throughput=1.0, num_groups=1),
        DesignPoint(factor=2, area=10, latency=11, ii=2, throughput=0.5, num_groups=1),
        DesignPoint(factor=4, area=6, latency=13, ii=4, throughput=0.25, num_groups=1),
    ]


def test_generous_budget_fits_unrolled() -> None:
    r = fold_to_fit(_pts(), area_budget=100)
    assert r.feasible and r.chosen.factor == 1     # no folding needed
    assert "no folding needed" in r.summary()


def test_tight_budget_forces_minimal_folding() -> None:
    # Budget 12 excludes unrolled (18) but admits fold factor 2 (10).
    r = fold_to_fit(_pts(), area_budget=12)
    assert r.feasible and r.chosen.factor == 2     # least folding that fits
    assert r.chosen.area <= 12


def test_very_tight_budget_forces_max_folding() -> None:
    r = fold_to_fit(_pts(), area_budget=7)
    assert r.feasible and r.chosen.factor == 4     # only the most-folded fits
    assert r.chosen.area == 6


def test_impossible_budget_is_infeasible() -> None:
    r = fold_to_fit(_pts(), area_budget=5)         # below even the most-folded (6)
    assert not r.feasible and r.chosen is None
    assert "INFEASIBLE" in r.summary()
    assert r.min_area == 6 and r.unrolled_area == 18


def test_chosen_is_lowest_latency_among_fitting() -> None:
    # Among designs that fit, the least-folded one has the lowest latency.
    r = fold_to_fit(_pts(), area_budget=12)
    fitting = [p for p in _pts() if p.area <= 12]
    assert r.chosen.latency == min(p.latency for p in fitting)


def test_custom_area_accessor() -> None:
    # Budget expressed against a different metric (e.g. real LUTs).
    pts = [DesignPoint(1, 0, 11, 1, 1.0, 1), DesignPoint(2, 0, 11, 2, 0.5, 1)]
    luts = {1: 900, 2: 500}
    r = fold_to_fit(pts, area_budget=600, area_of=lambda p: luts[p.factor])
    assert r.chosen.factor == 2


# ---------- end-to-end on the JEDI graph ------------------------------------

def test_explore_with_budget_end_to_end(jedi_op_graph) -> None:
    pts = sweep(jedi_op_graph)
    unrolled = next(p for p in pts if p.factor == 1).area
    smallest = min(p.area for p in pts)
    # A budget between min and unrolled must force folding but stay feasible.
    budget = (unrolled + smallest) // 2
    r = explore_with_budget(jedi_op_graph, area_budget=budget)
    assert r.feasible
    assert r.chosen.area <= budget
    assert r.chosen.factor >= 1
    # And a sub-minimal budget is correctly reported infeasible.
    r2 = explore_with_budget(jedi_op_graph, area_budget=smallest - 1)
    assert not r2.feasible
