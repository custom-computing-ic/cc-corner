"""Tests for the fold design-space exploration driver (Stage 3)."""
from __future__ import annotations

import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.dse import (
    DesignPoint,
    design_point,
    explore,
    pareto_frontier,
    sweep,
)


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


# ---------- single points ---------------------------------------------------

def test_design_point_matches_manual_stage1_stage2(jedi_op_graph) -> None:
    p1 = design_point(jedi_op_graph, factor=1)
    p4 = design_point(jedi_op_graph, factor=4)
    # Known values from the JEDI graph (N=4 per-particle region).
    assert (p1.area, p1.ii) == (18, 1)
    assert (p4.area, p4.ii) == (6, 4)
    assert p4.area < p1.area          # folding saves area
    assert p4.latency >= p1.latency   # ... at a latency cost


# ---------- sweep -----------------------------------------------------------

def test_sweep_covers_fold_depths_and_dedupes(jedi_op_graph) -> None:
    points = sweep(jedi_op_graph)
    # N=4 => distinct policies at P in {4,2,1}; factors 3 and 4 both give P=1
    # (dedup by (area,latency,ii)) so we expect 3 distinct points.
    assert len(points) == 3
    assert [p.area for p in points] == sorted(p.area for p in points)
    assert {p.area for p in points} == {6, 10, 18}


def test_sweep_respects_explicit_factors(jedi_op_graph) -> None:
    points = sweep(jedi_op_graph, factors=[1, 2])
    assert {p.factor for p in points} == {1, 2}


def test_sweep_is_monotone_area_down_ii_up(jedi_op_graph) -> None:
    points = sorted(sweep(jedi_op_graph), key=lambda p: p.factor)
    areas = [p.area for p in points]
    iis = [p.ii for p in points]
    assert areas == sorted(areas, reverse=True)   # more folding -> less area
    assert iis == sorted(iis)                      # more folding -> higher II


# ---------- Pareto frontier -------------------------------------------------

def test_pareto_excludes_dominated_points() -> None:
    pts = [
        DesignPoint(factor=1, area=18, latency=11, ii=1, throughput=1.0, num_groups=1),
        DesignPoint(factor=2, area=10, latency=11, ii=2, throughput=0.5, num_groups=1),
        DesignPoint(factor=4, area=6, latency=13, ii=4, throughput=0.25, num_groups=1),
        # A deliberately dominated point: same area as factor=2 but worse latency.
        DesignPoint(factor=99, area=10, latency=20, ii=8, throughput=0.125, num_groups=1),
    ]
    frontier = pareto_frontier(pts)
    factors = {p.factor for p in frontier}
    assert 99 not in factors                    # dominated by factor=2 (worse latency)
    # factor=1 is also dominated: factor=2 has less area at the same latency.
    assert factors == {2, 4}


def test_pareto_on_jedi_keeps_the_free_area_saving(jedi_op_graph) -> None:
    """factor=2 cuts area at no latency cost, so factor=1 (more area, same
    latency) must be dominated and drop off the frontier."""
    result = explore(jedi_op_graph)
    frontier_areas = sorted(p.area for p in result["frontier"])
    # factor=1 (area 18, latency 11) is dominated by factor=2 (area 10, lat 11).
    assert 18 not in frontier_areas
    assert 10 in frontier_areas and 6 in frontier_areas


def test_pareto_points_are_mutually_nondominated(jedi_op_graph) -> None:
    frontier = explore(jedi_op_graph)["frontier"]
    for a in frontier:
        for b in frontier:
            if a is not b:
                assert not a.dominates(b)


# ---------- end-to-end ------------------------------------------------------

def test_explore_returns_points_and_frontier(jedi_op_graph) -> None:
    result = explore(jedi_op_graph)
    assert set(result) == {"points", "frontier"}
    assert len(result["frontier"]) <= len(result["points"])
    assert all(isinstance(p, DesignPoint) for p in result["points"])
