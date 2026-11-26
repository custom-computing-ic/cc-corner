"""Tests that run on the ACTUAL JEDI-linear model (p8×3f), not a synthetic
stand-in. Uses a committed fixture — graph.json + kernels.npz extracted from the
trained checkpoint by bench/jedi_linear_official/extract_graph.py — so the real
branching topology + real HGQ-quantised weights are exercised without needing to
load the .keras (which requires the separate alkaid venv).

The calibrated-cost test additionally needs the alkaid venv and is skipped if it
is not importable.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from ir.graph_import import build_nn_ir_from_graph, load_graph, weights_by_fold_vertex
from ir.nn import NN_IR
from optimisation.plan import FOLD_NS, annotate_folds, fold_summary, validate_fold_annotation
from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.scheduler import schedule
from optimisation.dse import explore_with_budget, sweep
from emit.alkaid_cost import AlkaidCostModel, alkaid_cost_fn, annotate_alkaid_cost, real_area_luts

_FIXTURE = Path(__file__).parent / "fixtures" / "jedi_p8x3f"


@pytest.fixture(scope="module")
def real_spec_kernels():
    return load_graph(_FIXTURE)


@pytest.fixture
def real_nn_graph(real_spec_kernels):
    spec, kernels = real_spec_kernels
    g, _ = build_nn_ir_from_graph(spec, kernels)
    return g


@pytest.fixture
def real_op_graph(real_nn_graph):
    return LOWER_NN_TO_OP.run(real_nn_graph)


# ---------- the imported model is the real one ------------------------------

def test_fixture_is_the_real_p8x3f_model(real_spec_kernels) -> None:
    spec, kernels = real_spec_kernels
    assert spec["n_particles"] == 8 and spec["n_features"] == 3
    assert "3feat-perminv_p8" in spec["model"]
    # real interaction block: 3 per-particle einsums, a QAdd, two QSums
    ops = [n["op"] for n in spec["nodes"]]
    assert ops.count("embedding") == 3       # ed0, ed1, ed3 (per-particle)
    assert ops.count("add") == 1             # the QAdd residual
    assert ops.count("sumpool") == 2         # aggregate + final QSum
    assert kernels, "trained kernels present"


def test_real_nn_ir_validates_and_is_branching(real_nn_graph) -> None:
    assert NN_IR.validate(real_nn_graph).ok
    kind = NN_IR.analyze("topology_kind", real_nn_graph).metrics
    assert kind["kind"] == "branching+convergent"


def test_real_model_folds_through_policy_validation(real_op_graph) -> None:
    # LOWER_NN_TO_OP.run already ran the gate; annotate_folds validates the
    # fold policy (N/P/T legality, group consistency, semantic invariants).
    g_fold = annotate_folds(real_op_graph, factor=2)
    assert validate_fold_annotation(g_fold) == []


# ---------- folding the real model ------------------------------------------

def test_real_model_folds_over_particles(real_op_graph) -> None:
    g_fold = annotate_folds(real_op_graph, factor=2)   # N=8 -> P=4, T=2
    summary = fold_summary(g_fold)
    # A per-particle fold group with N=8 must exist.
    groups = summary["groups"]
    assert any(info["N"] == 8 for info in groups.values())
    # The residual QAdd (broadcast join, shape [8,64]) folds with the stream.
    resid = next(g_fold.pmap[v][FOLD_NS] for v in g_fold.vertices
                 if g_fold.pmap[v].get("_type") == "Add"
                 and g_fold.pmap[v].get("shape") == [8, 64])
    assert resid["fold_group"] is not None and resid["parallelism_N"] == 8
    # Two reduction boundaries (aggregate + final QSum).
    assert sum(1 for v in g_fold.vertices
               if g_fold.pmap[v].get("_type") == "SumReduce") == 2


def test_real_model_schedules_and_folds_to_fit(real_op_graph) -> None:
    g_fold = annotate_folds(real_op_graph, factor=2)
    assert schedule(g_fold).length > 0
    pts = sweep(real_op_graph)
    unrolled = next(p for p in pts if p.factor == 1).area
    smallest = min(p.area for p in pts)
    r = explore_with_budget(real_op_graph, area_budget=(unrolled + smallest) // 2)
    assert r.feasible and r.chosen.area <= r.area_budget


# ---------- calibrated cost against Alkaid (needs the alkaid venv) -----------

_ALKAID = AlkaidCostModel()
_needs_alkaid = pytest.mark.skipif(
    not _ALKAID.available(), reason="alkaid venv not importable")


@_needs_alkaid
def test_real_model_calibrated_cost_is_sane(real_spec_kernels, real_op_graph) -> None:
    """Fold=1 calibrated LUTs land in Alkaid's ballpark (measured 129,752), and
    folding strictly reduces area."""
    spec, kernels = real_spec_kernels

    def area(factor):
        # Rebuild NN-IR so we hold the {nn_vertex: layer_name} map for weight
        # association via provenance (op -> nn -> layer).
        g_nn, name_of = build_nn_ir_from_graph(spec, kernels)
        g_op = LOWER_NN_TO_OP.run(g_nn)
        gf = annotate_folds(g_op, factor=factor)
        wbn = weights_by_fold_vertex(g_op, gf, name_of, kernels)
        annotate_alkaid_cost(gf, _ALKAID, weights_by_node=wbn)
        return real_area_luts(gf)

    a1, a8 = area(1), area(8)
    assert 100_000 < a1 < 220_000, f"fold=1 LUTs {a1} outside Alkaid ballpark"
    assert a8 < a1, "folding should reduce area"
