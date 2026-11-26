"""Tests for output-neuron tiling as an Op-IR annotation (a sibling to particle
folding, on the FEATURE axis).

`annotate_neuron_folds` stamps a Q/steps policy into the ``neuron_fold``
namespace of an UNFOLDED dense MatMul — the dense/global tail that particle
folding cannot touch (no structural/lane axis). It composes with `annotate_folds`
in a disjoint namespace: the two never annotate the same vertex.

Reuses the synthetic JEDI fixture from test_fold_optimization:

    Input[4,2] -> Embedding(2->3) -> ReLU -> SumPool(axis=0) -> Dense(3->2) -> Output

The Embedding MatMul is [4,3] (structural axis 0 -> particle-folded, NOT tiled);
the downstream Dense MatMul is [2] (flat vector, unfolded -> the tiling target,
F=2).
"""
from __future__ import annotations

import math

import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.plan import (
    FOLD_NS,
    NEURON_FOLD_NS,
    _neuron_npt,
    annotate_folds,
    annotate_neuron_folds,
    neuron_fold_summary,
    plan_neuron_folds,
    validate_neuron_fold_annotation,
)


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


def _matmuls(g: HGraph) -> list[int]:
    return [v for v in g.vertices
            if g.pmap[v].get("_type") == "MatMul"]


def _unfolded_dense(g: HGraph) -> int:
    """The single unfolded dense MatMul in the JEDI fixture (output [2])."""
    cands = [v for v in _matmuls(g)
             if not [a for a in range(len(g.pmap[v]["shape"]) - 1)
                     if g.pmap[v]["shape"][a] > 1]]
    assert len(cands) == 1, f"expected one flat dense MatMul, got {cands}"
    return cands[0]


# ---------- (Q, steps) resolution -------------------------------------------

def test_neuron_npt_spatial_when_q_none_or_ge_f() -> None:
    assert _neuron_npt(64, None) == (64, 1)      # None -> fully spatial
    assert _neuron_npt(64, 64) == (64, 1)        # Q == F -> spatial
    assert _neuron_npt(64, 999) == (64, 1)       # Q > F clamps to F


def test_neuron_npt_tiles() -> None:
    assert _neuron_npt(64, 16) == (16, 4)
    assert _neuron_npt(64, 1) == (1, 64)
    assert _neuron_npt(5, 2) == (2, 3)           # ragged: ceil(5/2)
    assert _neuron_npt(64, 0) == (1, 64)         # Q<1 clamps to 1


# ---------- detection on the JEDI graph -------------------------------------

def test_plan_tiles_only_the_unfolded_dense(jedi_op_graph: HGraph) -> None:
    dense = _unfolded_dense(jedi_op_graph)
    fields = plan_neuron_folds(jedi_op_graph, neurons_per_step=1)
    # Only the flat dense MatMul is tiled...
    assert set(fields) == {dense}
    f = fields[dense]
    assert f["out_features"] == 2 and f["neurons_per_step_Q"] == 1
    assert f["neuron_steps"] == 2
    # ...and the per-particle embedding MatMul ([4,3]) is NOT.
    emb = [v for v in _matmuls(jedi_op_graph) if v != dense]
    assert emb and all(v not in fields for v in emb)


def test_plan_spatial_default_is_steps_one(jedi_op_graph: HGraph) -> None:
    fields = plan_neuron_folds(jedi_op_graph)          # Q=None
    dense = _unfolded_dense(jedi_op_graph)
    assert fields[dense]["neuron_steps"] == 1          # absent flag = no tiling


# ---------- annotate + validate ---------------------------------------------

def test_annotate_stamps_and_validates(jedi_op_graph: HGraph) -> None:
    annotate_neuron_folds(jedi_op_graph, neurons_per_step=1)
    dense = _unfolded_dense(jedi_op_graph)
    assert jedi_op_graph.pmap[dense][NEURON_FOLD_NS]["neuron_steps"] == 2
    assert validate_neuron_fold_annotation(jedi_op_graph) == []


def test_validator_flags_bad_steps(jedi_op_graph: HGraph) -> None:
    dense = _unfolded_dense(jedi_op_graph)
    # Q=1, F=2 => steps must be 2; plant a wrong value.
    jedi_op_graph.pmap[dense][NEURON_FOLD_NS] = {
        "out_features": 2, "neurons_per_step_Q": 1, "neuron_steps": 1}
    issues = validate_neuron_fold_annotation(jedi_op_graph)
    assert any("neuron_steps" in str(i) for i in issues)


def test_validator_flags_q_out_of_range(jedi_op_graph: HGraph) -> None:
    dense = _unfolded_dense(jedi_op_graph)
    jedi_op_graph.pmap[dense][NEURON_FOLD_NS] = {
        "out_features": 2, "neurons_per_step_Q": 5, "neuron_steps": 1}
    assert validate_neuron_fold_annotation(jedi_op_graph)


# ---------- composition with particle folding -------------------------------

def test_composes_with_particle_fold(jedi_op_graph: HGraph) -> None:
    # Particle-fold first (factor 2), then neuron-tile the unfolded tail.
    annotate_folds(jedi_op_graph, factor=2)
    annotate_neuron_folds(jedi_op_graph, neurons_per_step=1)
    dense = _unfolded_dense(jedi_op_graph)
    # The tiled vertex is not in a lane group; both annotations coexist.
    assert jedi_op_graph.pmap[dense].get(FOLD_NS, {}).get("fold_group") is None
    assert jedi_op_graph.pmap[dense][NEURON_FOLD_NS]["neuron_steps"] == 2
    assert validate_neuron_fold_annotation(jedi_op_graph) == []
    # A lane-folded embedding MatMul carries a fold_group and NO neuron_fold.
    emb = [v for v in _matmuls(jedi_op_graph) if v != dense]
    assert any(jedi_op_graph.pmap[v].get(FOLD_NS, {}).get("fold_group") is not None
               for v in emb)
    assert all(not jedi_op_graph.pmap[v].get(NEURON_FOLD_NS) for v in emb)


def test_summary_reports_tiled_and_reuse(jedi_op_graph: HGraph) -> None:
    annotate_neuron_folds(jedi_op_graph, neurons_per_step=1)
    s = neuron_fold_summary(jedi_op_graph)
    assert s["num_tiled"] == 1
    assert s["neuron_reuse_ratio"] == 2.0          # F=2 spatial / Q=1 PE
