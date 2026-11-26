"""Tests for folding as an Op-IR optimization: fold-axis/group detection, the
N/P/T policy, in-place annotation (+ validation), and the fold analyses.

Successor to test_fold_ir.py: Fold-IR (an isomorphic annotation-copy profile)
was removed under the minimal-IRs principle — folding is not an IR, it is an
optimization OF Op-IR. `annotate_folds` stamps the policy into the ``fold``
namespace of the same Op-IR graph; the old lowering's fold-semantic
preservations live on as `validate_fold_annotation`.

The synthetic JEDI graph is the workhorse fixture:

    Input[4,2] -> Embedding(2->3) -> ReLU -> SumPool(axis=0) -> Dense(3->2) -> Output

Lowered to Op-IR, the per-particle region (Embedding MatMul[4,3], its bias
Add[4,3], ReLU[4,3]) shares structural axis 0 with extent 4 — one fold group,
N=4 — and SumPool becomes a SumReduce(axis=0) reduction boundary over that
group. The downstream Dense ([2]) has no structural axis and stays unfolded.
"""
from __future__ import annotations

import pytest
from heterograph import HGraph

from ir.op import OP_IR
from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.plan import (
    FOLD_NS,
    annotate_folds,
    check_npt_legal,
    compute_instances,
    fold_latency_floor,
    fold_summary,
    plan_folds,
    shared_fold_axis,
    structural_axes,
    validate_fold_annotation,
)


# ---------- fixtures --------------------------------------------------------

def _q(signed=True, int_bits=4, frac_bits=4) -> dict:
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


def _by_op(g: HGraph, op: str) -> list[int]:
    return [v for v in g.vertices if g.pmap[v].get("_type") == op]


# ---------- structural-axis helpers -----------------------------------------

def test_structural_axes_excludes_last_and_singleton() -> None:
    assert structural_axes([4, 3]) == [0]        # axis 0 is structural, 1 is features
    assert structural_axes([1, 3]) == []         # leading 1 is not parallelism
    assert structural_axes([2]) == []            # flat vector: no structural axis
    assert structural_axes([8, 16, 3]) == [0, 1]


def test_shared_fold_axis() -> None:
    assert shared_fold_axis([4, 3], [4, 3]) == 0
    assert shared_fold_axis([4, 3], [4, 5]) == 0   # feature dim may differ
    assert shared_fold_axis([4, 3], [8, 3]) is None  # extent mismatch
    assert shared_fold_axis([2], [2]) is None


# ---------- detection on the JEDI graph -------------------------------------

def test_plan_detects_single_particle_group(jedi_op_graph: HGraph) -> None:
    fields = plan_folds(jedi_op_graph, factor=1)
    # The three [4,3] compute ops form exactly one group.
    grouped = {v: f for v, f in fields.items() if f["fold_group"] is not None
               and jedi_op_graph.pmap[v]["_type"] in ("MatMul", "Add", "ReLU")}
    gids = {f["fold_group"] for f in grouped.values()}
    assert len(gids) == 1, f"expected one compute fold group, got {gids}"
    assert len(grouped) == 3, "MatMul + bias Add + ReLU should all be in the group"
    for f in grouped.values():
        assert f["parallelism_N"] == 4
        assert f["fold_axes"] == [0]


def test_plan_marks_sumreduce_as_reduction_boundary(jedi_op_graph: HGraph) -> None:
    fields = plan_folds(jedi_op_graph, factor=2)
    sr = _by_op(jedi_op_graph, "SumReduce")[0]
    f = fields[sr]
    assert f["fold_group"] is not None
    assert f["fold_axes"] == [0]
    assert f["reduce_mode"] == "hybrid"   # N=4, P=2, T=2, P>1 -> hybrid


def test_downstream_dense_is_unfolded(jedi_op_graph: HGraph) -> None:
    fields = plan_folds(jedi_op_graph, factor=2)
    # The Dense MatMul has output shape [2] -> no structural axis -> unfolded.
    flat_matmuls = [v for v in _by_op(jedi_op_graph, "MatMul")
                    if jedi_op_graph.pmap[v]["shape"] == [2]]
    assert flat_matmuls, "expected a flat [2] MatMul from the Dense layer"
    for v in flat_matmuls:
        assert fields[v]["fold_group"] is None
        assert fields[v]["parallelism_N"] == 1


def test_weight_and_input_consts_never_fold(jedi_op_graph: HGraph) -> None:
    fields = plan_folds(jedi_op_graph, factor=2)
    for v in _by_op(jedi_op_graph, "Const"):
        assert fields[v]["fold_group"] is None, "Const leaves (shared kernel) must not fold"
        assert fields[v]["parallelism_N"] == 1


# ---------- N/P/T policy across the knob ------------------------------------

@pytest.mark.parametrize("factor,P,T,mode", [
    (1, 4, 1, "spatial"),             # fully spatial baseline
    (2, 2, 2, "hybrid"),
    (4, 1, 4, "temporal_accumulate"),
    (8, 1, 4, "temporal_accumulate"), # factor clamped to N
])
def test_npt_policy_by_factor(jedi_op_graph, factor, P, T, mode) -> None:
    fields = plan_folds(jedi_op_graph, factor=factor)
    relu = _by_op(jedi_op_graph, "ReLU")[0]
    assert (fields[relu]["lanes_P"], fields[relu]["temporal_steps_T"]) == (P, T)
    sr = _by_op(jedi_op_graph, "SumReduce")[0]
    assert fields[sr]["reduce_mode"] == mode


def test_npt_policy_by_lanes(jedi_op_graph: HGraph) -> None:
    fields = plan_folds(jedi_op_graph, lanes=1)
    relu = _by_op(jedi_op_graph, "ReLU")[0]
    assert (fields[relu]["lanes_P"], fields[relu]["temporal_steps_T"]) == (1, 4)


def test_plan_requires_exactly_one_knob(jedi_op_graph: HGraph) -> None:
    with pytest.raises(ValueError):
        plan_folds(jedi_op_graph)
    with pytest.raises(ValueError):
        plan_folds(jedi_op_graph, factor=2, lanes=2)
    with pytest.raises(ValueError):
        plan_folds(jedi_op_graph, factor=0)


# ---------- annotation: in place, validated, re-runnable ---------------------

def test_annotate_stamps_every_vertex_in_place(jedi_op_graph: HGraph) -> None:
    n_vertices = len(jedi_op_graph.vertices)
    n_edges = len(list(jedi_op_graph.edges))
    g = annotate_folds(jedi_op_graph, factor=2)
    assert g is jedi_op_graph                       # the SAME graph — no copy
    assert len(g.vertices) == n_vertices            # no structural change
    assert len(list(g.edges)) == n_edges
    for v in g.vertices:                            # every vertex annotated
        assert "parallelism_N" in g.pmap[v][FOLD_NS]


def test_annotate_validates_policy(jedi_op_graph: HGraph) -> None:
    for factor in (1, 2, 4):
        g = annotate_folds(jedi_op_graph, factor=factor)
        assert validate_fold_annotation(g) == []


def test_reannotation_replaces_previous_policy(jedi_op_graph: HGraph) -> None:
    """A DSE sweep re-annotates the same graph; each call fully replaces the
    previous factor's fields (including any stamped cost extras)."""
    g = annotate_folds(jedi_op_graph, factor=2)
    relu = _by_op(g, "ReLU")[0]
    g.pmap[relu][FOLD_NS]["alkaid_luts"] = 63.0     # simulate a cost stamp
    g = annotate_folds(g, factor=1)
    assert g.pmap[relu][FOLD_NS]["temporal_steps_T"] == 1
    assert "alkaid_luts" not in g.pmap[relu][FOLD_NS]   # fully replaced


# ---------- validation ------------------------------------------------------

def test_check_npt_legal_flags_bad_temporal_steps() -> None:
    g = HGraph()
    v = g.add_vx()
    g.pmap[v] = {"_type": "MatMul", "shape": [4, 3], "qint": _q(),
                 FOLD_NS: {
        "fold_axes": [0], "fold_group": 0,
        "parallelism_N": 4, "lanes_P": 2, "temporal_steps_T": 1,  # should be 2
    }}
    issues = check_npt_legal(g)
    assert any("temporal_steps_T" in i.message for i in issues)


def test_check_npt_legal_flags_lanes_exceeding_parallelism() -> None:
    g = HGraph()
    v = g.add_vx()
    g.pmap[v] = {"_type": "MatMul", "shape": [4, 3], "qint": _q(),
                 FOLD_NS: {
        "fold_axes": [0], "fold_group": 0,
        "parallelism_N": 4, "lanes_P": 8, "temporal_steps_T": 1,
    }}
    issues = check_npt_legal(g)
    assert any("outside [1, N" in i.message for i in issues)


def test_check_npt_legal_flags_zero_lanes() -> None:
    # (Replaces the retired pydantic ge=1 schema constraint.)
    g = HGraph()
    v = g.add_vx()
    g.pmap[v] = {"_type": "MatMul", "shape": [4, 3], "qint": _q(),
                 FOLD_NS: {
        "fold_axes": [0], "fold_group": 0,
        "parallelism_N": 4, "lanes_P": 0, "temporal_steps_T": 4,
    }}
    issues = check_npt_legal(g)
    assert issues, "lanes_P=0 must be rejected"


# ---------- analyses --------------------------------------------------------

def test_compute_instances_shows_folding_savings(jedi_op_graph: HGraph) -> None:
    # In-place annotation: measure each factor's metrics BEFORE re-annotating.
    annotate_folds(jedi_op_graph, factor=1)
    a = compute_instances(jedi_op_graph)
    annotate_folds(jedi_op_graph, factor=2)
    b = compute_instances(jedi_op_graph)
    # Spatial: no reuse. Folded: fewer physical instances, reuse_ratio > 1.
    assert a["reuse_ratio"] == 1.0
    assert b["physical_instances_folded"] < a["physical_instances_folded"]
    assert b["reuse_ratio"] > 1.0
    assert b["instances_saved"] > 0


def test_fold_summary_reports_one_group(jedi_op_graph: HGraph) -> None:
    g_fold = annotate_folds(jedi_op_graph, factor=2)
    summary = fold_summary(g_fold)
    assert summary["num_groups"] == 1
    (gid, info), = summary["groups"].items()
    assert info["N"] == 4 and info["P"] == 2 and info["T"] == 2
    assert info["axis"] == [0]
    assert len(info["reductions"]) == 1   # the SumReduce boundary


def test_latency_floor_tracks_temporal_steps(jedi_op_graph: HGraph) -> None:
    g_fold = annotate_folds(jedi_op_graph, lanes=1)
    floor = fold_latency_floor(g_fold)
    assert floor["max_temporal_steps"] == 4   # N=4, P=1


# ---------- Op-IR attachment (the "each IR owns its optimizations" story) ----

def test_fold_is_a_registered_op_ir_rewrite(jedi_op_graph: HGraph) -> None:
    """Folding is invocable as OP_IR.optimize('fold', g) — the spatial baseline
    — with auto-revalidation of Op-IR conformance (the fold namespace doesn't
    disturb the op slice)."""
    g = OP_IR.optimize("fold", jedi_op_graph)
    assert g is jedi_op_graph
    relu = _by_op(g, "ReLU")[0]
    assert g.pmap[relu][FOLD_NS]["temporal_steps_T"] == 1   # factor=1 baseline


def test_fold_analyses_registered_on_op_ir(jedi_op_graph: HGraph) -> None:
    annotate_folds(jedi_op_graph, factor=2)
    assert OP_IR.analyze("fold_summary", jedi_op_graph).metrics["num_groups"] == 1


# ---------- end-to-end ------------------------------------------------------

def test_end_to_end_nn_to_folded_op(jedi_nn_graph: HGraph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_nn_graph)
    g_fold = annotate_folds(g_op, factor=2)
    assert OP_IR.validate(g_fold).ok            # still a conformant Op-IR graph
    assert validate_fold_annotation(g_fold) == []
    assert fold_summary(g_fold)["num_groups"] == 1
