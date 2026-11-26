"""Scheduling as Op-IR's optimization (formerly Sched-IR — demoted like Fold-IR).

Ports the meaningful tests from test_sched_ir.py: algorithm behavior (ASAP
depth, list-scheduling caps), the causality validation, and the annotation
mechanics (same-graph stamping, re-annotation, Op-IR registration). The
schema-copy / lowering-isomorphism tests died with the ceremony they checked.
"""
from __future__ import annotations

import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from ir.op import OP_IR
from optimisation.schedulers import (
    SCHED_NS,
    annotate_schedule,
    asap_schedule,
    list_schedule,
    resource_class,
    resource_usage_per_slot,
    schedule_length,
    time_slot_histogram,
    validate_sched_annotation,
    weight_reuse_under_folding,
)


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


@pytest.fixture
def parallel_op_graph() -> HGraph:
    """Four independent Mul ops feeding one output-side Add tree — enough
    parallelism for resource caps to bite."""
    g = HGraph()

    def add(props):
        v = g.add_vx()
        g.pmap[v] = {**props, "qint": {"signed": True, "int_bits": 8,
                                               "frac_bits": 8}}
        return v

    xs = [add({"_type": "Const", "shape": [4], "role": "input"}) for _ in range(4)]
    ws = [add({"_type": "Const", "shape": [4], "role": "weight"}) for _ in range(4)]
    ms = []
    for x, w in zip(xs, ws):
        m = add({"_type": "Mul", "shape": [4]})
        g.add_edge(x, m); g.add_edge(w, m)
        ms.append(m)
    a1 = add({"_type": "Add", "shape": [4]})
    g.add_edge(ms[0], a1); g.add_edge(ms[1], a1)
    a2 = add({"_type": "Add", "shape": [4]})
    g.add_edge(ms[2], a2); g.add_edge(ms[3], a2)
    a3 = add({"_type": "Add", "shape": [4]})
    g.add_edge(a1, a3); g.add_edge(a2, a3)
    o = add({"_type": "Output", "shape": [4]})
    g.add_edge(a3, o)
    return g


# ---------- resource classes -------------------------------------------------

def test_resource_class_map() -> None:
    assert resource_class("MatMul") == "mul"
    assert resource_class("Add") == "add"
    assert resource_class("SumReduce") == "add"
    assert resource_class("ReLU") == "relu"
    assert resource_class("Const") is None
    assert resource_class("Output") is None
    assert resource_class("UnknownOp") is None


# ---------- validation -------------------------------------------------------

def test_validation_rejects_negative_time_slot(parallel_op_graph) -> None:
    g = annotate_schedule(parallel_op_graph)
    v = next(iter(g.vertices))
    g.pmap[v][SCHED_NS] = {"time_slot": -1}
    assert any("non-negative" in str(i) for i in validate_sched_annotation(g))


def test_validation_catches_causality_violation(parallel_op_graph) -> None:
    g = annotate_schedule(parallel_op_graph)
    # force a compute consumer to fire before its producer
    for s, t in g.edges:
        if g.pmap[t].get("_type") == "Add":
            g.pmap[t][SCHED_NS] = {"time_slot": 0}
            break
    assert any("must be <" in str(i) for i in validate_sched_annotation(g))


def test_validation_requires_coverage(parallel_op_graph) -> None:
    g = annotate_schedule(parallel_op_graph)
    v = next(iter(g.vertices))
    g.pmap[v][SCHED_NS] = {}
    assert any("missing time_slot" in str(i) for i in validate_sched_annotation(g))


# ---------- algorithms (unchanged semantics) ----------------------------------

def test_asap_gives_expected_depth_on_linear_chain(jedi_op_graph) -> None:
    sched = asap_schedule(jedi_op_graph)
    assert all(ts >= 0 for ts in sched.values())
    assert set(sched) == set(jedi_op_graph.vertices)
    depth = max(sched.values())
    assert depth >= 3          # JEDI has at least matmul->add->relu chains


def test_list_schedule_respects_mul_cap(parallel_op_graph) -> None:
    sched = list_schedule(parallel_op_graph, caps={"mul": 1})
    mul_slots = [sched[v] for v in parallel_op_graph.vertices
                 if parallel_op_graph.pmap[v].get("_type") == "Mul"]
    assert len(set(mul_slots)) == len(mul_slots), "muls must serialise under cap 1"


def test_list_schedule_no_shorter_than_asap(parallel_op_graph) -> None:
    asap_len = max(asap_schedule(parallel_op_graph).values())
    capped_len = max(list_schedule(parallel_op_graph, caps={"mul": 1}).values())
    assert capped_len >= asap_len


def test_list_schedule_folds_two_muls_into_two_slots(parallel_op_graph) -> None:
    sched = list_schedule(parallel_op_graph, caps={"mul": 2})
    mul_slots = [sched[v] for v in parallel_op_graph.vertices
                 if parallel_op_graph.pmap[v].get("_type") == "Mul"]
    assert len(set(mul_slots)) == 2


def test_list_schedule_rejects_zero_cap(parallel_op_graph) -> None:
    with pytest.raises(ValueError):
        list_schedule(parallel_op_graph, caps={"mul": 0})


# ---------- annotation mechanics ----------------------------------------------

def test_annotate_returns_same_graph_and_validates(jedi_op_graph) -> None:
    g = annotate_schedule(jedi_op_graph)
    assert g is jedi_op_graph                      # same graph, no copy
    assert validate_sched_annotation(g) == []
    # op slice untouched
    for v in g.vertices:
        assert "_type" in g.pmap[v]
        assert "time_slot" in g.pmap[v][SCHED_NS]


def test_reannotation_replaces_schedule(parallel_op_graph) -> None:
    g = annotate_schedule(parallel_op_graph)                 # asap
    asap_len = schedule_length(g)["schedule_length"]
    g = annotate_schedule(g, algorithm="list", caps={"mul": 1})
    capped_len = schedule_length(g)["schedule_length"]
    assert capped_len >= asap_len
    assert validate_sched_annotation(g) == []


def test_output_shares_predecessor_slot(jedi_op_graph) -> None:
    g = annotate_schedule(jedi_op_graph)
    for v in g.vertices:
        if g.pmap[v].get("_type") != "Output":
            continue
        preds = list(g.in_vx(v))
        assert g.pmap[v][SCHED_NS]["time_slot"] == \
            max(g.pmap[u][SCHED_NS]["time_slot"] for u in preds)


def test_registered_on_op_ir_profile(jedi_op_graph) -> None:
    assert "schedule" in OP_IR.rewrites
    g = OP_IR.optimize("schedule", jedi_op_graph)
    assert validate_sched_annotation(g) == []
    for name in ("schedule_length", "time_slot_histogram",
                 "resource_usage_per_slot", "weight_reuse_under_folding"):
        assert name in OP_IR.analyses


# ---------- analyses -----------------------------------------------------------

def test_analyses_run_on_annotated_graph(jedi_op_graph) -> None:
    g = annotate_schedule(jedi_op_graph)
    sl = schedule_length(g)
    assert sl["schedule_length"] >= 1
    hist = time_slot_histogram(g)
    assert hist["peak_ops_per_slot"] >= 1
    usage = resource_usage_per_slot(g)
    assert "mul" in usage["peak_per_class"]
    reuse = weight_reuse_under_folding(g)
    assert reuse["max_reuse"] >= 1
