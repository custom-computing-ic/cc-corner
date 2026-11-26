"""Graphite ingests + folds the branching interaction block (the QAdd residual
+ aggregate branch), not just a linear chain. This is the frontend-generality
step toward folding the *actual* JEDI-linear architecture rather than a
linearised backbone surrogate.
"""
from __future__ import annotations

import pytest
from heterograph import HGraph

from ir.nn import NN_IR, broadcast_shapes
from ir.op import OP_IR
from optimisation.plan import FOLD_NS, annotate_folds
from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.scheduler import schedule
from optimisation.dse import explore_with_budget, sweep


# ---------- broadcast + NN-IR ------------------------------------------------

def test_broadcast_shapes() -> None:
    assert broadcast_shapes([[4, 8], [8]]) == [4, 8]     # summary over particles
    assert broadcast_shapes([[4, 8], [4, 8]]) == [4, 8]
    assert broadcast_shapes([[8], []]) == [8]


def test_branching_graph_validates(jedi_interaction_nn_graph: HGraph) -> None:
    assert NN_IR.validate(jedi_interaction_nn_graph).ok


def test_topology_is_branching_and_convergent(jedi_interaction_nn_graph: HGraph) -> None:
    kind = NN_IR.analyze("topology_kind", jedi_interaction_nn_graph).metrics
    assert kind["branching_vertices"] >= 1     # emb0 splits
    assert kind["convergent_vertices"] >= 1    # Add rejoins
    assert "branching" in kind["kind"]


# ---------- lowering through the branch -------------------------------------

def test_lowers_to_valid_op_ir_with_preservations(jedi_interaction_nn_graph: HGraph) -> None:
    # .run() applies the full preservation gate (incl. input/output counts,
    # qint, provenance) through the diamond topology.
    g_op = LOWER_NN_TO_OP.run(jedi_interaction_nn_graph)
    assert OP_IR.validate(g_op).ok
    # The residual QAdd survives as an Op-IR Add with a broadcast [4,8] shape.
    resid = [v for v in g_op.vertices
             if g_op.pmap[v].get("_type") == "Add"
             and g_op.pmap[v].get("shape") == [4, 8]]
    assert resid, "residual Add (broadcast join) not found in Op-IR"


# ---------- folding through the branch --------------------------------------

def test_residual_add_joins_the_per_particle_fold_group(jedi_interaction_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_interaction_nn_graph)
    g_fold = annotate_folds(g_op, factor=2)   # N=4 -> P=2, T=2
    # The broadcast-join Add (shape [4,8]) folds with the per-particle stream.
    resid = next(v for v in g_fold.vertices
                 if g_fold.pmap[v].get("_type") == "Add"
                 and g_fold.pmap[v].get("shape") == [4, 8])
    fs = g_fold.pmap[resid][FOLD_NS]
    assert fs["fold_group"] is not None and fs["parallelism_N"] == 4
    # The two SumPool->SumReduce boundaries (aggregate + final) reduce the axis.
    reduces = [g_fold.pmap[v][FOLD_NS] for v in g_fold.vertices
               if g_fold.pmap[v].get("_type") == "SumReduce"]
    assert len(reduces) == 2


def test_scheduler_handles_the_diamond(jedi_interaction_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_interaction_nn_graph)
    g_fold = annotate_folds(g_op, factor=2)
    sched = schedule(g_fold)          # token scheduler must resolve the branch/join
    assert sched.length > 0
    # every task's inputs are ready before it starts (causality across the join)
    ready = {tok: st.end for st in sched.tasks.values() for tok in st.task.output_tokens}
    for st in sched.tasks.values():
        for tok in st.task.input_tokens:
            assert st.start >= ready[tok]


def test_fold_to_fit_on_branching_model(jedi_interaction_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.run(jedi_interaction_nn_graph)
    pts = sweep(g_op)
    unrolled = next(p for p in pts if p.factor == 1).area
    smallest = min(p.area for p in pts)
    r = explore_with_budget(g_op, area_budget=(unrolled + smallest) // 2)
    assert r.feasible and r.chosen.area <= r.area_budget


# ---------- the branch is what the linear importer could not express --------

def test_add_requires_two_inputs() -> None:
    g = HGraph()
    inp = g.add_vx(); g.pmap[inp] = {"_type": "Input", "shape": [4, 3],
                                             "qint": {"signed": True, "int_bits": 4, "frac_bits": 4}}
    bad = g.add_vx(); g.pmap[bad] = {"_type": "Add",
                                            "qint": {"signed": True, "int_bits": 3, "frac_bits": 6}}
    g.add_edge(inp, bad)   # only one input -> arity violation
    rep = NN_IR.validate(g)
    assert not rep.ok and any("Add requires 2 inputs" in i.message for i in rep.issues)
