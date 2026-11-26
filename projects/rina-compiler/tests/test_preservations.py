"""Tests for cross-IR preservation invariants."""
from __future__ import annotations

import pytest
from heterograph import HGraph

from ir.framework import Issue, Lowering
from ir.nn import NN_IR
from ir.op import OP_IR
from lower.nn_to_op import LOWER_NN_TO_OP
from preservation.structural import (
    preserve_input_count,
    preserve_output_count,
    preserve_qint_at_outputs,
    preserve_provenance,
    make_preservations,
)


# ---------- happy path on the real lowering ---------------------------------

def test_all_invariants_pass_on_real_lowering(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.fn(jedi_nn_graph)
    issues = []
    for ns_pair in [("nn", "op")]:
        issues += preserve_input_count(jedi_nn_graph, g_op, *ns_pair)
        issues += preserve_output_count(jedi_nn_graph, g_op, *ns_pair)
        issues += preserve_qint_at_outputs(jedi_nn_graph, g_op, *ns_pair)
        issues += preserve_provenance(jedi_nn_graph, g_op, *ns_pair)
    assert issues == []


# ---------- input count -----------------------------------------------------

def test_input_count_violation_caught(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.fn(jedi_nn_graph)
    # Add a phantom Input on the dst side that doesn't exist on src
    rogue = g_op.add_vx()
    g_op.pmap[rogue] = {"_type": "Const", "role": "input", "shape": [99],
                        "qint": {"signed": True, "int_bits": 4, "frac_bits": 4}}
    issues = preserve_input_count(jedi_nn_graph, g_op, "nn", "op")
    assert any("input element count" in i.message for i in issues)


# ---------- provenance ------------------------------------------------------

def test_provenance_violation_caught(jedi_nn_graph) -> None:
    g_op = LOWER_NN_TO_OP.fn(jedi_nn_graph)
    # null out provenance on one vertex
    v0 = next(iter(g_op.vertices))
    g_op.pmap[v0]["provenance"] = None
    issues = preserve_provenance(jedi_nn_graph, g_op, "nn", "op")
    assert any("missing provenance" in i.message for i in issues)


def test_dropped_source_caught() -> None:
    """If a source vertex is silently dropped during lowering, provenance
    check should flag it."""
    # build a NN graph
    g = HGraph()
    QINT = {"signed": True, "int_bits": 4, "frac_bits": 4}
    inp = g.add_vx()
    g.pmap[inp] = {"nn": {"_type": "Input", "shape": [2], "qint": QINT}}
    d   = g.add_vx()
    g.pmap[d] = {"nn": {"_type": "Dense", "in_features": 2,
                        "out_features": 2, "has_bias": False, "qint": QINT}}
    out = g.add_vx()
    g.pmap[out] = {"nn": {"_type": "Output", "qint": QINT}}
    g.add_edge(inp, d); g.add_edge(d, out)
    # dst graph: only one vertex with provenance pointing to inp; d is "dropped"
    d_op = HGraph()
    v = d_op.add_vx()
    d_op.pmap[v] = {"op": {"_type": "Const", "shape": [2], "role": "input",
                            "qint": QINT, "provenance": inp}}
    issues = preserve_provenance(g, d_op, "nn", "op")
    assert any("silently dropped" in i.message for i in issues)


# ---------- broken lowering raises via Lowering.run -------------------------

def test_broken_lowering_raises_via_preservations(jedi_nn_graph) -> None:
    """A Lowering whose fn drops provenance fails on preservation check."""
    def _broken_fn(g_in: HGraph) -> HGraph:
        out = LOWER_NN_TO_OP.fn(g_in)
        first = next(iter(out.vertices))
        out.pmap[first]["provenance"] = None
        return out

    broken = Lowering(
        name="broken",
        src=NN_IR, dst=OP_IR, fn=_broken_fn,
        preservations=make_preservations("nn", "op"),
    )
    with pytest.raises(RuntimeError, match="preservation issue"):
        broken.run(jedi_nn_graph)
