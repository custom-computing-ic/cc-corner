"""Tests for the NN-IR profile."""
from __future__ import annotations

from heterograph import HGraph
from ir.nn import NN_IR, QInt


# ---------- schema ----------------------------------------------------------

def test_qint_total_bits() -> None:
    q = QInt(signed=True, int_bits=4, frac_bits=4)
    assert q.total_bits == 9


def test_nn_validate_clean(jedi_nn_graph) -> None:
    assert NN_IR.validate(jedi_nn_graph).ok


# ---------- structural rules ------------------------------------------------

def test_arity_rule_catches_extra_input(jedi_nn_graph) -> None:
    """A Dense layer with two inputs violates arity."""
    g = jedi_nn_graph.copy()
    dense_v = next(v for v in g.vertices
                   if g.pmap[v].get("_type") == "Dense")
    extra = g.add_vx()
    g.pmap[extra] = {"_type": "Input", "shape": [3],
                          "qint": {"signed": True, "int_bits": 4, "frac_bits": 4}}
    g.add_edge(extra, dense_v)
    rep = NN_IR.validate(g)
    assert not rep.ok
    assert any("Dense" in str(i) and "inputs" in str(i) for i in rep.errors)


def test_single_output_rule_catches_missing_output(qint_default) -> None:
    g = HGraph()
    inp = g.add_vx()
    g.pmap[inp] = {"_type": "Input", "shape": [2],
                        "qint": qint_default}
    relu = g.add_vx()
    g.pmap[relu] = {"_type": "ReLU", "qint": qint_default}
    g.add_edge(inp, relu)
    rep = NN_IR.validate(g)
    assert not rep.ok
    assert any("no Output" in str(i) for i in rep.errors)


# ---------- analyses --------------------------------------------------------

def test_layer_counts_matches_graph(jedi_nn_graph) -> None:
    rep = NN_IR.analyze("layer_counts", jedi_nn_graph)
    counts = rep.metrics["layer_counts"]
    assert counts == {"Input": 1, "Embedding": 1, "ReLU": 1,
                      "SumPool": 1, "Dense": 1, "Output": 1}


def test_count_params_jedi(jedi_nn_graph) -> None:
    """Embedding 2*3+3=9, Dense 3*2+2=8 → total 17."""
    rep = NN_IR.analyze("count_params", jedi_nn_graph)
    assert rep.metrics["total_params"] == 17


def test_bops_estimate_positive(jedi_nn_graph) -> None:
    """BOPs = params × in_bits × out_bits; should be >0 for a real network."""
    rep = NN_IR.analyze("bops_estimate", jedi_nn_graph)
    assert rep.metrics["total_bops"] > 0


def test_topology_kind_sequential(jedi_nn_graph) -> None:
    rep = NN_IR.analyze("topology_kind", jedi_nn_graph)
    assert rep.metrics["kind"] == "sequential"


def test_model_summary_has_per_layer_rows(jedi_nn_graph) -> None:
    rep = NN_IR.analyze("model_summary", jedi_nn_graph)
    layers = rep.metrics["layers"]
    # 6 NN-IR vertices, one row each
    assert len(layers) == 6
    # Embedding row has params and a valid out_shape
    emb = next(r for r in layers if r["op"] == "Embedding")
    assert emb["params"] == 9
    assert emb["out_shape"] == [4, 3]


# ---------- rewrites --------------------------------------------------------

def test_fold_batchnorm_removes_bn(jedi_nn_with_bn) -> None:
    """BN folding strips the BatchNorm vertex and preserves conformance."""
    before = len(jedi_nn_with_bn.vertices)
    g_folded = NN_IR.optimize("fold_batchnorm", jedi_nn_with_bn)
    after = len(g_folded.vertices)
    assert after == before - 1
    # no BN vertex remains
    assert not any(g_folded.pmap[v].get("_type") == "BatchNorm"
                   for v in g_folded.vertices)


def test_optimize_rejects_invariant_breaking_rewrite(jedi_nn_graph) -> None:
    """A buggy rewrite that drops Output should raise via auto-revalidation."""
    def _buggy(g: HGraph) -> HGraph:
        h = g.copy()
        out_v = next(v for v in h.vertices
                     if h.pmap[v].get("_type") == "Output")
        for u in list(h.in_vx(out_v)):
            h.rm_edge((u, out_v))
        h.rm_vx(out_v)
        return h

    NN_IR.rewrites["__buggy_test"] = _buggy
    try:
        import pytest
        with pytest.raises(RuntimeError, match="broke NN-IR conformance"):
            NN_IR.optimize("__buggy_test", jedi_nn_graph)
    finally:
        del NN_IR.rewrites["__buggy_test"]
