"""Tests for the IR framework primitives in ir_framework.py."""
from __future__ import annotations

import pytest

from ir.framework import (
    AnalysisReport,
    FullReport,
    Issue,
    Lowering,
    Profile,
    Severity,
    ValidationReport,
    VertexCommon,
)
from ir.nn import NN_IR


# ---------- Issue / ValidationReport ----------------------------------------

def test_issue_str_format() -> None:
    iss = Issue(Severity.ERROR, "vertex 3", "something is off")
    assert "[error]" in str(iss)
    assert "vertex 3" in str(iss)
    assert "something is off" in str(iss)


def test_validation_report_ok_when_empty() -> None:
    rep = ValidationReport(schema="X")
    assert rep.ok
    assert rep.errors == []
    assert "OK" in str(rep)


def test_validation_report_not_ok_with_errors() -> None:
    rep = ValidationReport(schema="X", issues=[
        Issue(Severity.ERROR, "graph", "broken"),
        Issue(Severity.WARNING, "graph", "fyi"),
    ])
    assert not rep.ok
    assert len(rep.errors) == 1
    assert "FAIL" in str(rep)


# ---------- Profile.validate ------------------------------------------------

def test_profile_validate_clean_graph(jedi_nn_graph) -> None:
    rep = NN_IR.validate(jedi_nn_graph)
    assert rep.ok, str(rep)


def test_profile_validate_catches_schema_error(jedi_nn_graph) -> None:
    dense_v = next(v for v in jedi_nn_graph.vertices
                   if jedi_nn_graph.pmap[v].get("_type") == "Dense")
    jedi_nn_graph.pmap[dense_v]["in_features"] = -1   # invalid
    rep = NN_IR.validate(jedi_nn_graph)
    assert not rep.ok
    assert any("in_features" in str(i) for i in rep.errors)


# ---------- Profile.analyze / report ---------------------------------------

def test_profile_analyze_returns_analysis_report(jedi_nn_graph) -> None:
    rep = NN_IR.analyze("layer_counts", jedi_nn_graph)
    assert isinstance(rep, AnalysisReport)
    assert rep.name == "layer_counts"
    assert "layer_counts" in rep.metrics


def test_profile_analyze_raises_for_unknown_name(jedi_nn_graph) -> None:
    with pytest.raises(KeyError):
        NN_IR.analyze("does_not_exist", jedi_nn_graph)


def test_profile_analyze_raises_for_invalid_graph(jedi_nn_graph) -> None:
    bad = jedi_nn_graph.copy()
    dense_v = next(v for v in bad.vertices
                   if bad.pmap[v].get("_type") == "Dense")
    bad.pmap[dense_v]["in_features"] = -1
    with pytest.raises(RuntimeError):
        NN_IR.analyze("layer_counts", bad)


def test_profile_report_bundles_all_analyses(jedi_nn_graph) -> None:
    rep = NN_IR.report(jedi_nn_graph)
    assert isinstance(rep, FullReport)
    assert rep.ok
    # all registered analyses ran
    assert set(rep.analyses.keys()) == set(NN_IR.analyses.keys())


def test_profile_report_skips_analyses_on_invalid(jedi_nn_graph) -> None:
    bad = jedi_nn_graph.copy()
    dense_v = next(v for v in bad.vertices
                   if bad.pmap[v].get("_type") == "Dense")
    bad.pmap[dense_v]["in_features"] = -1
    rep = NN_IR.report(bad)
    assert not rep.ok
    assert rep.analyses == {}


# ---------- Lowering (basic shape) ------------------------------------------

def test_lowering_invalid_input_raises(jedi_nn_graph) -> None:
    from lower.nn_to_op import LOWER_NN_TO_OP
    bad = jedi_nn_graph.copy()
    dense_v = next(v for v in bad.vertices
                   if bad.pmap[v].get("_type") == "Dense")
    bad.pmap[dense_v]["in_features"] = -1
    with pytest.raises(RuntimeError, match="does not conform to NN-IR"):
        LOWER_NN_TO_OP.run(bad)


# ---------- VertexCommon pydantic mixin -----------------------------------

def test_with_provenance_defaults_to_none() -> None:
    class Foo(VertexCommon):
        x: int = 0
    assert Foo().provenance is None


def test_with_provenance_accepts_int() -> None:
    class Foo(VertexCommon):
        x: int = 0
    assert Foo(provenance=42).provenance == 42
