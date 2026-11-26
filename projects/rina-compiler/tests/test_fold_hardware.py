"""Tests for Hardware-IR metadata: binding, live ranges, storage, muxing (Stage 5)."""
from __future__ import annotations

import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.plan import annotate_folds
from optimisation.hardware import ResourceBinding, hardware_report


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


def _fold(g, factor=None, lanes=None):
    return annotate_folds(g, factor=factor, lanes=lanes)


# ---------- binding ---------------------------------------------------------

def test_binding_one_resource_per_compute_vertex(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, factor=2)
    rep = hardware_report(g)
    compute = [v for v in g.vertices
               if g.pmap[v].get("_type") in ("MatMul", "Add", "ReLU", "SumReduce")]
    assert len(rep.bindings) == len(compute)
    assert all(isinstance(b, ResourceBinding) for b in rep.bindings.values())


def test_binding_records_fold_policy(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, lanes=1)   # grouped region N=4, P=1, T=4
    rep = hardware_report(g)
    relu = next(v for v in g.vertices if g.pmap[v].get("_type") == "ReLU")
    b = rep.bindings[f"r{relu}"]
    assert (b.lanes_P, b.temporal_steps_T) == (1, 4)
    assert len(b.task_ids) == 4         # one task per temporal step


# ---------- live ranges + storage -------------------------------------------

def test_live_ranges_well_formed(jedi_op_graph) -> None:
    rep = hardware_report(_fold(jedi_op_graph, factor=2))
    assert rep.live_ranges
    for lr in rep.live_ranges:
        assert lr.last_use >= lr.born
        assert lr.width_bits >= 0
    assert rep.peak_live_values >= 1
    assert rep.peak_live_bits >= rep.peak_live_values  # >=1 bit each on the peak set


# ---------- muxing: the storage-axis cost of folding ------------------------

def test_spatial_design_needs_no_muxing(jedi_op_graph) -> None:
    """factor=1 => T=1 everywhere => no temporal reuse => no input muxes."""
    rep = hardware_report(_fold(jedi_op_graph, factor=1))
    assert rep.mux_bits == 0


def test_folding_introduces_muxing(jedi_op_graph) -> None:
    """Reusing lanes over T>1 steps forces T:1 input muxes."""
    mux1 = hardware_report(_fold(jedi_op_graph, factor=1)).mux_bits
    mux2 = hardware_report(_fold(jedi_op_graph, factor=2)).mux_bits
    mux4 = hardware_report(_fold(jedi_op_graph, lanes=1)).mux_bits
    assert mux1 == 0
    assert mux4 > mux2 > mux1          # more temporal reuse => more muxing


# ---------- end-to-end ------------------------------------------------------

def test_metrics_shape(jedi_nn_graph) -> None:
    g = annotate_folds(LOWER_NN_TO_OP.run(jedi_nn_graph), factor=2)
    m = hardware_report(g).metrics()
    assert set(m) == {"num_resources", "num_live_values", "peak_live_values",
                      "peak_live_bits", "mux_bits"}
    assert all(isinstance(v, int) for v in m.values())
