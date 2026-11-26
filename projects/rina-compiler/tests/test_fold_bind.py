"""Tests for the binding / physical-realisation layer (Stage 6, fold_bind.py).

The Stage-0 acceptance goal: prove the lane->PE binding, mux schedule, register
allocation and FSM are *derivable and valid* on real fold-annotated JEDI Op-IR
graphs across fold factors — the metadata a folded RTL emitter consumes.
"""
from __future__ import annotations

import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.plan import FOLD_NS, annotate_folds
from optimisation.hardware import hardware_report
from optimisation.bind import (
    LaneAssignment,
    binding_report,
    validate_binding,
)


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


def _fold(g, factor=None, lanes=None):
    return annotate_folds(g, factor=factor, lanes=lanes)


# ---------- lane binding is complete and exact ------------------------------

@pytest.mark.parametrize("factor,lanes", [(1, None), (2, None), (None, 1)])
def test_binding_validates_on_jedi(jedi_op_graph, factor, lanes) -> None:
    g = _fold(jedi_op_graph, factor=factor, lanes=lanes)
    rep = binding_report(g)
    v = validate_binding(g, rep)
    assert v.ok, str(v)


def test_every_logical_lane_bound_exactly_once(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, lanes=1)          # N=4, P=1, T=4 in the grouped region
    rep = binding_report(g)
    for la in rep.lane_assignments.values():
        flat = [l for row in la.slots for l in row if l is not None]
        assert sorted(flat) == list(range(la.parallelism_N))
        assert len(la.slots) == la.temporal_steps_T
        assert all(len(row) == la.lanes_P for row in la.slots)


def test_cyclic_policy_maps_block_per_step(jedi_op_graph) -> None:
    """Step s must hold the contiguous logical block [s*P, s*P+P)."""
    g = _fold(jedi_op_graph, factor=2)
    rep = binding_report(g)
    for la in rep.lane_assignments.values():
        P = la.lanes_P
        for s, row in enumerate(la.slots):
            for p, ell in enumerate(row):
                if ell is not None:
                    assert ell == s * P + p


# ---------- muxing / control degenerate correctly at T=1 --------------------

def test_spatial_design_has_no_muxes_or_state(jedi_op_graph) -> None:
    """factor=1 => T=1 everywhere => no select lines, no FSM state bits."""
    g = _fold(jedi_op_graph, factor=1)
    rep = binding_report(g)
    assert all(m.sel_bits == 0 for m in rep.mux_selects.values())
    assert all(f.state_bits == 0 for f in rep.fsms.values())
    for la in rep.lane_assignments.values():
        assert la.temporal_steps_T == 1
        assert la.pad_lanes == 0


def test_folding_creates_select_lines(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, lanes=1)          # T=4 in the folded group
    rep = binding_report(g)
    assert any(m.sel_bits > 0 for m in rep.mux_selects.values())
    assert any(f.state_bits > 0 for f in rep.fsms.values())


# ---------- register allocation covers peak pressure ------------------------

def test_register_file_covers_peak_pressure(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, factor=2)
    hw = hardware_report(g)
    rep = binding_report(g, hw=hw)
    assert len(rep.register_file) >= hw.peak_live_values
    # allocation is not wasteful: never more slots than distinct live values
    assert len(rep.register_file) <= len(hw.live_ranges)


def test_slot_sharing_has_no_overlap(jedi_op_graph) -> None:
    """Two tokens sharing a physical register must have disjoint live ranges."""
    g = _fold(jedi_op_graph, lanes=1)
    hw = hardware_report(g)
    rep = binding_report(g, hw=hw)
    span = {lr.token: (lr.born, lr.last_use) for lr in hw.live_ranges}
    for slot in rep.register_file:
        spans = sorted(span[t] for t in slot.tokens if t in span)
        for (b0, e0), (b1, e1) in zip(spans, spans[1:]):
            assert b1 >= e0, f"slot {slot.slot_id} overlap: [{b0},{e0}) & [{b1},{e1})"


# ---------- fsm ties to the fold groups -------------------------------------

def test_fsm_state_matches_group_T(jedi_op_graph) -> None:
    g = _fold(jedi_op_graph, lanes=1)
    rep = binding_report(g)
    for fsm in rep.fsms.values():
        for rid in fsm.member_resources:
            assert rep.lane_assignments[rid].temporal_steps_T <= fsm.temporal_steps_T


# ---------- metrics ---------------------------------------------------------

def test_metrics_shape(jedi_nn_graph) -> None:
    g = annotate_folds(LOWER_NN_TO_OP.run(jedi_nn_graph), factor=2)
    m = binding_report(g).metrics()
    assert set(m) == {"num_resources", "num_muxed_ports", "num_register_slots",
                      "register_bits", "num_fsms", "max_state_bits"}
    assert all(isinstance(v, int) for v in m.values())
