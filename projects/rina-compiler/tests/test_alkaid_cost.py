"""Tests for the Alkaid cost oracle (Stage 4).

Split into pure-unit tests (quantisation, representative kernels, area formula,
cost-fn dispatch — no Alkaid needed) and integration tests gated on the alkaid
venv being importable (real `cmvm_solve` calls).
"""
from __future__ import annotations

import numpy as np
import pytest
from heterograph import HGraph

from lower.nn_to_op import LOWER_NN_TO_OP
from optimisation.plan import FOLD_NS, annotate_folds, validate_fold_annotation
from emit.alkaid_cost import (
    AlkaidCostModel,
    CostRecord,
    alkaid_cost_fn,
    annotate_alkaid_cost,
    qint_to_interval,
    quantize_to_grid,
    real_area_luts,
    representative_kernel,
)


@pytest.fixture
def jedi_op_graph(jedi_nn_graph: HGraph) -> HGraph:
    return LOWER_NN_TO_OP.run(jedi_nn_graph)


def _q(signed=True, int_bits=4, frac_bits=4) -> dict:
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


# ---------- pure-unit: quantisation -----------------------------------------

def test_qint_to_interval_signed_matches_kif() -> None:
    # KIF (k=1,i=2,f=3): step 1/8, range [-4, 3.875] (thesis example).
    assert qint_to_interval(_q(True, 2, 3)) == (-4.0, 3.875, 0.125)


def test_qint_to_interval_unsigned_starts_at_zero() -> None:
    lo, hi, step = qint_to_interval(_q(False, 2, 3))
    assert lo == 0.0 and step == 0.125 and hi == pytest.approx(3.875)


def test_quantize_to_grid_rounds_and_clamps() -> None:
    q = _q(True, 3, 3)                       # step 1/8, range [-8, 7.875]
    w = np.array([[0.1, 4.4564, -100.0, 2.0]], dtype=np.float32)
    gk = quantize_to_grid(w, q)
    step = 0.125
    assert np.allclose(gk / step, np.round(gk / step))   # on the grid
    assert gk.max() <= 7.875 and gk.min() >= -8.0        # clamped to range
    assert gk[0, 0] == pytest.approx(0.125)              # 0.1 -> nearest grid


def test_quantize_to_grid_is_idempotent_on_representative() -> None:
    q = _q(True, 0, 6)
    k = representative_kernel([4, 8], q)     # already on grid
    assert np.array_equal(k, quantize_to_grid(k, q))


def test_representative_kernel_shape_grid_and_determinism() -> None:
    q = _q(True, 2, 3)
    k1 = representative_kernel([4, 3], q)
    k2 = representative_kernel([4, 3], q)
    assert k1.shape == (4, 3)
    assert np.array_equal(k1, k2)                    # deterministic
    lo, hi, step = qint_to_interval(q)
    assert (k1 >= lo).all() and (k1 <= hi).all()     # in range
    assert np.allclose(k1 / step, np.round(k1 / step))  # on the grid


# ---------- pure-unit: area + cost-fn dispatch ------------------------------

def test_real_area_multiplies_luts_by_lanes(jedi_op_graph) -> None:
    g = annotate_folds(jedi_op_graph, factor=2)
    # Hand-stamp a MatMul as if the oracle had run.
    mm = next(v for v in g.vertices
              if g.pmap[v].get("_type") == "MatMul"
              and g.pmap[v][FOLD_NS].get("lanes_P", 1) > 1)
    g.pmap[mm][FOLD_NS]["alkaid_luts"] = 100.0
    P = g.pmap[mm][FOLD_NS]["lanes_P"]
    assert real_area_luts(g) == 100.0 * P


def test_cost_fn_prefers_real_latency_else_proxy() -> None:
    real = {"_type": "MatMul", "alkaid_latency": 7}
    assert alkaid_cost_fn(real) == (7, 1)
    proxy = {"_type": "MatMul"}          # no annotation -> proxy (3, 1)
    assert alkaid_cost_fn(proxy) == (3, 1)
    assert alkaid_cost_fn({"_type": "ReLU"}) == (1, 1)


def test_cost_writes_persist_on_live_fold_slice(jedi_op_graph) -> None:
    """Regression for the read/write split: the merged op+fold view is a COPY,
    so cost stamps must go through the live fold slice — a write through the
    merged view would vanish silently. (Replaces the retired Fold-IR pydantic
    schema test: cost fields are now optional keys on the fold annotation.)"""
    g = annotate_folds(jedi_op_graph, factor=2)
    mm = next(v for v in g.vertices
              if g.pmap[v].get("_type") == "MatMul")
    assert "alkaid_luts" not in g.pmap[mm][FOLD_NS]      # unset until annotated
    merged = {**g.pmap[mm], **g.pmap[mm][FOLD_NS]}
    merged["alkaid_luts"] = 1.0                           # write to the copy...
    assert "alkaid_luts" not in g.pmap[mm][FOLD_NS]      # ...does NOT persist
    g.pmap[mm][FOLD_NS]["alkaid_luts"] = 63.0            # live-slice write does
    assert g.pmap[mm][FOLD_NS]["alkaid_luts"] == 63.0
    assert validate_fold_annotation(g) == []             # policy unaffected


def test_model_reports_unavailable_for_bad_path() -> None:
    m = AlkaidCostModel(alkaid_python="/nonexistent/python")
    assert m.available() is False
    with pytest.raises(RuntimeError):
        m.cost_kernel(np.zeros((4, 3), dtype=np.float32))


# ---------- integration (needs the alkaid venv) -----------------------------

_ALKAID = AlkaidCostModel()
_needs_alkaid = pytest.mark.skipif(
    not _ALKAID.available(),
    reason="alkaid venv not importable; skipping real cmvm_solve integration",
)


@_needs_alkaid
def test_cmvm_solve_returns_positive_cost() -> None:
    K = representative_kernel([4, 3], _q(True, 2, 3))
    rec = _ALKAID.cost_kernel(K, [qint_to_interval(_q(True, 2, 3))] * 4)
    assert isinstance(rec, CostRecord)
    assert rec.luts > 0 and rec.latency >= 1


@_needs_alkaid
def test_gridding_removes_continuous_float_blowup() -> None:
    """The calibration fix: a continuous-float kernel over-counts; gridding it
    to a fixed-point qint drops the cost by roughly an order of magnitude."""
    rng = np.random.default_rng(0)
    cont = (rng.standard_normal((3, 64)) * 2.0).astype(np.float32)   # continuous
    q = _q(True, 3, 3)
    iq = [qint_to_interval(_q(True, 0, 7))] * 3
    raw_cost = _ALKAID.cost_kernel(cont, iq).luts
    grid_cost = _ALKAID.cost_kernel(quantize_to_grid(cont, q), iq).luts
    assert grid_cost < raw_cost / 3, f"gridding did not calibrate: {raw_cost} -> {grid_cost}"


@_needs_alkaid
def test_annotate_stamps_real_matmul_cost(jedi_op_graph) -> None:
    g = annotate_folds(jedi_op_graph, factor=2)
    annotate_alkaid_cost(g, _ALKAID)
    matmuls = [g.pmap[v][FOLD_NS] for v in g.vertices
               if g.pmap[v].get("_type") == "MatMul"]
    assert matmuls and all(m["alkaid_luts"] is not None for m in matmuls)
    assert validate_fold_annotation(g) == []   # annotation preserved the policy


@_needs_alkaid
def test_real_cost_explore_produces_frontier(jedi_op_graph) -> None:
    from emit.alkaid_cost import alkaid_explore
    result = alkaid_explore(jedi_op_graph)
    assert result["points"] and result["frontier"]
    # Real LUT area strictly decreases as we fold harder (fewer lanes).
    areas = [p.area for p in sorted(result["points"], key=lambda p: p.factor)]
    assert areas == sorted(areas, reverse=True)
    assert all(a > 0 for a in areas)
