"""Tests for constant folding and DCE on Arch-IR.

Same gate as fusion/CSE: bit-exactness (``evaluate_arch`` before == after) plus
framework conformance. Folding must skip Quantize/Lookup (RND-vs-truncation
ambiguity) and non-representable results; DCE must keep every Input (positional
``inp_shifts`` / external ``buf_idx``) and everything reachable from outputs.
"""
from __future__ import annotations

import numpy as np
from heterograph import HGraph
from ir.framework import stamp

from ir.arch import ARCH_IR, _const_props
from lower.nn_to_op import LOWER_NN_TO_OP
from lower.op_to_arch import LOWER_OP_TO_ARCH
from emit.alkaid import evaluate_arch


def _q(signed: bool, int_bits: int, frac_bits: int) -> dict:
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


def _n_inputs(g: HGraph) -> int:
    return sum(1 for v in g.vertices if g.pmap[v].get("_type") == "Input")


def _eval_many(g: HGraph, n_trials: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = _n_inputs(g)
    return np.stack([evaluate_arch(g, np.round(rng.uniform(-3, 3, n) * 16) / 16)
                     for _ in range(n_trials)])


def _counts(g: HGraph) -> dict:
    return ARCH_IR.analyze("op_counts", g).metrics["op_counts"]


class _B:
    def __init__(self) -> None:
        self.g = HGraph()

    def v(self, **props) -> int:
        vid = self.g.add_vx()
        props["_type"] = props.pop("op_type")
        self.g.pmap[vid] = {**props, "provenance": None}
        return vid

    def e(self, s: int, t: int, port: int | None = None) -> None:
        self.g.add_edge(s, t)
        if port is not None:
            self.g.pmap[(s, t)] = {"port": port}

    def finish(self, outputs: list[int], n_in: int) -> HGraph:
        self.g.pmap["arch"] = {"spec_version": 0, "inp_shifts": [0] * n_in,
                           "outputs": [{"vertex_id": o, "shift": 0, "neg": False}
                                       for o in outputs]}
        stamp(self.g, ARCH_IR)
        assert ARCH_IR.validate(self.g).ok, ARCH_IR.validate(self.g)
        return self.g


# ---------- _const_props ------------------------------------------------------

def test_const_props_zero_workaround() -> None:
    cq, qiv = _const_props(0.0)
    assert qiv == [0.0, 3.0, 1.0]            # documented zero-width-wire fix
    assert cq == {"signed": False, "int_bits": 2, "frac_bits": 0}


def test_const_props_wide_frac() -> None:
    # product of two f16 values: needs f32, beyond _q_value's 16-frac cap
    v = 2.0 ** -32
    cq, qiv = _const_props(v)
    assert cq["frac_bits"] == 32
    assert qiv == [v, v, v]


def test_const_props_rejects_overflow() -> None:
    assert _const_props(2.0 ** 40) is None    # payload > int32


# ---------- constant folding --------------------------------------------------

def test_folds_addsub_of_consts_bit_exact() -> None:
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    c0 = b.v(op_type="Const", value=0.75, qint=_q(False, 1, 2))
    c1 = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    s = b.v(op_type="AddSub", sign=-1, shift=1, qint=_q(True, 2, 2))  # 0.75 - 0.5*2 = -0.25
    b.e(c0, s, 0); b.e(c1, s, 1)
    m = b.v(op_type="Mul", qint=_q(True, 7, 6))
    b.e(x, m, 0); b.e(s, m, 1)
    g = b.finish([m], n_in=1)

    h = ARCH_IR.optimize("fold_constants", g)
    consts = {h.pmap[v]["value"] for v in h.vertices
              if h.pmap[v]["_type"] == "Const"}
    assert -0.25 in consts                    # the folded value
    assert _counts(h).get("AddSub", 0) == 0   # the op is gone
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_fold_cascades_in_one_pass() -> None:
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    c0 = b.v(op_type="Const", value=1.5, qint=_q(False, 1, 1))
    c1 = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    s1 = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(False, 2, 1))   # 2.0
    b.e(c0, s1, 0); b.e(c1, s1, 1)
    s2 = b.v(op_type="AddSub", sign=-1, shift=0, qint=_q(True, 3, 1))   # 2.0-0.5=1.5
    b.e(s1, s2, 0); b.e(c1, s2, 1)
    r = b.v(op_type="ReLU", negate=False, qint=_q(False, 3, 1))         # 1.5
    b.e(s2, r)
    a = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 6, 4))
    b.e(x, a, 0); b.e(r, a, 1)
    g = b.finish([a], n_in=1)

    h = ARCH_IR.optimize("fold_constants", g)
    # whole const subtree folded to one live Const feeding the AddSub with x
    assert _counts(h).get("ReLU", 0) == 0
    assert _counts(h)["AddSub"] == 1
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_fold_zero_result_uses_workaround_interval() -> None:
    # two distinct 0.5 Consts (HGraph forbids parallel edges) subtracting to 0
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    ca = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    cb = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    s = b.v(op_type="AddSub", sign=-1, shift=0, qint=_q(True, 2, 1))    # 0.5-0.5=0
    b.e(ca, s, 0); b.e(cb, s, 1)
    a = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 6, 4))
    b.e(x, a, 0); b.e(s, a, 1)
    g = b.finish([a], n_in=1)

    h = ARCH_IR.optimize("fold_constants", g)
    zeros = [v for v in h.vertices if h.pmap[v]["_type"] == "Const"
             and h.pmap[v]["value"] == 0.0]
    assert zeros and h.pmap[zeros[0]]["qiv"] == [0.0, 3.0, 1.0]
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_does_not_fold_quantize() -> None:
    b = _B()
    c = b.v(op_type="Const", value=0.75, qint=_q(False, 1, 2))
    q = b.v(op_type="Quantize", negate=False, qint=_q(False, 1, 1))
    b.e(c, q)
    g = b.finish([q], n_in=0)
    h = ARCH_IR.optimize("fold_constants", g)
    assert _counts(h).get("Quantize", 0) == 1    # RND-vs-trunc: left alone


def test_fold_addconst_of_const() -> None:
    b = _B()
    c = b.v(op_type="Const", value=0.25, qint=_q(False, 1, 2))
    ac = b.v(op_type="AddConst", constant=3, qint=_q(False, 2, 2))  # +3*2^-2=0.75
    b.e(c, ac)
    g = b.finish([ac], n_in=0)
    h = ARCH_IR.optimize("fold_constants", g)
    vals = {h.pmap[v]["value"] for v in h.vertices
            if h.pmap[v]["_type"] == "Const"}
    assert 1.0 in vals
    assert _counts(h).get("AddConst", 0) == 0


# ---------- DCE ---------------------------------------------------------------

def test_dce_drops_dead_chain_keeps_inputs() -> None:
    b = _B()
    x0 = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    x1 = b.v(op_type="Input", buf_idx=1, qint=_q(True, 4, 4))     # dead input
    c = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    live = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 6, 4))
    b.e(x0, live, 0); b.e(c, live, 1)
    # dead chain: x1 * const2, feeds nothing
    c2 = b.v(op_type="Const", value=1.5, qint=_q(False, 1, 1))
    dead = b.v(op_type="Mul", qint=_q(True, 6, 5))
    b.e(x1, dead, 0); b.e(c2, dead, 1)
    g = b.finish([live], n_in=2)

    # the analysis reports the dead Input too; the PASS keeps it (removal
    # policy is the pass's concern, reporting is the analysis's)
    pot = ARCH_IR.analyze("dead_code", g).metrics
    assert pot["dead_by_op"] == {"Const": 1, "Input": 1, "Mul": 1}
    assert pot["dead_total"] == 3

    h = ARCH_IR.optimize("dce", g)
    counts = _counts(h)
    assert counts["Input"] == 2                # dead Input KEPT (inp_shifts)
    assert counts.get("Mul", 0) == 0           # dead chain gone
    assert counts.get("Const", 0) == 1         # only the live const remains
    assert len(h.pmap["arch"]["inp_shifts"]) == 2  # positional contract intact
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_dce_noop_on_fully_live_graph() -> None:
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    c = b.v(op_type="Const", value=0.5, qint=_q(False, 1, 1))
    s = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 6, 4))
    b.e(x, s, 0); b.e(c, s, 1)
    g = b.finish([s], n_in=1)
    h = ARCH_IR.optimize("dce", g)
    assert _counts(h) == _counts(g)
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


# ---------- end-to-end + composition ------------------------------------------

def test_full_pipeline_bit_exact(jedi_nn_graph) -> None:
    """fuse -> fold -> cse -> dce, each framework-gated, jointly bit-exact."""
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    h = g_arch
    for pass_name in ("fuse_const_add", "fold_constants", "global_cse", "dce"):
        h = ARCH_IR.optimize(pass_name, h)
    assert len(h.vertices) < len(g_arch.vertices)
    np.testing.assert_array_equal(_eval_many(g_arch), _eval_many(h))


def test_fold_and_dce_idempotent(jedi_nn_graph) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    f1 = ARCH_IR.optimize("fold_constants", g_arch)
    f2 = ARCH_IR.optimize("fold_constants", f1)
    assert _counts(f1) == _counts(f2)
    d1 = ARCH_IR.optimize("dce", g_arch)
    d2 = ARCH_IR.optimize("dce", d1)
    assert _counts(d1) == _counts(d2)
