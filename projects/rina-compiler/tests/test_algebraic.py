"""Tests for algebraic-identity simplification on Arch-IR.

x·0→0, x·1→x, x+0→x, AddConst(x,0)→x. Every rule is a value identity, so the
gate is bit-exactness (evaluate_arch before == after) + framework conformance.
Cascading (0-results feeding downstream ops) must resolve in one pass, and the
CSE twin guard must hold when two operands alias together.
"""
from __future__ import annotations

import numpy as np
from heterograph import HGraph
from ir.framework import stamp

from ir.arch import ARCH_IR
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


def test_mul_by_zero_becomes_zero() -> None:
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    z = b.v(op_type="Const", value=0.0, qint=_q(False, 1, 0))
    m = b.v(op_type="Mul", qint=_q(True, 6, 4))
    b.e(x, m, 0); b.e(z, m, 1)
    g = b.finish([m], n_in=1)
    h = ARCH_IR.optimize("algebraic_identities", g)
    assert _counts(h).get("Mul", 0) == 0
    out = h.pmap["arch"]["outputs"][0]["vertex_id"]
    assert h.pmap[out]["_type"] == "Const" and h.pmap[out]["value"] == 0.0
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_mul_by_one_bypasses() -> None:
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    one = b.v(op_type="Const", value=1.0, qint=_q(False, 1, 0))
    m = b.v(op_type="Mul", qint=_q(True, 6, 4))
    b.e(one, m, 0); b.e(x, m, 1)               # 1 on port0
    r = b.v(op_type="ReLU", negate=False, qint=_q(False, 4, 4))
    b.e(m, r)
    g = b.finish([r], n_in=1)
    h = ARCH_IR.optimize("algebraic_identities", g)
    assert _counts(h).get("Mul", 0) == 0       # ReLU now reads x directly
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_add_zero_bypasses_any_sign_shift() -> None:
    # a + (-0 << 3) = a  — the zero on port1 kills sign and shift
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    z = b.v(op_type="Const", value=0.0, qint=_q(False, 1, 0))
    s = b.v(op_type="AddSub", sign=-1, shift=3, qint=_q(True, 8, 4))
    b.e(x, s, 0); b.e(z, s, 1)
    g = b.finish([s], n_in=1)
    h = ARCH_IR.optimize("algebraic_identities", g)
    assert _counts(h).get("AddSub", 0) == 0
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_zero_plus_b_only_when_plain() -> None:
    # 0 + b (sign=+1, shift=0) bypasses; 0 - b does NOT (negates b)
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    z = b.v(op_type="Const", value=0.0, qint=_q(False, 1, 0))
    plain = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 6, 4))
    b.e(z, plain, 0); b.e(x, plain, 1)
    neg = b.v(op_type="AddSub", sign=-1, shift=0, qint=_q(True, 6, 4))
    z2 = b.v(op_type="Const", value=0.0, qint=_q(False, 1, 0))
    b.e(z2, neg, 0); b.e(x, neg, 1)
    g = b.finish([plain, neg], n_in=1)
    h = ARCH_IR.optimize("algebraic_identities", g)
    assert _counts(h).get("AddSub", 0) == 1    # only the 0-b survives
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_addconst_zero_bypasses() -> None:
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    ac = b.v(op_type="AddConst", constant=0, qint=_q(True, 4, 4))
    b.e(x, ac)
    g = b.finish([ac], n_in=1)
    h = ARCH_IR.optimize("algebraic_identities", g)
    assert _counts(h).get("AddConst", 0) == 0
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_cascade_zero_through_chain() -> None:
    # (x·0) + (y·0) + z  ->  z, all in one pass
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    y = b.v(op_type="Input", buf_idx=1, qint=_q(True, 4, 4))
    zin = b.v(op_type="Input", buf_idx=2, qint=_q(True, 4, 4))
    z0 = b.v(op_type="Const", value=0.0, qint=_q(False, 1, 0))
    z1 = b.v(op_type="Const", value=0.0, qint=_q(False, 1, 0))
    mx = b.v(op_type="Mul", qint=_q(True, 6, 4)); b.e(x, mx, 0); b.e(z0, mx, 1)
    my = b.v(op_type="Mul", qint=_q(True, 6, 4)); b.e(y, my, 0); b.e(z1, my, 1)
    s1 = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 7, 4))
    b.e(mx, s1, 0); b.e(my, s1, 1)             # 0 + 0
    s2 = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 7, 4))
    b.e(s1, s2, 0); b.e(zin, s2, 1)            # 0 + z
    g = b.finish([s2], n_in=3)
    h = ARCH_IR.optimize("algebraic_identities", g)
    assert _counts(h).get("Mul", 0) == 0
    assert _counts(h).get("AddSub", 0) == 0    # whole chain collapses to z
    out = h.pmap["arch"]["outputs"][0]["vertex_id"]
    assert h.pmap[out]["_type"] == "Input"   # bypassed straight to z input
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_twin_guard_when_operands_alias_together() -> None:
    # m0 = x·1, m1 = x·1 (two 1-consts) then s = m0 + m1 -> both alias to x
    b = _B()
    x = b.v(op_type="Input", buf_idx=0, qint=_q(True, 4, 4))
    o0 = b.v(op_type="Const", value=1.0, qint=_q(False, 1, 0))
    o1 = b.v(op_type="Const", value=1.0, qint=_q(False, 1, 0))
    m0 = b.v(op_type="Mul", qint=_q(True, 5, 4)); b.e(x, m0, 0); b.e(o0, m0, 1)
    m1 = b.v(op_type="Mul", qint=_q(True, 5, 4)); b.e(x, m1, 0); b.e(o1, m1, 1)
    s = b.v(op_type="AddSub", sign=1, shift=0, qint=_q(True, 6, 4))
    b.e(m0, s, 0); b.e(m1, s, 1)               # x + x after bypass
    g = b.finish([s], n_in=1)
    h = ARCH_IR.optimize("algebraic_identities", g)   # must not raise / must conform
    assert _counts(h).get("Mul", 0) == 0
    # s survives as a valid 2-input AddSub (twin cloned)
    adds = [v for v in h.vertices if h.pmap[v]["_type"] == "AddSub"]
    assert adds and len(set(h.in_vx(adds[0]))) == 2
    np.testing.assert_array_equal(_eval_many(g), _eval_many(h))


def test_end_to_end_jedi_bit_exact(jedi_nn_graph) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    h = ARCH_IR.optimize("algebraic_identities", g_arch)
    np.testing.assert_array_equal(_eval_many(g_arch), _eval_many(h))


def test_idempotent(jedi_nn_graph) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(LOWER_NN_TO_OP.run(jedi_nn_graph))
    h1 = ARCH_IR.optimize("algebraic_identities", g_arch)
    h2 = ARCH_IR.optimize("algebraic_identities", h1)
    assert _counts(h1) == _counts(h2)
