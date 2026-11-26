"""
LUT activations (ActLUT / Softmax) at the NN->Op boundary + table math.

Structural gates only — the numeric oracle is the trained lut_digits model
in the battery (evaluation.fold_cnn_keras lut_digits: 256/256 vs Keras,
spatial + folded). evaluate_arch is documented non-oracle for Lookup paths,
so nothing here compares LUT numerics through it.
"""
import numpy as np
import pytest
from heterograph import HGraph

from emit.tables import TABLE_FNS, content_interval
from ir.nn import NN_IR
from ir.framework import stamp
from ir.op import OP_IR
from lower.nn_to_op import LOWER_NN_TO_OP

WIDE = {"signed": True, "int_bits": 16, "frac_bits": 8}


def _g(nodes):
    g = HGraph()
    vs = []
    for props, ins in nodes:
        v = g.add_vx()
        g.pmap[v] = props
        for i in ins:
            g.add_edge(vs[i], v)
        vs.append(v)
    return stamp(g, NN_IR)


def build_softmax_net(C=10):
    return _g([
        ({"_type": "Input", "shape": [C], "qint": WIDE}, []),
        ({"_type": "Softmax", "stable": True, "input_scaler": 1.0,
          "epsilon": 1e-7,
          "exp_iq_kif": [1, 3, 5], "exp_oq_kif": [0, 1, 6],
          "inv_iq_kif": [1, 3, 4], "inv_oq_kif": [0, 2, 3],
          "qint": {"signed": False, "int_bits": 4, "frac_bits": 9}}, [0]),
        ({"_type": "Output",
          "qint": {"signed": False, "int_bits": 4, "frac_bits": 9}}, [1]),
    ])


def test_softmax_lowers_to_the_verified_chain():
    """MaxReduce/Sub/exp_neg/SumReduce/inv_eps/Mul with the load-bearing
    details: keepdims on both reductions, Sub ports 0=max/1=x, SumReduce
    declared at inv_iq (never widened), Mul at the exact product format."""
    g_op = LOWER_NN_TO_OP.run(build_softmax_net())
    ops = {v: g_op.pmap[v] for v in g_op.vertices}
    by_type = {}
    for v, p in ops.items():
        by_type.setdefault(p["_type"], []).append(v)

    (mx,) = by_type["MaxReduce"]
    (sb,) = by_type["Sub"]
    (sm,) = by_type["SumReduce"]
    (ml,) = by_type["Mul"]
    luts = {ops[v]["table"]: v for v in by_type["UnaryLUT"]}
    assert set(luts) == {"exp_neg", "inv_eps"}

    assert ops[mx]["keepdims"] and ops[mx]["shape"] == [1]
    assert ops[sm]["keepdims"] and ops[sm]["shape"] == [1]
    assert ops[sm]["scale_pow2"] == 0
    # SumReduce declared = inv_iq (k1,i3,f4) — the checkpoint's accumulator
    assert ops[sm]["qint"] == {"signed": True, "int_bits": 3, "frac_bits": 4}
    # Sub declared = exp_iq (k1,i3,f5) — HGQ's exp_table.iq rounding point
    assert ops[sb]["qint"] == {"signed": True, "int_bits": 3, "frac_bits": 5}
    # Sub ports: 0 = the max, 1 = the input
    ports = {g_op.pmap[(u, sb)].get("port"): u
             for u in g_op.in_vx(sb)}
    assert ports[0] == mx and ports[1] != mx
    # Mul = exact product envelope of exp_oq (0,1,6) x inv_oq (0,2,3)
    assert ops[ml]["qint"] == {"signed": False, "int_bits": 4, "frac_bits": 9}
    # exp table params carry the scaler; inv the epsilon
    assert ops[luts["exp_neg"]]["fn_params"] == {"scaler": 1.0}
    assert ops[luts["inv_eps"]]["fn_params"] == {"eps": 1e-7}
    # modes: RND_CONV/SAT on both table oqs (QSoftmax forces them)
    for v in by_type["UnaryLUT"]:
        assert (ops[v]["round_mode"], ops[v]["overflow_mode"]) == \
            ("RND_CONV", "SAT")
    rep = OP_IR.validate(g_op)
    assert rep.ok, str(rep)


def test_actlut_lowers_to_single_unarylut_with_modes():
    g_op = LOWER_NN_TO_OP.run(_g([
        ({"_type": "Input", "shape": [6], "qint": WIDE}, []),
        ({"_type": "ActLUT", "fn": "tanh", "oq_kif": [1, 2, 5],
          "oq_round": "RND", "oq_overflow": "SAT_SYM",
          "qint": {"signed": True, "int_bits": 2, "frac_bits": 5}}, [0]),
        ({"_type": "Output",
          "qint": {"signed": True, "int_bits": 2, "frac_bits": 5}}, [1]),
    ]))
    luts = [g_op.pmap[v] for v in g_op.vertices
            if g_op.pmap[v].get("_type") == "UnaryLUT"]
    assert len(luts) == 1
    p = luts[0]
    assert p["table"] == "tanh"
    assert (p["round_mode"], p["overflow_mode"]) == ("RND", "SAT_SYM")
    assert p["qint"] == {"signed": True, "int_bits": 2, "frac_bits": 5}


def test_unknown_table_name_fails_at_validate():
    g = HGraph()
    v0 = g.add_vx()
    g.pmap[v0] = {"_type": "Const", "shape": [4], "role": "input",
                          "qint": WIDE, "provenance": 0}
    v1 = g.add_vx()
    g.pmap[v1] = {"_type": "UnaryLUT", "table": "gaussian",
                          "shape": [4], "qint": WIDE, "provenance": 1}
    g.add_edge(v0, v1)
    v2 = g.add_vx()
    g.pmap[v2] = {"_type": "Output", "shape": [4], "qint": WIDE,
                          "provenance": 2}
    g.add_edge(v1, v2)
    rep = OP_IR.validate(g)
    assert not rep.ok and "unknown LUT table" in str(rep)


def test_softmax_nonlast_axis_rejected_at_import():
    from ir.graph_import import build_nn_ir_from_graph
    spec = {"nodes": [
        {"name": "in", "op": "input", "inbound": [], "out_shape": [4, 10]},
        {"name": "sm", "op": "softmax", "inbound": ["in"],
         "out_shape": [4, 10], "axes": [1], "stable": True,
         "input_scaler": 1.0, "epsilon": 1e-7,
         "exp_iq_kif": [1, 3, 5], "exp_oq_kif": [0, 1, 6],
         "inv_iq_kif": [1, 3, 4], "inv_oq_kif": [0, 2, 3]},
    ]}
    with pytest.raises(ValueError, match="last axis"):
        build_nn_ir_from_graph(spec, {}, qint_profile="proxy")


# ---------- table content math -------------------------------------------------

def test_content_interval_tanh_is_tight_and_on_grid():
    # domain: full s2f5 box; content: tanh in (-1, 1), RND half-up can reach 1.0
    civ = content_interval("tanh", (-4.0, 3.96875, 2.0 ** -5),
                           (-4.0, 3.96875, 2.0 ** -5), "RND", "SAT_SYM")
    lo, hi, step = civ
    assert step == 2.0 ** -5
    assert -1.0 <= lo < -0.9 and 0.9 < hi <= 1.0
    # every bound is on the grid
    assert lo == round(lo / step) * step and hi == round(hi / step) * step


def test_content_interval_exp_neg_bounded_by_one():
    civ = content_interval("exp_neg", (-8.0, 7.96875, 2.0 ** -5),
                           (0.0, 1.984375, 2.0 ** -6), "RND_CONV", "SAT",
                           {"scaler": 1.0})
    lo, hi, step = civ
    assert lo >= 0.0 and hi <= 1.984375
    # negative domain half saturates at the oq rail, so hi == the rail
    assert hi == 1.984375


def test_table_fns_match_worker_copy():
    """The graphite-side TABLE_FNS must stay in sync with the worker's."""
    import importlib.util
    from pathlib import Path
    wp = Path(__file__).resolve().parents[1] / "src" / "emit" / "alkaid_worker.py"
    src = wp.read_text()
    for name in TABLE_FNS:
        assert f'"{name}"' in src.split("TABLE_FNS")[1][:1200], \
            f"table {name!r} missing from worker TABLE_FNS"
    xs = np.linspace(-3.5, 3.5, 29)
    assert np.allclose(TABLE_FNS["sigmoid"](xs), 1 / (1 + np.exp(-xs)))
    assert np.allclose(TABLE_FNS["exp_neg"](xs, scaler=2.0), np.exp(-2 * xs))
    assert np.allclose(TABLE_FNS["inv_eps"](xs[xs > 0], eps=1e-7),
                       1 / (xs[xs > 0] + 1e-7))
