"""Tests for the transformer op set (ActMatMul, Sub, Mul, UnaryLUT, MaxReduce).

The workhorse fixture is a single-head attention block built directly at
Op-IR, mirroring exactly how HGQ2's Alkaid plugin decomposes QSoftmax
(hgq/_alkaid_keras_plugin/activation.py):

    x[4,3] --MatMul(Wq)--> q[4,3] --+
    x[4,3] --MatMul(Wk)--> k[4,3] --+--ActMatMul(transpose_b)--> scores[4,4]
    x[4,3] --MatMul(Wv)--> v[4,3]
    scores --MaxReduce(axis=1, keepdims)--> m[4,1]        (stable softmax)
    Sub(m, scores) --> d[4,4]                              (amax - x)
    UnaryLUT(exp) --> e[4,4]
    e --SumReduce(axis=1, keepdims)--> s[4,1]
    UnaryLUT(inv) --> inv[4,1]
    Mul(e, inv) --> attn[4,4]                              (broadcast)
    ActMatMul(attn, v) --> ctx[4,3]
    ctx --> Output[4,3]

S=4 tokens, D=3 features. The token axis (axis 0) is the structural fold
axis; attention (ActMatMul) is the all-to-all boundary where fold groups
must terminate.
"""
from __future__ import annotations

import pytest
from heterograph import HGraph

from ir.op import OP_IR, ported_inputs
from ir.framework import stamp
from ir.arch import ARCH_IR
from optimisation.plan import annotate_folds, plan_folds, validate_fold_annotation
from optimisation.dse import explore
from optimisation.hardware import hardware_report
from optimisation.scheduler import schedule
from lower.op_to_arch import LOWER_OP_TO_ARCH
from lower.arch_to_rtl import LOWER_ARCH_TO_RTL
from emit.verilog import emit_verilog

S, D = 4, 3


def _q(signed=True, int_bits=4, frac_bits=4) -> dict:
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


def _add_op(g: HGraph, props: dict) -> int:
    v = g.add_vx()
    g.pmap[v] = {**props, "qint": props.get("qint", _q())}
    return v


def _edge(g: HGraph, s: int, t: int, port: int | None = None) -> None:
    g.add_edge(s, t)
    if port is not None:
        g.pmap[(s, t)] = {"port": port}


@pytest.fixture
def attention_op_graph() -> HGraph:
    g = HGraph()
    x = _add_op(g, {"_type": "Const", "shape": [S, D], "role": "input"})
    wq = _add_op(g, {"_type": "Const", "shape": [D, D], "role": "weight"})
    wk = _add_op(g, {"_type": "Const", "shape": [D, D], "role": "weight"})
    wv = _add_op(g, {"_type": "Const", "shape": [D, D], "role": "weight"})

    q = _add_op(g, {"_type": "MatMul", "shape": [S, D]})
    k = _add_op(g, {"_type": "MatMul", "shape": [S, D]})
    v = _add_op(g, {"_type": "MatMul", "shape": [S, D]})
    for w_, mm in ((wq, q), (wk, k), (wv, v)):
        _edge(g, x, mm)
        _edge(g, w_, mm)

    scores = _add_op(g, {"_type": "ActMatMul", "shape": [S, S],
                         "transpose_b": True})
    _edge(g, q, scores, port=0)
    _edge(g, k, scores, port=1)

    m = _add_op(g, {"_type": "MaxReduce", "axis": 1, "keepdims": True,
                    "shape": [S, 1]})
    _edge(g, scores, m)

    d = _add_op(g, {"_type": "Sub", "shape": [S, S]})
    _edge(g, m, d, port=0)
    _edge(g, scores, d, port=1)

    e = _add_op(g, {"_type": "UnaryLUT", "table": "exp", "shape": [S, S],
                    "qint": _q(False, 1, 7)})
    _edge(g, d, e)

    ssum = _add_op(g, {"_type": "SumReduce", "axis": 1, "keepdims": True,
                       "shape": [S, 1]})
    _edge(g, e, ssum)

    inv = _add_op(g, {"_type": "UnaryLUT", "table": "inv", "shape": [S, 1],
                      "qint": _q(False, 1, 7)})
    _edge(g, ssum, inv)

    attn = _add_op(g, {"_type": "Mul", "shape": [S, S],
                       "qint": _q(False, 1, 7)})
    _edge(g, e, attn)
    _edge(g, inv, attn)

    ctx = _add_op(g, {"_type": "ActMatMul", "shape": [S, D]})
    _edge(g, attn, ctx, port=0)
    _edge(g, v, ctx, port=1)

    out = _add_op(g, {"_type": "Output", "shape": [S, D]})
    _edge(g, ctx, out)
    return stamp(g, OP_IR)


def _by_op(g: HGraph, op: str) -> list[int]:
    return [v for v in g.vertices if g.pmap[v].get("_type") == op]


# ---------- Op-IR validation -------------------------------------------------

def test_attention_graph_validates(attention_op_graph: HGraph) -> None:
    rep = OP_IR.validate(attention_op_graph)
    assert rep.ok, str(rep)


def test_ported_inputs_resolves_order(attention_op_graph: HGraph) -> None:
    g = attention_op_graph
    scores = _by_op(g, "ActMatMul")[0]
    p0, p1 = ported_inputs(g, scores)
    assert g.pmap[p0]["_type"] == "MatMul"
    assert g.pmap[p1]["_type"] == "MatMul"
    assert p0 != p1


def test_missing_port_annotation_rejected() -> None:
    g = HGraph()
    a = _add_op(g, {"_type": "Const", "shape": [2, 2], "role": "input"})
    b = _add_op(g, {"_type": "Const", "shape": [2, 2], "role": "input"})
    sub = _add_op(g, {"_type": "Sub", "shape": [2, 2]})
    _edge(g, a, sub)          # no port
    _edge(g, b, sub, port=1)
    out = _add_op(g, {"_type": "Output", "shape": [2, 2]})
    _edge(g, sub, out)
    rep = OP_IR.validate(g)
    assert not rep.ok


def test_flop_estimate_counts_attention(attention_op_graph: HGraph) -> None:
    metrics = OP_IR.analyze("flop_estimate", attention_op_graph).metrics
    # projections: 3 x (S*D*D) = 108; scores: S*S*D = 48; ctx: S*D*S = 48;
    # elementwise Mul: S*S = 16
    assert metrics["scalar_muls"] == 108 + 48 + 48 + 16


# ---------- Op -> Arch scalar expansion --------------------------------------

@pytest.fixture
def attention_arch_graph(attention_op_graph: HGraph) -> HGraph:
    return LOWER_OP_TO_ARCH.run(attention_op_graph)


def test_arch_validates(attention_arch_graph: HGraph) -> None:
    rep = ARCH_IR.validate(attention_arch_graph)
    assert rep.ok, str(rep)


def test_arch_lookup_count(attention_arch_graph: HGraph) -> None:
    # exp table: S*S = 16 elements; inv table: S*1 = 4 elements
    assert len(_by_op(attention_arch_graph, "Lookup")) == 16 + 4


def test_arch_mul_count(attention_arch_graph: HGraph) -> None:
    # Every scalar product (const-weight and act x act) is one Mul vertex.
    assert len(_by_op(attention_arch_graph, "Mul")) == 108 + 48 + 48 + 16


def test_arch_maxreduce_relu_expansion(attention_arch_graph: HGraph) -> None:
    # Only MaxReduce emits ReLUs here: S outputs x (S-1) pairwise maxes.
    assert len(_by_op(attention_arch_graph, "ReLU")) == S * (S - 1)


def test_arch_output_projections(attention_arch_graph: HGraph) -> None:
    prog = attention_arch_graph.pmap["arch"]
    assert len(prog["outputs"]) == S * D


# ---------- keepdims broadcasting sanity -------------------------------------

def test_keepdims_false_still_works() -> None:
    """SumReduce without keepdims (the JEDI path) is unchanged."""
    g = HGraph()
    x = _add_op(g, {"_type": "Const", "shape": [4, 3], "role": "input"})
    sr = _add_op(g, {"_type": "SumReduce", "axis": 0, "shape": [3]})
    _edge(g, x, sr)
    out = _add_op(g, {"_type": "Output", "shape": [3]})
    _edge(g, sr, out)
    stamp(g, OP_IR)
    h = LOWER_OP_TO_ARCH.run(g)
    assert ARCH_IR.validate(h).ok
    # 3 outputs x (4-1) adds
    assert len(_by_op(h, "AddSub")) == 9


# ---------- folding: groups terminate at attention ---------------------------

def test_fold_groups_break_at_attention(attention_op_graph: HGraph) -> None:
    g = attention_op_graph
    fields = plan_folds(g, factor=2)

    for amm in _by_op(g, "ActMatMul"):
        assert fields[amm]["fold_group"] is None, \
            "ActMatMul (attention) must be a fold-group boundary"

    # q/k/v projections each fold alone (token axis, N=S)
    proj_groups = {fields[mm]["fold_group"] for mm in _by_op(g, "MatMul")}
    assert None not in proj_groups and len(proj_groups) == 3
    for mm in _by_op(g, "MatMul"):
        assert fields[mm]["parallelism_N"] == S

    # the softmax chain is one per-lane group, N=S — INCLUDING the feature-axis
    # reductions (MaxReduce/SumReduce over axis 1 keep the token axis: each
    # lane reduces its own feature row). This is what makes the softmax chain
    # a single-input per-lane kernel for the folded emit.
    softmax_members = (_by_op(g, "Sub") + _by_op(g, "UnaryLUT")
                       + _by_op(g, "Mul")
                       + _by_op(g, "MaxReduce")
                       + _by_op(g, "SumReduce"))
    gids = {fields[v]["fold_group"] for v in softmax_members}
    assert len(gids) == 1 and None not in gids
    assert all(fields[v]["parallelism_N"] == S for v in softmax_members)

    # ...but they are MEMBERS, not temporalised reduction boundaries (the
    # reduced axis is the feature axis, not the group's fold axis):
    for sr in _by_op(g, "SumReduce") + _by_op(g, "MaxReduce"):
        assert fields[sr].get("reduce_mode") is None


def test_fold_annotation_validates(attention_op_graph: HGraph) -> None:
    g_fold = annotate_folds(attention_op_graph, factor=2)
    issues = validate_fold_annotation(g_fold)
    assert issues == [], str(issues)


def test_fold_annotation_keeps_edge_ports(attention_op_graph: HGraph) -> None:
    # Folding annotates the Op-IR graph in place, so edge ports simply stay
    # where they always were — in the op slice. (Under the retired Fold-IR
    # copy, this required an explicit edge-annotation copy step.)
    g_fold = annotate_folds(attention_op_graph, factor=2)
    for v in _by_op(g_fold, "ActMatMul"):
        ports = sorted(g_fold.pmap[(u, v)].get("port")
                       for u in g_fold.in_vx(v))
        assert ports == [0, 1]


# ---------- scheduling + DSE end-to-end --------------------------------------

@pytest.mark.parametrize("factor", [1, 2, 4])
def test_schedule_runs_on_attention(attention_op_graph: HGraph, factor: int) -> None:
    g_fold = annotate_folds(attention_op_graph, factor=factor)
    sched = schedule(g_fold)
    assert sched.length > 0
    assert len(sched.tasks) > 0


def test_hardware_report_runs(attention_op_graph: HGraph) -> None:
    g_fold = annotate_folds(attention_op_graph, factor=2)
    rep = hardware_report(g_fold)
    assert rep is not None


def test_dse_explore_attention(attention_op_graph: HGraph) -> None:
    result = explore(attention_op_graph)
    assert result["frontier"], "expected a non-empty Pareto frontier"
    # More folding must never increase area (physical kernels).
    areas = {p.factor: p.area for p in result["points"]}
    assert areas[max(areas)] <= areas[min(areas)]


# ---------- RTL + Verilog ----------------------------------------------------

def test_rtl_and_verilog_emit(attention_arch_graph: HGraph) -> None:
    g_rtl = LOWER_ARCH_TO_RTL.run(attention_arch_graph)
    text = emit_verilog(g_rtl, module_name="attention_head")
    assert "lookup" in text
    assert "module attention_head" in text
