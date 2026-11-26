"""Segmentation tests for the graph-driven folded emitter (fold_regions).

Pure structural tests — no verilator/alkaid needed. Pin the region plans for:
  * the real JEDI p8x3f extraction (spec-level `segment`),
  * the tri-pass synthetic (3 passes, replicated interaction — the fan-out
    regression), and
  * the real transformer Op-IR (`segment_op`, Phase-3 foundation).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "jedi_linear_official"))
sys.path.insert(0, str(ROOT / "bench" / "transformer_jsc"))

from optimisation.plan import annotate_folds                       # noqa: E402
from lower.nn_to_op import LOWER_NN_TO_OP                  # noqa: E402

JEDI_DIR = ROOT / "bench" / "jedi_linear_official" / "graph_p8x3f"
TRANSFORMER_KDIR = ROOT / "bench" / "transformer_jsc" / "out" / "graph"


def _jedi_plan():
    from ir.graph_import import build_nn_ir_from_graph, load_graph, fold_pool_scales
    from optimisation.regions import segment
    spec, kernels = fold_pool_scales(*load_graph(str(JEDI_DIR)))
    g_nn, name_of = build_nn_ir_from_graph(spec, kernels)
    g = annotate_folds(LOWER_NN_TO_OP.run(g_nn), factor=1)
    return segment(g, name_of, spec, kernels)


@pytest.mark.skipif(not JEDI_DIR.exists(), reason="needs extracted JEDI graph")
def test_jedi_segments_to_two_passes_two_globals() -> None:
    d = _jedi_plan().describe()
    assert [p["reduction"] for p in d["passes"]] == ["q_sum", "q_sum_1"]
    assert d["passes"][0]["steps"] == ["chain:q_einsum_dense_batchnorm"]
    # pass 2 replays emb0 (fan-out by replication), splices the interaction
    assert d["passes"][1]["steps"] == [
        "chain:q_einsum_dense_batchnorm+q_einsum_dense_batchnorm_1",
        "interact:q_add<-g0",
        "chain:q_einsum_dense_batchnorm_3",
    ]
    roles = {c["id"]: c["role"] for c in d["globals"]}
    assert roles == {"g0": "broadcast", "g1": "output"}
    assert d["out_features"] == 5


@pytest.mark.skipif(not JEDI_DIR.exists(), reason="needs extracted JEDI graph")
def test_jedi_edge_quants_match_the_bitexact_wiring() -> None:
    plan = _jedi_plan()
    from optimisation.regions import LaneChain
    chains = [s for p in plan.passes for s in p.steps if isinstance(s, LaneChain)]
    assert chains[0].out_quant == ("q_sum", 0)
    assert chains[1].out_quant == ("q_add", 0)
    assert chains[2].out_quant == ("q_sum_1", 0)
    assert chains[2].in_quant == ("q_einsum_dense_batchnorm_3", 0)
    g0 = plan.globals_[0]
    assert g0.in_quant == ("q_einsum_dense_batchnorm_2", 0)
    assert g0.out_quant == ("q_add", 1)


def test_tri_pass_synthetic_replicated_interaction() -> None:
    """The fan-out regression: a global chain feeding the SAME add in several
    replayed passes must resolve in all of them (one-slot dict bug)."""
    from ir.graph_import import build_nn_ir_from_graph, fold_pool_scales
    from optimisation.regions import segment, Interaction
    from preservation.fold_synthetic import build_tri_pass
    spec, kernels, _oracle, info = build_tri_pass(np.random.default_rng(11))
    spec, kernels = fold_pool_scales(spec, kernels)
    g_nn, name_of = build_nn_ir_from_graph(spec, kernels)
    g = annotate_folds(LOWER_NN_TO_OP.run(g_nn), factor=1)
    plan = segment(g, name_of, spec, kernels)
    assert len(plan.passes) == 3
    ias = [s for p in plan.passes for s in p.steps if isinstance(s, Interaction)]
    # add1 appears in pass2 AND pass3 (replicated); add2 in pass3 only
    assert [ia.add_layer for ia in ias] == ["add1", "add1", "add2"]
    assert all(ia.global_chain != "?" for ia in ias)
    # the SAME global chain feeds both add1 replicas
    assert ias[0].global_chain == ias[1].global_chain


@pytest.mark.skipif(not TRANSFORMER_KDIR.exists(),
                    reason="needs transformer kernel dumps")
def test_transformer_op_segmentation_structure() -> None:
    """Phase-3 foundation: segment_op discovers the attention structure —
    a lane group around the residual path (reduce at the pool), the softmax
    elementwise chain as a collect group, and the ActMatMul core unfolded."""
    from graphite_side import build
    from optimisation.regions import segment_op
    g, _w, names = build(TRANSFORMER_KDIR)
    g = annotate_folds(g, factor=4)
    plan = segment_op(g)
    v2n = {v: n for n, v in names.items()}

    kinds = {s.id: s.kind for s in plan.segments}
    assert kinds == {"g0s0": "reduce", "g1s0": "collect"}
    seg_names = {s.id: {v2n[v] for v in s.vertices} for s in plan.segments}
    # the residual group carries embed/q/k/v/o/res/ffn; softmax chain separate
    assert {"embed.mm", "mha_q.mm", "mha_k.mm", "mha_v.mm",
            "mha_o.mm", "res1", "ffn1.mm", "ffn2.mm", "res2"} <= seg_names["g0s0"]
    # the WHOLE softmax chain is one per-lane group — including the
    # feature-axis reductions smax/ssum (per-lane ops over the seq axis, NOT
    # fold-axis reductions). Single lane input: the scores row.
    assert seg_names["g1s0"] == {"smax", "ssub", "sexp", "ssum", "sinv", "attn"}
    # both segments have N=16 (token axis)
    assert all(s.N == 16 for s in plan.segments)
    # only the all-to-all ActMatMuls stay unfolded; the g0 segment ALSO feeds
    # unfolded consumers (q/k/v -> scores/ctx): the attention-cut to come
    block_names = {b.id: {v2n[v] for v in b.vertices} for b in plan.blocks}
    all_block_ops = set().union(*block_names.values())
    assert {"scores", "ctx"} <= all_block_ops
    assert not {"smax", "ssum"} & all_block_ops, \
        "feature-axis reductions must fold with their group"
    g0 = next(s for s in plan.segments if s.id == "g0s0")
    assert g0.consumers, "pre-attention outputs must cross to unfolded consumers"


# ---------- the carve: segment -> standalone per-lane kernel (increment 2) ----

def _lane_equivalence(g, seg, rng, n_samples=8, tol=0.0):
    """evaluate_arch(N-lane subgraph) row-wise == N x evaluate_arch(lane kernel)."""
    from optimisation.regions import carve_segment
    from lower.op_to_arch import LOWER_OP_TO_ARCH
    from emit.alkaid import evaluate_arch
    from ir.op import OP_IR

    full = carve_segment(g, seg, per_lane=False)
    lane = carve_segment(g, seg, per_lane=True)
    assert OP_IR.validate(full.graph).ok and OP_IR.validate(lane.graph).ok

    a_full = LOWER_OP_TO_ARCH.run(full.graph)
    a_lane = LOWER_OP_TO_ARCH.run(lane.graph)

    N = seg.N
    n_in_full = sum(i["size"] for i in full.inputs)
    n_in_lane = sum(i["size"] for i in lane.inputs)

    for _ in range(n_samples):
        # on-grid inputs (frac from each input's qint; small range)
        x_full = np.zeros(n_in_full)
        off = 0
        lane_rows = []
        for spec_full, spec_lane in zip(full.inputs, lane.inputs):
            q = None
            # both carves list in-cuts in the same source order
            assert spec_full["source"] == spec_lane["source"]
            fr = 6
            vals = rng.integers(-32, 33, size=spec_full["size"]) * 2.0 ** -fr
            x_full[off:off + spec_full["size"]] = vals
            if spec_full["size"] == N * spec_lane["size"]:
                lane_rows.append(vals.reshape(N, spec_lane["size"]))
            else:                                  # broadcast feeder: same each lane
                assert spec_full["size"] == spec_lane["size"]
                lane_rows.append(np.tile(vals, (N, 1)))
            off += spec_full["size"]
        y_full = np.asarray(evaluate_arch(a_full, x_full))
        n_out_lane = sum(o["size"] for o in lane.outputs)
        y_full = y_full.reshape(N, n_out_lane)
        for p in range(N):
            x_lane = np.concatenate([rows[p] for rows in lane_rows])
            y_lane = np.asarray(evaluate_arch(a_lane, x_lane))
            assert np.allclose(y_full[p], y_lane, atol=tol), \
                f"lane {p}: {y_full[p]} != {y_lane}"


@pytest.mark.skipif(not TRANSFORMER_KDIR.exists(),
                    reason="needs transformer kernel dumps")
def test_carve_softmax_segment_lane_equivalent() -> None:
    """The softmax collect segment carves to a single-input per-lane kernel
    that matches the N-lane subgraph row-for-row (LUTs + member reductions)."""
    from graphite_side import build
    from optimisation.regions import segment_op
    g, _w, names = build(TRANSFORMER_KDIR)
    g = annotate_folds(g, factor=4)
    plan = segment_op(g)
    sm = next(s for s in plan.segments if s.kind == "collect")
    assert sm.N == 16
    _lane_equivalence(g, sm, np.random.default_rng(3))


@pytest.mark.skipif(not (ROOT / "bench/transformer_jsc/out/graph_linformer").exists(),
                    reason="needs linformer kernel dumps")
def test_carve_linformer_kproj_lane_equivalent() -> None:
    """A weight-carrying collect segment (Linformer k-projection, N=4)."""
    from graphite_side import build
    from optimisation.regions import segment_op
    g, _w, names = build(ROOT / "bench/transformer_jsc/out/graph_linformer",
                         linformer=True)
    g = annotate_folds(g, factor=2)
    plan = segment_op(g)
    v2n = {v: n for n, v in names.items()}
    kseg = next(s for s in plan.segments
                if s.kind == "collect" and s.N == 4
                and any(v2n[v].startswith("mha_k") for v in s.vertices))
    _lane_equivalence(g, kseg, np.random.default_rng(5))


@pytest.mark.skipif(not TRANSFORMER_KDIR.exists(),
                    reason="needs transformer kernel dumps")
def test_carve_all_segments_validate() -> None:
    """Every segment of both variants carves to a valid standalone Op-IR graph
    (incl. the multi-input residual segment)."""
    from graphite_side import build
    from optimisation.regions import segment_op, carve_segment
    from ir.op import OP_IR
    for kdir, lin in [(TRANSFORMER_KDIR, False),
                      (ROOT / "bench/transformer_jsc/out/graph_linformer", True)]:
        if not kdir.exists():
            continue
        g, _w, _n = build(kdir, linformer=lin)
        g = annotate_folds(g, factor=4)
        for seg in segment_op(g).segments:
            for per_lane in (False, True):
                ck = carve_segment(g, seg, per_lane=per_lane)
                rep = OP_IR.validate(ck.graph)
                assert rep.ok, f"{seg.id} per_lane={per_lane}:\n{rep}"
                assert ck.inputs and ck.outputs
