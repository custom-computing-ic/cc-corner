"""
BENCH: a JSC-scale transformer block through the full Graphite pipeline.

Env: runs in the `heterograph` conda env (imports `heterograph`, `op_ir`,
`arch_ir`, the fold passes). Invoke as
`<heterograph-python> run_transformer.py [--variant transformer|linformer]`.

The transformer leg of the three-model Alkaid-vs-Graphite comparison
(JSC MLP / JEDI-linear / JSC transformer). No trained checkpoint is in hand
yet, so this is a *representative* single-head block at JSC-like dimensions —
real topology, placeholder weights. It exercises every Stage-6 op
(ActMatMul, Sub, Mul, UnaryLUT, MaxReduce, keepdims reductions) end to end:
Op-IR validation -> Arch-IR scalar expansion -> fold planning -> cycle
scheduling -> DSE -> hardware (reg/mux) report.

Default variant is the standard **transformer** (full S x S attention).
`--variant linformer` swaps in the Linformer sequence-axis projection
(K' = E_k @ k, V' = E_v @ v with Const E [k,S]) — the Alkaid paper
benchmarks both.

Topology (S=16 particles, F=16 features, d=8 embed, FFN hidden 16, 5 jet
classes; linformer adds k=4):

    x[S,F] -> Dense(F->d) + bias                      = h0   [S,d]
    q,k,v = Dense(d->d)(h0)                                  [S,d]
    (linformer only) K',V' = E @ k, E @ v                    [k,d]
    scores = q @ K^T  (ActMatMul, transpose_b)               [S,S] ([S,k])
    softmax over axis 1 (HGQ2 decomposition):
        m = MaxReduce(keepdims); d = Sub(m, scores);
        e = UnaryLUT(exp); s = SumReduce(keepdims);
        inv = UnaryLUT(inv); attn = Mul(e, inv)
    ctx = attn @ V  (ActMatMul)                              [S,d]
    res1 = ctx + h0
    FFN: Dense(d->2d) -> ReLU -> Dense(2d->d); res2 = ffn + res1
    pool = SumReduce(axis=0)                                 [d]
    logits = Dense(d->classes)                               [classes]

Cost model: the Stage-2 PROXY (per-op latency, kernel-count area). Real
Alkaid LUTs for ActMatMul/UnaryLUT/MaxReduce need the Table-I perf-model
oracle extension (cmvm_solve only prices const-weight MatMul); numbers here
are for the fold design-space *shape*, not absolute area.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from heterograph import HGraph

from ir.op import OP_IR
from ir.arch import ARCH_IR
from optimisation.plan import annotate_folds
from lower.op_to_arch import LOWER_OP_TO_ARCH
from optimisation.scheduler import schedule
from optimisation.dse import design_point, pareto_frontier
from optimisation.hardware import hardware_report

S, F, D, K_PROJ, FFN, CLASSES = 16, 16, 8, 4, 16, 5


def _q(signed=True, int_bits=3, frac_bits=5) -> dict:
    """Quantiser dict (signed/int/frac) — the bench's default activation grid."""
    return {"signed": signed, "int_bits": int_bits, "frac_bits": frac_bits}


def build_transformer_op_graph(*, linformer: bool = False) -> HGraph:
    """Build the Op-IR graph for the JSC-scale single-head transformer block.

    Args:
        linformer: swap the S×S attention for the Linformer sequence-axis
            projection (K' = E_k @ k, V' = E_v @ v).

    Returns:
        the HGraph carrying the Op-IR vertices/edges for the block.
    """
    g = HGraph()

    def add(props: dict) -> int:
        """Add an Op-IR vertex with `props` (default qint filled in); return its id."""
        v = g.add_vx()
        g.pmap[v] = {**props, "qint": props.get("qint", _q())}
        return v

    def edge(s: int, t: int, port: int | None = None) -> None:
        """Connect s -> t, tagging the input `port` index when given."""
        g.add_edge(s, t)
        if port is not None:
            g.pmap[(s, t)] = {"port": port}

    x = add({"_type": "Const", "shape": [S, F], "role": "input"})

    # input embedding
    w_emb = add({"_type": "Const", "shape": [F, D], "role": "weight"})
    emb = add({"_type": "MatMul", "shape": [S, D]})
    edge(x, emb); edge(w_emb, emb)
    b_emb = add({"_type": "Const", "shape": [D], "role": "bias"})
    h0 = add({"_type": "Add", "shape": [S, D]})
    edge(emb, h0); edge(b_emb, h0)

    # q / k / v projections
    def proj() -> int:
        """Add a d->d dense projection off h0; return its MatMul vertex."""
        w = add({"_type": "Const", "shape": [D, D], "role": "weight"})
        mm = add({"_type": "MatMul", "shape": [S, D]})
        edge(h0, mm); edge(w, mm)
        return mm
    q, k, v = proj(), proj(), proj()

    if linformer:
        # Linformer sequence-axis projections K' = E_k @ k, V' = E_v @ v
        def linproj(src: int) -> int:
            """Add the Linformer sequence-axis projection E @ src; return its vertex."""
            e_w = add({"_type": "Const", "shape": [K_PROJ, S], "role": "weight"})
            amm = add({"_type": "ActMatMul", "shape": [K_PROJ, D]})
            edge(e_w, amm, port=0); edge(src, amm, port=1)
            return amm
        k, v = linproj(k), linproj(v)

    seq = K_PROJ if linformer else S   # width of the attention (softmax) axis

    # attention scores + softmax (HGQ2 QSoftmax decomposition)
    scores = add({"_type": "ActMatMul", "shape": [S, seq],
                  "transpose_b": True})
    edge(q, scores, port=0); edge(k, scores, port=1)

    m = add({"_type": "MaxReduce", "axis": 1, "keepdims": True,
             "shape": [S, 1]})
    edge(scores, m)
    dsub = add({"_type": "Sub", "shape": [S, seq]})
    edge(m, dsub, port=0); edge(scores, dsub, port=1)
    e = add({"_type": "UnaryLUT", "table": "exp", "shape": [S, seq],
             "qint": _q(False, 1, 7)})
    edge(dsub, e)
    ssum = add({"_type": "SumReduce", "axis": 1, "keepdims": True,
                "shape": [S, 1]})
    edge(e, ssum)
    inv = add({"_type": "UnaryLUT", "table": "inv", "shape": [S, 1],
               "qint": _q(False, 1, 7)})
    edge(ssum, inv)
    attn = add({"_type": "Mul", "shape": [S, seq],
                "qint": _q(False, 1, 7)})
    edge(e, attn); edge(inv, attn)

    ctx = add({"_type": "ActMatMul", "shape": [S, D]})
    edge(attn, ctx, port=0); edge(v, ctx, port=1)

    # residual 1
    res1 = add({"_type": "Add", "shape": [S, D]})
    edge(ctx, res1); edge(h0, res1)

    # FFN + residual 2
    w_f1 = add({"_type": "Const", "shape": [D, FFN], "role": "weight"})
    ff1 = add({"_type": "MatMul", "shape": [S, FFN]})
    edge(res1, ff1); edge(w_f1, ff1)
    relu = add({"_type": "ReLU", "shape": [S, FFN], "qint": _q(False, 2, 6)})
    edge(ff1, relu)
    w_f2 = add({"_type": "Const", "shape": [FFN, D], "role": "weight"})
    ff2 = add({"_type": "MatMul", "shape": [S, D]})
    edge(relu, ff2); edge(w_f2, ff2)
    res2 = add({"_type": "Add", "shape": [S, D]})
    edge(ff2, res2); edge(res1, res2)

    # pool + classifier head
    pool = add({"_type": "SumReduce", "axis": 0, "shape": [D],
                "qint": _q(True, 5, 4)})
    edge(res2, pool)
    w_out = add({"_type": "Const", "shape": [D, CLASSES], "role": "weight"})
    logits = add({"_type": "MatMul", "shape": [CLASSES]})
    edge(pool, logits); edge(w_out, logits)
    out = add({"_type": "Output", "shape": [CLASSES]})
    edge(logits, out)
    return g


def main(variant: str = "transformer") -> int:
    """Build, validate, and report the block through the fold design space.

    Args:
        variant: 'transformer' (full attention) or 'linformer'.

    Returns:
        0 on success, 1 if Op-IR validation fails.
    """
    linformer = variant == "linformer"
    g_op = build_transformer_op_graph(linformer=linformer)
    rep = OP_IR.validate(g_op)
    if not rep.ok:
        print("Op-IR INVALID:\n", rep)
        return 1

    extra = f", linformer k={K_PROJ}" if linformer else ", full attention"
    print(f"JSC-scale {variant} block  (S={S} particles, F={F} feats, "
          f"d={D}{extra}, ffn={FFN}, {CLASSES} classes)")
    counts = OP_IR.analyze("op_counts", g_op).metrics["op_counts"]
    print(f"Op-IR: {sum(counts.values())} vertices  {dict(sorted(counts.items()))}")
    flops = OP_IR.analyze("flop_estimate", g_op).metrics
    print(f"flops: {flops['scalar_muls']} muls, {flops['scalar_adds']} adds")

    # ---- fully-unrolled scalar footprint (Arch-IR) --------------------------
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    arch_counts = ARCH_IR.analyze("op_counts", g_arch).metrics["op_counts"]
    depth = ARCH_IR.analyze("dataflow_depth", g_arch).metrics["max_depth_overall"]
    print(f"\nArch-IR (fully unrolled): {sum(arch_counts.values())} scalar vertices, "
          f"combinational depth {depth}")
    print(f"  {dict(sorted(arch_counts.items()))}")

    # ---- fold design space ---------------------------------------------------
    print(f"\nFold design space (PROXY cost — kernel-count area, per-op latency):")
    print(f"{'factor':>6} | {'kernels':>7} | {'latency':>7} | {'II':>3} | "
          f"{'resources':>9} | {'reg bits':>8} | {'mux bits':>8}")
    print("-" * 66)
    points = []
    for factor in (1, 2, 4, 8, 16):
        p = design_point(g_op, factor=factor)
        g_fold = annotate_folds(g_op, factor=factor)   # folding: Op-IR optimization
        hw = hardware_report(g_fold)
        points.append(p)
        print(f"{factor:>6} | {p.area:>7} | {p.latency:>7} | {p.ii:>3} | "
              f"{len(hw.bindings):>9} | {hw.peak_live_bits:>8} | {hw.mux_bits:>8}")

    frontier = pareto_frontier(points)
    print("\nPareto frontier (area, latency):",
          [(p.area, p.latency) for p in frontier])
    print("\nNOTE: attention (ActMatMul) + softmax reductions stay unfolded by "
          "design —\nfold groups terminate at the all-to-all boundary; the "
          "residual path carries\nlane identity around it. Real LUT cost for "
          "the new ops awaits the Table-I\noracle extension.")
    return 0


if __name__ == "__main__":
    variant = "transformer"
    if "--variant" in sys.argv:
        variant = sys.argv[sys.argv.index("--variant") + 1]
    if variant not in ("transformer", "linformer"):
        print(f"unknown variant {variant!r}; use transformer|linformer")
        sys.exit(2)
    sys.exit(main(variant))
