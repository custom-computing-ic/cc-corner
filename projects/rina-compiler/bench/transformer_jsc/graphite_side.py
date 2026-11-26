"""
Graphite side of the transformer comparison (run in the HETEROGRAPH env):

    <heterograph-python> bench/transformer_jsc/graphite_side.py

Builds the SAME single-head transformer topology alkaid_side.py traced
(embed -> MHA with q/k/v/o projections + biases -> residual -> FFN ->
residual -> pool -> head), attaches the SAME HGQ2-quantised kernels dumped
in out/graph/, and runs the fold sweep with REAL cost:

  - const-weight MatMuls: Alkaid's `cmvm_solve` via the Stage-4 oracle
    (per-lane kernel, x lanes_P) — identical to the JEDI comparison.
  - everything else (ActMatMul, Sub, Mul, UnaryLUT, MaxReduce, Add, ReLU):
    Alkaid's Table-I analytical formulas (trace/passes/surrogate.py at the
    default HWConfig(adder_size=1, carry_size=1)):
        add/sub:    bw - 1 LUTs per scalar
        mul:        b0 * b1 LUTs per scalar
        relu:       0.666 * bw LUTs per scalar
        lookup:     out_bw * 2^max(0, bw_in - 6) LUTs per scalar (ROM decomp;
                    Alkaid's exact number dedups table content — upper bound)
        pairwise max (our ReLU(a-b)+b decomposition): 2 adds + 1 relu

Caveats mirroring the JEDI report: activation precisions are a uniform
proxy (not HGQ's learned per-tensor widths); LUT numbers are pre-P&R
analytical; latency mixes real CMVM latency with per-op proxies.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_ROOT = HERE.parents[1]
sys.path.insert(0, str(_ROOT))

from heterograph import HGraph

from ir.framework import stamp
from ir.op import OP_IR
from optimisation.plan import (FOLD_NS, annotate_folds, fold_summary,
                       validate_fold_annotation)
from optimisation.scheduler import schedule
from optimisation.dse import DesignPoint, pareto_frontier
from emit.alkaid_cost import (
    AlkaidCostModel,
    alkaid_cost_fn,
    annotate_alkaid_cost,
    real_area_luts,
)
from emit.alkaid import AlkaidEmitter
from lower.op_to_arch import LOWER_OP_TO_ARCH

S, F, D, FFN, CLASSES = 16, 16, 8, 16, 5

# Activation precisions matched to the HGQ2 model's actual (untrained-default)
# quantizers, read off the .keras: every layer input quantizer is kif
# (k=1,i=2,f=6) = 9-bit signed — including the softmax exp/inv tables' own
# input quantizers, which re-quantize whatever feeds them back to 9 bits.
# Table outputs are (k=0,i=2,f=6) = 8-bit unsigned.
QA = {"signed": True, "int_bits": 2, "frac_bits": 6}     # 9b activations (iq)
QU = {"signed": False, "int_bits": 2, "frac_bits": 6}    # 8b table outputs (oq)
QS = QA   # exp-sum as seen by the inv table (its iq re-quantizes to 9b)


def _bits(q: dict) -> int:
    """Total bit width of a qint dict (sign + int + frac)."""
    return int(bool(q["signed"])) + q["int_bits"] + q["frac_bits"]


# ---------- Table-I per-scalar formulas (HWConfig(1,1)) ----------------------

def add_luts(bw: int) -> float:
    """Table-I LUT cost of a `bw`-bit add/sub (>= 1)."""
    return max(bw - 1, 1)


def mul_luts(b0: int, b1: int) -> float:
    """Table-I LUT cost of a b0×b1-bit multiply."""
    return b0 * b1


def relu_luts(bw: int) -> float:
    """Table-I LUT cost of a `bw`-bit ReLU."""
    return 0.666 * bw


def lut_luts(bw_in: int, bw_out: int) -> float:
    """Table-I LUT cost of a ROM lookup (bw_in -> bw_out; upper bound, no dedup)."""
    return bw_out * (2.0 ** max(0, bw_in - 6))


def max_luts(bw: int) -> float:
    """Table-I LUT cost of a pairwise max via the ReLU(a-b)+b decomposition."""
    return 2 * add_luts(bw) + relu_luts(bw)


# ---------- build the Op-IR twin of the HGQ2 model ----------------------------

def _load_kernels(kdir: Path, linformer: bool = False
                  ) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    """Load the HGQ2-quantised kernels/biases, reshaped to 2-D [K, N]."""
    out = {}
    names = ["embed", "mha_q", "mha_k", "mha_v", "mha_o", "ffn1",
             "ffn2", "head"]
    if linformer:
        names += ["mha_ek", "mha_ev"]
    for lname in names:
        kern = np.load(kdir / f"{lname}.kernel.npy")
        if lname in ("mha_ek", "mha_ev"):
            # HGQ dumps the sequence projection as [S, K_PROJ]; our Op-IR
            # models it as ActMatMul(E [K_PROJ, S] @ act [S, D]) — transpose.
            out[lname] = (kern.T.astype(np.float32), None)
            continue
        if kern.ndim == 3:
            # keras MHA einsum kernels: q/k/v are [D, H, key_dim] -> [D, H*kd];
            # the output projection is [H, key_dim, D] -> [H*kd, D].
            if lname == "mha_o":
                kern = kern.reshape(-1, kern.shape[-1])
            else:
                kern = kern.reshape(kern.shape[0], -1)
        bpath = kdir / f"{lname}.bias.npy"
        bias = np.load(bpath).reshape(-1) if bpath.exists() else None
        out[lname] = (kern.astype(np.float32), bias)
    return out


def build(kdir: Path, linformer: bool = False):
    """Return (op graph, weights_by_matmul_name, name->vertex map)."""
    kernels = _load_kernels(kdir, linformer)
    g = HGraph()
    names: dict[str, int] = {}

    def add(name: str, props: dict) -> int:
        """Add a named Op-IR vertex with `props` (default qint QA); return its id."""
        v = g.add_vx()
        g.pmap[v] = {**props, "qint": props.get("qint", QA)}
        names[name] = v
        return v

    def edge(s: int, t: int, port: int | None = None) -> None:
        """Connect s -> t, tagging the input `port` index when given."""
        g.add_edge(s, t)
        if port is not None:
            g.pmap[(s, t)] = {"port": port}

    def dense(name: str, src: int, k: int, n: int,
              lead: int = S, relu: bool = False) -> int:
        """Add a k->n dense (Const weight + MatMul + bias Add, optional ReLU)
        off `src` with the layer's real quantised kernel; return its output vertex."""
        shape = [lead, n] if lead else [n]
        kern, bias = kernels[name]
        w = add(f"{name}.w", {"_type": "Const", "shape": [k, n], "role": "weight",
                              "values": [float(c) for c in kern.flatten()]})
        mm = add(f"{name}.mm", {"_type": "MatMul", "shape": shape})
        edge(src, mm); edge(w, mm)
        b = add(f"{name}.b", {"_type": "Const", "shape": [n], "role": "bias",
                              "values": [float(c) for c in bias] if bias is not None
                              else None})
        a = add(f"{name}.add", {"_type": "Add", "shape": shape})
        edge(mm, a); edge(b, a)
        if relu:
            r = add(f"{name}.relu", {"_type": "ReLU", "shape": shape,
                                     "qint": {"signed": False, "int_bits": 2,
                                              "frac_bits": 6}})
            edge(a, r)
            return r
        return a

    x = add("x", {"_type": "Const", "shape": [S, F], "role": "input"})
    h0 = dense("embed", x, F, D)
    q = dense("mha_q", h0, D, D)

    if linformer:
        # HGQ2 order: project the sequence axis S -> K_PROJ first (Const E
        # [K_PROJ, S] via ActMatMul, no bias), THEN the k/v dense projections
        # run on the shortened sequence. K_PROJ from the dumped projection
        # kernel itself (stored transposed to [K_PROJ, S] by _load_kernels).
        K_PROJ = kernels["mha_ek"][0].shape[0]

        def linproj(pname: str) -> int:
            """Add the Linformer sequence projection (Const E [K_PROJ,S] via
            ActMatMul) for `pname`; return its ActMatMul vertex."""
            ek, _ = kernels[pname]
            e_w = add(f"{pname}.w", {"_type": "Const", "shape": [K_PROJ, S],
                                     "role": "weight",
                                     "values": [float(c) for c in ek.flatten()]})
            amm = add(f"{pname}.mm", {"_type": "ActMatMul",
                                      "shape": [K_PROJ, D]})
            edge(e_w, amm, port=0); edge(h0, amm, port=1)
            return amm
        k = dense("mha_k", linproj("mha_ek"), D, D, lead=K_PROJ)
        v = dense("mha_v", linproj("mha_ev"), D, D, lead=K_PROJ)
    else:
        k = dense("mha_k", h0, D, D)
        v = dense("mha_v", h0, D, D)

    seq = K_PROJ if linformer else S   # width of the attention (softmax) axis

    # The softmax DENOMINATOR quantizer must hold the reduction. Stable
    # softmax gives sexp = exp(scores - rowmax) in (0, 1], so ssum = Σ sexp
    # over `seq` lands in (0, seq]. The untrained-default per-tensor
    # activation grid (QS = QA, int_bits=2 -> [-4, 3.98)) CANNOT hold that
    # for seq >= 4: the sum wraps (Alkaid's Quantize is overflow_mode=WRAP by
    # default), the inv table then sees a garbage operand, and attention
    # saturates at the rail. A correct QSoftmax generator sizes the
    # accumulator to its reduction; do that here (int_bits = ceil(log2 seq)
    # + 1 headroom, holds the all-equal-scores worst case sum == seq exactly
    # plus rounding slack). frac unchanged; signed kept (the inv table's
    # input domain widens with it — correct). A TRAINED model would carry a
    # calibrated denominator quantizer of at least this width; this is not a
    # model-specific hack but the accumulator-sizing any softmax lowering owes.
    qs = {"signed": QS["signed"],
          "int_bits": max(QS["int_bits"], math.ceil(math.log2(seq)) + 1),
          "frac_bits": QS["frac_bits"]}

    scores = add("scores", {"_type": "ActMatMul", "shape": [S, seq],
                            "transpose_b": True})
    edge(q, scores, port=0); edge(k, scores, port=1)
    m = add("smax", {"_type": "MaxReduce", "axis": 1, "keepdims": True,
                     "shape": [S, 1]})
    edge(scores, m)
    dsub = add("ssub", {"_type": "Sub", "shape": [S, seq]})
    edge(m, dsub, port=0); edge(scores, dsub, port=1)
    e = add("sexp", {"_type": "UnaryLUT", "table": "exp", "shape": [S, seq],
                     "qint": QU})
    edge(dsub, e)
    ssum = add("ssum", {"_type": "SumReduce", "axis": 1, "keepdims": True,
                        "shape": [S, 1], "qint": qs})
    edge(e, ssum)
    inv = add("sinv", {"_type": "UnaryLUT", "table": "inv", "shape": [S, 1],
                       "qint": QU})
    edge(ssum, inv)
    attn = add("attn", {"_type": "Mul", "shape": [S, seq], "qint": QU})
    edge(e, attn); edge(inv, attn)
    ctx = add("ctx", {"_type": "ActMatMul", "shape": [S, D]})
    edge(attn, ctx, port=0); edge(v, ctx, port=1)

    o = dense("mha_o", ctx, D, D)
    res1 = add("res1", {"_type": "Add", "shape": [S, D]})
    edge(o, res1); edge(h0, res1)
    f1 = dense("ffn1", res1, D, FFN, relu=True)
    f2 = dense("ffn2", f1, FFN, D)
    res2 = add("res2", {"_type": "Add", "shape": [S, D]})
    edge(f2, res2); edge(res1, res2)
    pool = add("pool", {"_type": "SumReduce", "axis": 0, "shape": [D],
                        "qint": QA})   # head's iq re-quantizes to 9b
    edge(res2, pool)
    logits = dense("head", pool, D, CLASSES, lead=0)
    out = add("out", {"_type": "Output", "shape": [CLASSES]})
    edge(logits, out)

    # real HGQ2-quantised kernels, keyed by MatMul vertex id (for the oracle)
    weights = {names[f"{lname}.mm"]: kern for lname, (kern, _b) in kernels.items()}
    stamp(g, OP_IR)
    return g, weights, names


# ---------- Table-I annotation for non-CMVM ops -------------------------------

def annotate_table1(g_fold: HGraph) -> None:
    """Stamp alkaid_luts on every non-MatMul compute vertex.

    For folded vertices alkaid_luts is PER-LANE (real_area_luts multiplies by
    lanes_P); for unfolded vertices it is the full op cost.

    Bit growth: HGQ2 leaves layer outputs unquantised (enable_oq=False), so
    values grow until the next input quantizer narrows them. We track a
    per-vertex VALUE width: ActMatMul outputs grow to b0+b1+ceil(log2 K);
    Sub/MaxReduce operate at their inputs' grown width (the stable-softmax
    max-subtract happens BEFORE the exp table's 9-bit input quantizer).
    UnaryLUT inputs are priced at the table's own iq width (9b) — the table
    re-quantizes. MatMul activations are iq-narrowed by construction.
    """
    import math

    def fold(v):
        """Merged op + fold props view of vertex v (READ-ONLY; the alkaid_luts
        writes below go through the live fold slice)."""
        return {**g_fold.pmap[v], **g_fold.pmap[v].get(FOLD_NS, {})}

    def elems(shape):
        """Element count of `shape` (product of dims)."""
        n = 1
        for d_ in shape:
            n *= d_
        return n

    TABLE_IQ_BITS = 1 + QA["int_bits"] + QA["frac_bits"]   # 9

    # ---- pass 1: propagate grown value widths in topo order -----------------
    def topo():
        """Topological order of the fold graph (post-order DFS, reversed)."""
        seen, order = set(), []
        def dfs(v):
            """Post-order DFS from v, appending to `order`."""
            seen.add(v)
            for u in g_fold.out_vx(v):
                if u not in seen:
                    dfs(u)
            order.append(v)
        for v in g_fold.vertices:
            if v not in seen:
                dfs(v)
        return reversed(order)

    width: dict[int, int] = {}
    for v in topo():
        fs = fold(v)
        op = fs.get("_type")
        declared = _bits(fs["qint"]) if fs.get("qint") else 0
        ins = list(g_fold.in_vx(v))
        in_w = [width.get(u, _bits(fold(u).get("qint") or fs["qint"]))
                for u in ins]
        if op == "ActMatMul":
            a_shape = fold(ins[0]).get("shape", fs["shape"])
            K = a_shape[-1]
            width[v] = in_w[0] + in_w[1] + max(1, math.ceil(math.log2(K)))
        elif op in ("Sub", "MaxReduce"):
            width[v] = max(in_w) + (1 if op == "Sub" else 0)
        elif op == "MatMul":
            width[v] = declared      # next layer's iq narrows (CMVM internal
        else:                        # growth is inside cmvm_solve's number)
            width[v] = declared

    # ---- pass 2: price -------------------------------------------------------
    for v in g_fold.vertices:
        fs = fold(v)
        op = fs.get("_type")
        if op in (None, "Const", "Output", "MatMul"):
            continue
        shape = fs["shape"]
        n_out = elems(shape)
        N = fs.get("parallelism_N", 1)
        bw = _bits(fs["qint"])
        ins = list(g_fold.in_vx(v))
        in_w = [width.get(u, bw) for u in ins]

        if op == "ActMatMul":
            b0, b1 = in_w[0], in_w[1]
            a_shape = fold(ins[0]).get("shape", shape)
            K = a_shape[-1]
            acc = width[v]
            cost = n_out * (K * mul_luts(b0, b1) + (K - 1) * add_luts(acc))
            lat = 3
        elif op in ("Add", "Sub"):
            cost = n_out * add_luts(max(in_w) if op == "Sub" else bw); lat = 1
        elif op == "Mul":
            cost = n_out * mul_luts(in_w[0], in_w[1]); lat = 1
        elif op == "ReLU":
            cost = n_out * relu_luts(bw); lat = 1
        elif op == "UnaryLUT":
            cost = n_out * lut_luts(TABLE_IQ_BITS, bw); lat = 1
        elif op == "SumReduce":
            in_shape = fold(ins[0])["shape"]
            K = in_shape[fs["axis"]]
            cost = n_out * (K - 1) * add_luts(bw); lat = 1
        elif op == "MaxReduce":
            in_shape = fold(ins[0])["shape"]
            K = in_shape[fs["axis"]]
            cost = n_out * (K - 1) * max_luts(width[v]); lat = 1
        else:
            continue

        # folded vertices store per-lane cost (area model multiplies by P);
        # write through the LIVE fold slice (fold() returns a merged copy)
        slc = g_fold.pmap[v][FOLD_NS]
        slc["alkaid_luts"] = cost / N if fs.get("fold_group") is not None else cost
        slc["alkaid_latency"] = lat
    issues = validate_fold_annotation(g_fold)
    if issues:
        raise RuntimeError(f"table1 annotation broke the fold policy:\n{issues}")


# ---------- Verilog emission (Stage-7 bridge) ---------------------------------

def emit(g_op: HGraph) -> int:
    """Emit the fully-unrolled transformer as REAL Verilog via Alkaid's RTL
    backend (Arch-IR -> CombLogic -> RTLModel). Combinational v1 — Alkaid's
    pipeliner needs per-op latencies the bridge doesn't carry yet.

    Bit-exactness caveat: Graphite stamps tensor-level qints on scalar
    intermediates (no bit-growth inference), so ALIR's per-op quantization
    truncates where the 9-bit iq proxy is narrower than the true growth.
    The hardware is real and self-consistent with Graphite's IR; matching
    HGQ bit-for-bit needs inferred widths (Alkaid-frontend territory).
    """
    emitter = AlkaidEmitter()
    if not emitter.available():
        print("alkaid venv not available — cannot emit")
        return 2
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    out_dir = HERE / "out" / "graphite_rtl"
    print(f"Arch-IR: {len(g_arch.vertices)} scalar vertices -> emitting via "
          f"Alkaid RTL backend ...")
    res = emitter.emit_verilog(g_arch, out_dir, "jsc_transformer_graphite")
    print(f"emitted {len(res['verilog_files'])} Verilog files, "
          f"{res['verilog_lines']:,} lines, {res['n_ops']:,} ALIR ops, "
          f"{res['n_tables']} lookup tables -> {res['out_dir']}")
    return 0


# ---------- the sweep ---------------------------------------------------------

def main() -> int:
    """Build the Op-IR twin of the HGQ2 model, cost the fold sweep with REAL
    Alkaid LUTs, and compare fold=1 against Alkaid's fully-unrolled result.
    With `--emit`, emit the unrolled design as Verilog instead. Returns 0 on
    success, 1 on invalid Op-IR, 2 if the kernel dump / alkaid venv is missing."""
    kdir = HERE / "out" / "graph"
    if not kdir.exists():
        print("run alkaid_side.py first (alkaid venv) to dump kernels")
        return 2
    g_op, weights, _ = build(kdir)
    rep = OP_IR.validate(g_op)
    if not rep.ok:
        print("Op-IR INVALID:\n", rep); return 1

    if "--emit" in sys.argv:
        return emit(g_op)

    alkaid_result = json.loads((HERE / "out" / "alkaid_result.json").read_text())
    model = AlkaidCostModel()
    print(f"Graphite on the SAME HGQ2 transformer (S={S}, d={D}, full attention); "
          f"alkaid venv: {model.available()}")

    points = []
    print(f"\n{'factor':>6} | {'REAL LUTs':>10} | {'latency':>8} | {'II':>4}")
    print("-" * 40)
    for factor in (1, 2, 4, 8, 16):
        g_fold = annotate_folds(g_op, factor=factor)   # folding: Op-IR optimization
        annotate_alkaid_cost(g_fold, model, weights_by_node=weights)
        annotate_table1(g_fold)
        sched = schedule(g_fold, cost=alkaid_cost_fn).metrics()
        area = round(real_area_luts(g_fold))
        p = DesignPoint(factor=factor, area=area,
                        latency=sched["schedule_length"],
                        ii=sched["initiation_interval_proxy"],
                        throughput=sched["throughput_proxy"],
                        num_groups=fold_summary(g_fold)["num_groups"])
        points.append(p)
        print(f"{factor:>6} | {p.area:>10,} | {p.latency:>8} | {p.ii:>4}")

    frontier = pareto_frontier(points)
    print("\nPareto frontier:", [(p.area, p.latency) for p in frontier])
    print(f"\nAlkaid (same model, fully unrolled, bit-exact): "
          f"{alkaid_result['predicted_LUTs']:,.0f} LUTs, "
          f"{alkaid_result['latency_cycles']} cycles "
          f"({alkaid_result['part_name']})")
    a1 = points[0].area
    print(f"Graphite fold=1 / Alkaid ratio: {a1 / alkaid_result['predicted_LUTs']:.2f}x")

    (HERE / "out" / "graphite_result.json").write_text(json.dumps(
        {"points": [p.__dict__ for p in points],
         "frontier": [p.__dict__ for p in frontier],
         "alkaid": alkaid_result}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
