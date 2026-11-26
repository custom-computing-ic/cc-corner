"""
Folded CNN emit: bit-exact oracle + fold-invariance (model-free).

The general (Op-IR-native) emitter had no NUMERICAL oracle in the battery —
the transformer checks gate fold-invariance only, because an untrained model
has no ground truth, and the JEDI opnet oracle lived in a deleted debug
script. A CNN closes that hole without needing a checkpoint: build the graph
with INTEGER weights and wide non-rounding qints, and exact integer
arithmetic in numpy IS the ground truth. So this check gates both:

  1. bit-exactness vs a direct loop-nest conv/pool/dense reference, and
  2. fold-invariance (factor 1 === factor k, bit-identical),

which matters because fold-invariance alone is not correctness — an emitter
can be perfectly self-consistent and still wrong (the JEDI oracle lesson).

What it exercises that no other check does: Gather as a permuted wire bus —
overlapping conv windows (3x3 stride 1) and overlapping pool windows fed
through the lane-major duplication path, plus a network input permuted from a
plain flat image in RTL. Variant `ops` additionally covers 'same' padding
(constant-zero gather taps), LeakyReLU (the exact alpha*x + (1-alpha)*ReLU(x)
identity) and average pooling (the power-of-two post-sum divisor).

Env: heterograph (drives the ~/.venvs/alkaid bridge for the lane kernels).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preservation.harness as H
from emit.alkaid import AlkaidEmitter
from heterograph import HGraph
from lower.nn_to_op import LOWER_NN_TO_OP
from ir.nn import NN_IR
from ir.framework import stamp
from optimisation.network_op import TOP, emit_folded_opnet
from optimisation.plan import annotate_folds
from optimisation.regions import segment_op, split_segments_at_blocks

# Wide enough that nothing rounds or wraps anywhere in the chain: inputs and
# weights are small integers, so every intermediate is an exact integer and
# the RTL must reproduce the reference exactly.
WIDE = {"signed": True, "int_bits": 20, "frac_bits": 0}
# 'ops' variant needs fractional room: the 0.25 leaky slope costs 2 frac bits
# and the /4 average another 2, so f4 keeps every intermediate exact.
WIDE_OPS = {"signed": True, "int_bits": 20, "frac_bits": 4}

IMG = [6, 6, 1]          # HxWxC input image
CONV = dict(cout=3, k=[3, 3], s=[1, 1])      # -> [4,4,3], overlapping windows
POOL = dict(p=[2, 2], s=[1, 1])              # -> [3,3,3], OVERLAPPING windows
DENSE_OUT = 4
ALPHA = 0.25             # pow2 leaky slope: exact, and both Muls are shifts


def build_cnn_nn(variant: str = "base"):
    """NN-IR CNN.

    'base': Input -> Conv2D(valid) -> ReLU -> MaxPool2D -> Flatten -> Dense.
    'ops':  Input -> Conv2D(SAME) -> LeakyReLU -> AvgPool2D -> Flatten -> Dense
            — the second-batch ops (zero pad taps, exact leaky slope, pow2
            average divisor).
    """
    g = HGraph()

    def add(props, *ins):
        v = g.add_vx()
        g.pmap[v] = props
        for u in ins:
            g.add_edge(u, v)
        return v

    same = variant == "ops"
    Q = WIDE_OPS if same else WIDE
    i = add({"_type": "Input", "shape": list(IMG), "qint": Q})
    c = add({"_type": "Conv2D", "in_channels": IMG[2],
             "out_channels": CONV["cout"], "kernel_size": list(CONV["k"]),
             "strides": list(CONV["s"]),
             "padding": "same" if same else "valid",
             "has_bias": True, "qint": Q}, i)
    if same:
        r = add({"_type": "LeakyReLU", "alpha": ALPHA, "qint": Q}, c)
    else:
        r = add({"_type": "ReLU", "qint": Q}, c)
    pool_p = [2, 2] if same else list(POOL["p"])
    pool_s = [2, 2] if same else list(POOL["s"])
    m = add({"_type": "AvgPool2D" if same else "MaxPool2D",
             "pool_size": pool_p, "strides": pool_s, "qint": Q}, r)
    f = add({"_type": "Flatten", "qint": Q}, m)
    oh = IMG[0] if same else (IMG[0] - CONV["k"][0]) // CONV["s"][0] + 1
    ph = (oh - pool_p[0]) // pool_s[0] + 1
    d = add({"_type": "Dense", "in_features": ph * ph * CONV["cout"],
             "out_features": DENSE_OUT, "has_bias": True, "qint": Q}, f)
    add({"_type": "Output", "qint": Q}, d)
    return stamp(g, NN_IR)


def stamp_weights(g_op, seed: int = 5) -> dict:
    """Integer weights/biases onto the Op-IR Consts; return them for the
    reference, keyed (provenance, role)."""
    rng = np.random.default_rng(seed)
    out = {}
    for v in sorted(g_op.vertices):
        p = g_op.pmap[v]
        if p.get("_type") != "Const" or p.get("role") not in ("weight", "bias"):
            continue
        if p.get("values") is not None:
            continue      # LeakyReLU slope Consts carry their own values
        n = int(np.prod(p["shape"]))
        vals = rng.integers(-2, 3, n).astype(float)
        p["values"] = [float(x) for x in vals]
        out[(p["provenance"], p["role"], n)] = vals
    return out


def reference(x, w_conv, b_conv, w_dense, b_dense, variant: str = "base"):
    """Direct loop-nest reference for the chosen variant.

    base: conv(valid) -> relu     -> maxpool -> flatten -> dense
    ops:  conv(SAME)  -> leaky(a) -> avgpool -> flatten -> dense
    """
    same = variant == "ops"
    H_, W_, C = x.shape
    kh, kw = CONV["k"]
    sh, sw = CONV["s"]
    if same:
        oh, ow = -(-H_ // sh), -(-W_ // sw)
        pt = max(0, (oh - 1) * sh + kh - H_) // 2
        pl = max(0, (ow - 1) * sw + kw - W_) // 2
    else:
        oh, ow = (H_ - kh) // sh + 1, (W_ - kw) // sw + 1
        pt = pl = 0
    conv = np.zeros((oh, ow, CONV["cout"]))
    for oy in range(oh):
        for ox in range(ow):
            for co in range(CONV["cout"]):
                acc = b_conv[co]
                for dh in range(kh):
                    for dw in range(kw):
                        iy, ix = oy * sh + dh - pt, ox * sw + dw - pl
                        if not (0 <= iy < H_ and 0 <= ix < W_):
                            continue            # zero pad
                        for ci in range(C):
                            acc += x[iy, ix, ci] * w_conv[dh, dw, ci, co]
                conv[oy, ox, co] = acc
    conv = (np.where(conv > 0, conv, ALPHA * conv) if same
            else np.maximum(conv, 0.0))
    ph, pw = ([2, 2] if same else POOL["p"])
    psh, psw = ([2, 2] if same else POOL["s"])
    qh, qw = (oh - ph) // psh + 1, (ow - pw) // psw + 1
    pool = np.zeros((qh, qw, CONV["cout"]))
    for py in range(qh):
        for px in range(qw):
            for c in range(CONV["cout"]):
                taps = [conv[py * psh + dh, px * psw + dw, c]
                        for dh in range(ph) for dw in range(pw)]
                pool[py, px, c] = (sum(taps) / len(taps)) if same else max(taps)
    return pool.reshape(-1) @ w_dense + b_dense


def main(argv: list[str]) -> int:
    """Usage: [ns] [factors,csv] [da]

    `da` turns on Alkaid's DA/multiplierless optimization for every lane
    kernel. `ops` selects the second-batch variant: Conv2D 'same' padding +
    LeakyReLU + AvgPool2D instead of valid-conv + ReLU + MaxPool."""
    da = "da" in argv
    variant = "ops" if "ops" in argv else "base"
    nums = [a for a in argv if a not in ("da", "ops")]
    ns = int(nums[0]) if nums else 24
    factors = [int(x) for x in nums[1].split(",")] if len(nums) > 1 else [4]
    em = AlkaidEmitter()
    if not em.available():
        print("SKIP: alkaid venv not available")
        return 2
    if shutil.which("verilator") is None:
        print("SKIP: verilator not on PATH")
        return 2

    g_nn = build_cnn_nn(variant)
    g = LOWER_NN_TO_OP.run(g_nn)
    wts = stamp_weights(g)
    kh, kw = CONV["k"]
    n_cw = kh * kw * IMG[2] * CONV["cout"]
    w_conv = next(v for (pv, role, n), v in wts.items()
                  if role == "weight" and n == n_cw).reshape(
                      kh, kw, IMG[2], CONV["cout"])
    b_conv = next(v for (pv, role, n), v in wts.items()
                  if role == "bias" and n == CONV["cout"])
    w_dense = next(v for (pv, role, n), v in wts.items()
                   if role == "weight" and n % DENSE_OUT == 0
                   and n != n_cw).reshape(-1, DENSE_OUT)
    b_dense = next(v for (pv, role, n), v in wts.items()
                   if role == "bias" and n == DENSE_OUT)

    annotate_folds(g, factor=1)
    plan = split_segments_at_blocks(g, segment_op(g))
    print(f"plan: {len(plan.segments)} segments "
          f"({', '.join(f'{s.id}:N={s.N}/{s.kind}' for s in plan.segments)}), "
          f"{len(plan.blocks)} blocks", flush=True)

    tag = ("fold_cnn" + ("_ops" if variant == "ops" else "")
           + ("_da" if da else ""))
    work = H.REPO / "bench" / "cnn_synthetic" / "out" / tag
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    def emit(factor, label):
        meta = emit_folded_opnet(g, plan, em, work / label, factor=factor,
                                 optimize=da, cmvm=da)
        print(f"  {label}: factor {factor}, optimize={da} -> "
              f"{meta['verilog'].count(chr(10))} lines", flush=True)
        return meta

    ref_meta = emit(1, "ref_f1")
    assert len(ref_meta["net_inputs"]) == 1, ref_meta["net_inputs"]
    ni = ref_meta["net_inputs"][0]
    n_in, ew, fr_in = ni["n_el"], ni["pitch"], ni["frac"]
    assert n_in == int(np.prod(IMG)), (
        f"net input carries {n_in} elements, expected the flat image "
        f"{int(np.prod(IMG))} (gather should permute in RTL, not on the host)")

    rng = np.random.default_rng(11)
    xv = rng.integers(-4, 5, size=(ns, n_in)).astype(float)

    def xbits(row):
        bits = [0] * ni["bits"]
        for e, val in enumerate(row):
            raw = int(round(val * 2.0 ** fr_in)) & ((1 << ew) - 1)
            for b in range(ew):
                bits[e * ew + b] = (raw >> b) & 1
        return bits

    def run(meta, label):
        sim = H.render_harness(TOP, family="donepoll")
        mfs = []
        for _rid, rec in meta["regions"].items():
            for kf in rec["kern"]["files"]:
                mdir = Path(kf).parent / "memfiles"
                if mdir.exists():
                    mfs += list(mdir.glob("*.mem"))
        bdir = work / f"sim_{label}"
        exe = H.verilate(bdir, meta["verilog"], sim, TOP, memfiles=mfs)
        NO, EW = meta["out_elems"], meta["out_fmt"]["pitch"]
        header = [ns, ni["bits"], NO, EW]
        rows = [[xbits(xv[i])] for i in range(ns)]
        res = H.run_sim(exe, H.serialize_stdin(header, rows), cwd=bdir)
        out_sl = [(0, EW)] * NO
        # per-element signedness when the emitter provides it (DA can prove
        # individual outputs unsigned and pack them at full slot width)
        sel = meta["out_fmt"].get("sel") or [meta["out_fmt"]["signed"]] * NO
        out_q = [(-1 if sel[e % len(sel)] else 1, 0,
                  2.0 ** -meta["out_fmt"]["frac"]) for e in range(NO)]
        out = np.zeros((len(res.lines), NO))
        for i, ln in enumerate(res.lines):
            out[i] = H.decode_fields(list(map(int, ln.split())), out_sl, out_q)
        return out

    gold = np.stack([reference(xv[i].reshape(*IMG), w_conv, b_conv,
                               w_dense, b_dense, variant) for i in range(ns)])
    r_ref = run(ref_meta, "ref_f1")
    exact_ref = float(np.mean(np.all(r_ref == gold, axis=1)))
    print(f"ORACLE  spatial f1 : {int(exact_ref * ns)}/{ns} exact")

    per_factor: dict[str, dict] = {}
    ok = exact_ref == 1.0
    for f2 in factors:
        r_fold = run(emit(f2, f"fold_f{f2}"), f"fold_f{f2}")
        ex = float(np.mean(np.all(r_fold == gold, axis=1)))
        inv = bool(np.array_equal(r_ref, r_fold))
        mx = float(np.max(np.abs(r_fold - gold)))
        print(f"ORACLE  folded  f{f2} : {int(ex * ns)}/{ns} exact, "
              f"max|err| {mx};  FOLD-INVARIANT f1=={f2}: {inv}")
        per_factor[str(f2)] = {"exact": ex, "max_abs_err": mx,
                               "fold_invariant": inv}
        ok = ok and inv and ex == 1.0

    verdict = {"check": tag, "variant": variant, "n_samples": ns,
               "optimize": bool(da), "factors": factors,
               "image": IMG, "conv": CONV, "pool": POOL,
               "exact_spatial": exact_ref, "per_factor": per_factor,
               "gates": "bit-exact vs loop-nest reference AND fold-invariance",
               "emitter": "optimisation.network_op.emit_folded_opnet (OpPlan)"}
    (work / "result.json").write_text(__import__("json").dumps(verdict, indent=2))
    print(("PASS" if ok else "FAIL") + f" — {work / 'result.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(H.guard_main(main)())
