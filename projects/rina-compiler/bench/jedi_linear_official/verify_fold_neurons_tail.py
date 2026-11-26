"""GATE: the neuron-tiled dense TAIL, on the REAL trained JEDI weights.

Builds the output tail chain (dense4->5->6->7) from the extracted p8x3f graph as a
`fold_dense.emit_folded_dense_chain` — real quantised weights + biases, real
per-feature input/output edge grids (`__iqkif0`), ReLU subsumed by the unsigned
output clip — and checks it, under Verilator, against a faithful numpy oracle of
the SAME op-graph (`fold_dense.chain_oracle`), at several per-layer Q settings.

Two claims:
  1. BIT-EXACT — the tiled RTL tail == the op-graph oracle on real weights, over
     random on-grid inputs. (The op-graph is what Alkaid's fused tail kernel
     implements, so this is the tail's real fixed-point computation.)
  2. FOLD-INVARIANT — every per-layer Q gives bit-identical outputs.

The tail has 64 inputs / a wide accumulator output, so the harness streams x_in /
y_out as 32-bit words (Python does the bit packing). Needs the heterograph env +
verilator (no alkaid venv — this gate is oracle-based, not bridge-based).

    <heterograph-python> verify_fold_neurons_tail.py [graph_dir] [n_samples]
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from optimisation.dense import chain_oracle, emit_folded_dense_chain     # noqa: E402
from optimisation.lane import learned_acc_qint                           # noqa: E402
from ir.graph_import import (fold_pool_scales, load_graph,          # noqa: E402
                          weight_qint)

TAIL = ["q_einsum_dense_batchnorm_4", "q_einsum_dense_batchnorm_5",
        "q_einsum_dense_batchnorm_6", "q_einsum_dense_batchnorm_7"]


def _kif(kernels, name):
    """Per-feature [(k,int,frac), ...] from a consumer's __iqkif0 edge quant."""
    arr = np.asarray(kernels[name + "__iqkif0"])
    sub = arr[:, 0, :] if arr.ndim == 3 else arr        # particle-uniform
    k, i, f = (sub[m].reshape(-1) for m in range(3))
    return [(int(a), int(b), int(c)) for a, b, c in zip(k, i, f)]


def _int_weights(kernels, name):
    """(W_int [F_out][F_in], b_int [F_out], w_frac) on the kernel's uniform grid."""
    Wf = np.asarray(kernels[name])                      # [F_in, F_out] float on-grid
    wq = weight_qint(Wf); wf = wq["frac_bits"]
    W = np.round(Wf * (1 << wf)).astype(np.int64).T     # -> [F_out][F_in]
    b = np.round(np.asarray(kernels[name + "__bias"]) * (1 << wf)).astype(np.int64)
    return W.tolist(), b.tolist(), wf


def build_specs(spec, kernels):
    """Chain specs for the tail: each layer's out grid = the next layer's input
    __iqkif0 (per-feature); the last layer's out grid is its accumulator qint
    (uniform final logits). Returns (specs, in_kif0)."""
    in_kif0 = _kif(kernels, TAIL[0])
    specs = []
    for idx, name in enumerate(TAIL):
        W, b, wf = _int_weights(kernels, name)
        s = {"W": W, "b": b, "w_frac": wf, "b_frac": wf}
        if idx + 1 < len(TAIL):
            s["out_kif"] = _kif(kernels, TAIL[idx + 1])          # per-feature edge
        else:
            nd = next(n for n in spec["nodes"] if n["name"] == name)
            _, acc, _ = learned_acc_qint(nd, np.asarray(kernels[name]))
            s["out_bits"] = acc["int_bits"] + acc["frac_bits"] + 1
            s["out_frac"] = acc["frac_bits"]; s["out_signed"] = True
        specs.append(s)
    return specs, in_kif0


_HARNESS = r"""
#include "V{top}.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
static V{top}* top;
static void tick() {{ top->clk = 0; top->eval(); top->clk = 1; top->eval(); }}
int main(int argc, char** argv) {{
    Verilated::commandArgs(argc, argv);
    top = new V{top};
    int nxw, nyw, cap;
    if (scanf("%d %d %d", &nxw, &nyw, &cap) != 3) return 2;
    for (int k = 0; k < nxw; k++) {{ unsigned w; scanf("%u", &w); top->x_in[k] = w; }}
    top->rst = 1; top->start = 0; tick();
    top->rst = 0;
    top->start = 1; tick();          // x_in already set, held
    top->start = 0;
    int n = 0;
    while (!top->done && n < cap) {{ tick(); n++; }}
    if (!top->done) {{ fprintf(stderr, "done not asserted\n"); return 3; }}
    for (int k = 0; k < nyw; k++) printf("%u\n", (unsigned)top->y_out[k]);
    delete top; return 0;
}}
"""


def _build(tmp: Path, ch, verilator: str) -> Path:
    """Verilate + compile the chain ONCE; return the sim binary path."""
    tmp.mkdir(parents=True, exist_ok=True)
    top = ch.name
    (tmp / f"{top}.v").write_text(ch.verilog)
    for fn, content in ch.memfiles.items():
        (tmp / fn).write_text(content)
    (tmp / "sim_main.cpp").write_text(_HARNESS.format(top=top))
    obj = tmp / "obj"
    r = subprocess.run([verilator, "-Wall", "-Wno-fatal", "--cc", f"{top}.v",
                        "--exe", "sim_main.cpp", "--Mdir", str(obj)],
                       cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j4"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr
    return obj / f"V{top}"


def _exec(binpath: Path, tmp: Path, ch, x: list[int]) -> list[int]:
    """Run the pre-built sim binary for one input vector (cheap; no recompile)."""
    xw, yw = ch.F_in * ch.x_bits, ch.F_out * ch.out_bits
    nxw, nyw = (xw + 31) // 32, (yw + 31) // 32
    big = 0
    for j, v in enumerate(x):
        big |= (int(v) & ((1 << ch.x_bits) - 1)) << (j * ch.x_bits)
    words = [(big >> (32 * k)) & 0xffffffff for k in range(nxw)]
    feed = f"{nxw} {nyw} {ch.latency + 8}\n" + "\n".join(str(w) for w in words) + "\n"
    run = subprocess.run([str(binpath)], input=feed, capture_output=True,
                         text=True, cwd=tmp)
    assert run.returncode == 0, run.stderr
    ybig = sum(int(w) << (32 * k) for k, w in enumerate(run.stdout.split()))
    out = []
    for i in range(ch.F_out):
        v = (ybig >> (i * ch.out_bits)) & ((1 << ch.out_bits) - 1)
        out.append(v - (1 << ch.out_bits) if v & (1 << (ch.out_bits - 1)) else v)
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    graph_dir = argv[0] if argv else str(HERE / "graph_p8x3f")
    n = int(argv[1]) if len(argv) > 1 else 32
    verilator = shutil.which("verilator")
    if verilator is None:
        print("verilator not installed"); return 2
    spec, kernels = fold_pool_scales(*load_graph(graph_dir))
    specs, in_kif0 = build_specs(spec, kernels)
    F_in0 = len(in_kif0)
    slot0 = max(i + f + (1 if k else 0) for (k, i, f) in in_kif0)
    F_outs = [len(s["W"]) for s in specs]
    # modest per-layer Q at three distinct fold levels (keeps the spatial
    # multiplier count bounded); each proven bit-exact + mutually fold-invariant.
    Q_SETS = {"folded": [1, 1, 1, 1], "mixed": [8, 8, 8, 5],
              "wide": [16, 16, 8, 5]}
    rng = np.random.default_rng(0)
    tmp = Path("/tmp/fold_neurons_tail")
    if tmp.exists():
        shutil.rmtree(tmp)

    # build (verilate+compile) each Q-set ONCE
    chains, bins = {}, {}
    for tag, qs in Q_SETS.items():
        for s, q in zip(specs, qs):
            s["Q"] = q
        chains[tag] = emit_folded_dense_chain(f"tail_{tag}", specs,
                                              x_bits=slot0, in_kif0=in_kif0)
        bins[tag] = _build(tmp / tag, chains[tag], verilator)
        print(f"  built {tag} (Q={qs})")

    bad = 0
    for si in range(n):
        x = []
        for (k, i, f) in in_kif0:                # random on-grid first-layer input
            if i + f <= 0:                       # pruned feature -> only 0
                x.append(0); continue
            w = i + f + (1 if k else 0)
            x.append(int(rng.integers(-(1 << (w - 1)), 1 << (w - 1))) if k
                     else int(rng.integers(0, 1 << w)))
        gold = chain_oracle(x, specs, in_kif0=in_kif0)
        outs = {t: _exec(bins[t], tmp / t, chains[t], x) for t in Q_SETS}
        ok_exact = all(outs[t] == gold for t in Q_SETS)
        ok_inv = len({tuple(v) for v in outs.values()}) == 1
        if not (ok_exact and ok_inv):
            bad += 1
            if bad <= 3:
                print(f"  sample {si}: exact={ok_exact} invariant={ok_inv}")
                print(f"    gold ={gold}")
                for t in Q_SETS:
                    print(f"    {t:6}={outs[t]}")

    ch0 = chains["mixed"]
    print(f"\ntail chain: {F_in0} -> {'->'.join(str(o) for o in F_outs)} "
          f"(slot0={slot0}b, y={ch0.F_out}x{ch0.out_bits}b)")
    print(f"Q sets: {Q_SETS}")
    if bad == 0:
        print(f"NEURON-TILED TAIL on real JEDI weights: BIT-EXACT to op-graph oracle "
              f"+ FOLD-INVARIANT ({n}/{n} samples)")
        return 0
    print(f"FAIL: {bad}/{n} samples mismatched")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
