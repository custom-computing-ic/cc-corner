"""Bit-exact + fold-invariance verification of the neuron-tiled dense emit
(fold_dense.py).

Two claims, proven under verilator (skipped where unavailable):
  1. FOLD-INVARIANCE — computing Q of the F_out neurons per cycle over
     ceil(F_out/Q) steps yields the SAME F_out results at every Q. Tiling
     changes area/latency, never the function.
  2. BIT-EXACT to the numpy fixed-point oracle (`dense_oracle`).

Coverage spans the real-data capabilities: uniform + PER-NEURON output grids
(the real `__iqkif` edge quant), SIGNED + UNSIGNED inputs (real tail inputs are
unsigned post-ReLU), and ragged/padded tiles. A verilator-free test checks the
ROM memfile round-trips the weights, incl. on a real extracted JEDI layer.
"""
from __future__ import annotations

import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from optimisation.dense import (_signed_width, chain_oracle, dense_oracle,
                        emit_folded_dense, emit_folded_dense_chain)

verilator = shutil.which("verilator")
HERE = Path(__file__).resolve().parent
JEDI = HERE.parent / "bench" / "jedi_linear_official"


# ---------- small fixed-point dense problems --------------------------------

def _problem(seed: int, *, x_signed=True):
    rnd = random.Random(seed)
    F_out, F_in = 6, 4
    x_bits, x_frac = 6, 3
    w_frac, b_frac = 4, 4
    W = [[rnd.randint(-8, 7) for _ in range(F_in)] for _ in range(F_out)]
    b = [rnd.randint(-16, 15) for _ in range(F_out)]
    if x_signed:
        x = [rnd.randint(-(1 << (x_bits - 1)), (1 << (x_bits - 1)) - 1)
             for _ in range(F_in)]
    else:
        x = [rnd.randint(0, (1 << x_bits) - 1) for _ in range(F_in)]
    kw = dict(x_bits=x_bits, x_frac=x_frac, x_signed=x_signed,
              w_frac=w_frac, b_frac=b_frac)
    return W, b, x, kw


# ---------- verilator-free: the ROM memfile round-trips the weights ---------

def test_memfile_encodes_weights() -> None:
    W, b, _, kw = _problem(1)
    fd = emit_folded_dense("dtile", W, b, Q=2, out_bits=8, out_frac=2, **kw)
    (mem,) = fd.memfiles.values()
    words = [int(line, 16) for line in mem.split()]
    assert len(words) == fd.F_out
    flat = [W[i][j] for i in range(fd.F_out) for j in range(fd.F_in)]
    wb = _signed_width(min(flat), max(flat))
    for i, word in enumerate(words):                    # weights are the low bits
        for j in range(fd.F_in):
            raw = (word >> (j * wb)) & ((1 << wb) - 1)
            val = raw - (1 << wb) if raw & (1 << (wb - 1)) else raw
            assert val == W[i][j], f"neuron {i} weight {j}: {val} != {W[i][j]}"


# ---------- verilator sim harness -------------------------------------------

_HARNESS = r"""
#include "V{top}.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <vector>
static V{top}* top;
static void tick() {{ top->clk = 0; top->eval(); top->clk = 1; top->eval(); }}
int main(int argc, char** argv) {{
    Verilated::commandArgs(argc, argv);
    int F_in, x_bits, F_out, out_bits, T;
    if (scanf("%d %d %d %d %d", &F_in, &x_bits, &F_out, &out_bits, &T) != 5) return 2;
    std::vector<long long> x(F_in);
    for (int j = 0; j < F_in; j++) scanf("%lld", &x[j]);
    top = new V{top};
    unsigned long long xmask = (1ULL << x_bits) - 1;
    unsigned long long xb = 0;
    for (int j = 0; j < F_in; j++) xb |= (x[j] & xmask) << (j * x_bits);
    top->rst = 1; top->start = 0; top->x_in = xb; tick();
    top->rst = 0;
    top->start = 1; tick();          // arm; x_in held constant across steps
    top->start = 0;
    for (int s = 0; s < T; s++) tick();
    if (!top->done) {{ fprintf(stderr, "done not asserted\n"); return 3; }}
    unsigned long long yb = (unsigned long long)top->y_out;
    unsigned long long omask = (1ULL << out_bits) - 1;
    for (int i = 0; i < F_out; i++) {{
        long long v = (long long)((yb >> (i * out_bits)) & omask);
        if (v & (1LL << (out_bits - 1))) v -= (1LL << out_bits);  // sign-extend slot
        printf("%lld\n", v);
    }}
    delete top; return 0;
}}
"""


def _run_dense_sim(tmp: Path, fd, x: list[int]) -> list[int]:
    tmp.mkdir(parents=True, exist_ok=True)
    top = fd.name
    (tmp / f"{top}.v").write_text(fd.verilog)
    for fn, content in fd.memfiles.items():
        (tmp / fn).write_text(content)
    (tmp / "sim_main.cpp").write_text(_HARNESS.format(top=top))
    obj = tmp / "obj"
    r = subprocess.run(
        [verilator, "-Wall", "-Wno-fatal", "--cc", f"{top}.v",
         "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j2"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr
    header = f"{fd.F_in} {fd.x_bits} {fd.F_out} {fd.out_bits} {fd.T}"
    feed = header + "\n" + " ".join(str(v) for v in x) + "\n"
    run = subprocess.run([str(obj / f"V{top}")], input=feed,
                         capture_output=True, text=True, cwd=tmp)  # $readmemh cwd
    assert run.returncode == 0, run.stderr
    return [int(t) for t in run.stdout.split()]


def _sweep_Q(tmp: Path, W, b, kw, x, oracle_kw, qs, mem_tag) -> None:
    """Emit at every Q, assert bit-exact to the oracle AND identical across Q."""
    okw = {k: v for k, v in kw.items() if k != "x_bits"}   # oracle needs no x_bits
    gold = dense_oracle(x, W, b, **okw, **oracle_kw)
    seen = {}
    for Q in qs:
        fd = emit_folded_dense(f"{mem_tag}_q{Q}", W, b, Q=Q, **kw, **oracle_kw)
        seen[Q] = _run_dense_sim(tmp / f"q{Q}", fd, x)
        assert seen[Q] == gold, f"Q={Q}: {seen[Q]} != oracle {gold}"
    assert len({tuple(v) for v in seen.values()}) == 1, "not fold-invariant"


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_uniform_grid_signed(tmp_path: Path, seed: int) -> None:
    W, b, x, kw = _problem(seed, x_signed=True)
    _sweep_Q(tmp_path, W, b, kw, x, dict(out_bits=8, out_frac=2, out_signed=True),
             (len(W), 3, 2, 1), f"u{seed}")


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
def test_unsigned_input(tmp_path: Path) -> None:
    # real JEDI tail inputs are unsigned (post-ReLU, iq_kif k=0)
    W, b, x, kw = _problem(5, x_signed=False)
    _sweep_Q(tmp_path, W, b, kw, x, dict(out_bits=9, out_frac=2, out_signed=True),
             (len(W), 2, 1), "uns")


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
def test_per_neuron_output_grids(tmp_path: Path) -> None:
    # heterogeneous per-neuron (k,int,frac) edge quant — the real __iqkif case.
    W, b, x, kw = _problem(9, x_signed=True)          # acc_frac = 3+4 = 7
    out_kif = [(1, 2, 2), (1, 3, 1), (1, 2, 3), (1, 1, 4), (1, 4, 0), (1, 2, 2)]
    _sweep_Q(tmp_path, W, b, kw, x, dict(out_kif=out_kif), (len(W), 3, 2, 1), "pn")


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
def test_padded_tile_masks_extra_neurons(tmp_path: Path) -> None:
    # F_out=6, Q=4 -> T=2, last step has 2 pad lanes; must not corrupt y_out.
    W, b, x, kw = _problem(7)
    _sweep_Q(tmp_path, W, b, kw, x, dict(out_bits=8, out_frac=2, out_signed=True),
             (4,), "pad")


# ---------- real extracted JEDI weights flow through the ROM ----------------

def _width(k, i, f):
    return i + f + (1 if k else 0)


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
def test_per_feature_input_grids(tmp_path: Path) -> None:
    # heterogeneous per-feature INPUT edge quant (the real inter-layer __iqkif):
    # mixed signed/unsigned, different fracs -> each aligned to the common frac.
    rnd = random.Random(21)
    F_out = 5
    in_kif = [(1, 2, 1), (0, 1, 3), (1, 3, 0), (0, 2, 2)]
    slot = max(_width(*t) for t in in_kif)
    W = [[rnd.randint(-8, 7) for _ in range(len(in_kif))] for _ in range(F_out)]
    b = [rnd.randint(-16, 15) for _ in range(F_out)]
    x = []
    for (k, i, f) in in_kif:
        w = _width(k, i, f)
        x.append(rnd.randint(-(1 << (w - 1)), (1 << (w - 1)) - 1) if k
                 else rnd.randint(0, (1 << w) - 1))
    gold = dense_oracle(x, W, b, in_kif=in_kif, w_frac=4, b_frac=4,
                        out_bits=10, out_frac=3, out_signed=True)
    seen = {}
    for Q in (F_out, 2, 1):
        fd = emit_folded_dense("pfin", W, b, x_bits=slot, in_kif=in_kif,
                               w_frac=4, b_frac=4, Q=Q, out_bits=10, out_frac=3,
                               out_signed=True)
        seen[Q] = _run_dense_sim(tmp_path / f"q{Q}", fd, x)
        assert seen[Q] == gold, f"Q={Q}: {seen[Q]} != oracle {gold}"
    assert len({tuple(v) for v in seen.values()}) == 1


_CHAIN_HARNESS = r"""
#include "V{top}.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <vector>
static V{top}* top;
static void tick() {{ top->clk = 0; top->eval(); top->clk = 1; top->eval(); }}
int main(int argc, char** argv) {{
    Verilated::commandArgs(argc, argv);
    int F_in, x_bits, F_out, out_bits, cap;
    if (scanf("%d %d %d %d %d", &F_in, &x_bits, &F_out, &out_bits, &cap) != 5) return 2;
    std::vector<long long> x(F_in);
    for (int j = 0; j < F_in; j++) scanf("%lld", &x[j]);
    top = new V{top};
    unsigned long long xmask = (1ULL << x_bits) - 1, xb = 0;
    for (int j = 0; j < F_in; j++) xb |= (x[j] & xmask) << (j * x_bits);
    top->rst = 1; top->start = 0; top->x_in = xb; tick();
    top->rst = 0;
    top->start = 1; tick();
    top->start = 0;
    int n = 0;
    while (!top->done && n < cap) {{ tick(); n++; }}
    if (!top->done) {{ fprintf(stderr, "done not asserted in %d cycles\n", cap); return 3; }}
    unsigned long long yb = (unsigned long long)top->y_out, omask = (1ULL << out_bits) - 1;
    for (int i = 0; i < F_out; i++) {{
        long long v = (long long)((yb >> (i * out_bits)) & omask);
        if (v & (1LL << (out_bits - 1))) v -= (1LL << out_bits);
        printf("%lld\n", v);
    }}
    delete top; return 0;
}}
"""


def _run_chain_sim(tmp: Path, ch, F_in: int, x: list[int]) -> list[int]:
    tmp.mkdir(parents=True, exist_ok=True)
    top = ch.name
    (tmp / f"{top}.v").write_text(ch.verilog)
    for fn, content in ch.memfiles.items():
        (tmp / fn).write_text(content)
    (tmp / "sim_main.cpp").write_text(_CHAIN_HARNESS.format(top=top))
    obj = tmp / "obj"
    r = subprocess.run(
        [verilator, "-Wall", "-Wno-fatal", "--cc", f"{top}.v",
         "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j2"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr
    header = f"{F_in} {ch.x_bits} {ch.F_out} {ch.out_bits} {ch.latency + 4}"
    feed = header + "\n" + " ".join(str(v) for v in x) + "\n"
    run = subprocess.run([str(obj / f"V{top}")], input=feed,
                         capture_output=True, text=True, cwd=tmp)
    assert run.returncode == 0, run.stderr
    return [int(t) for t in run.stdout.split()]


def _chain_layers(seed: int):
    """A 3-layer chain 4->6->5->3: two ReLU (unsigned out) then a signed head."""
    rnd = random.Random(seed)

    def dense(fi, fo, relu):
        return {"W": [[rnd.randint(-8, 7) for _ in range(fi)] for _ in range(fo)],
                "b": [rnd.randint(-16, 15) for _ in range(fo)],
                "w_frac": 4, "b_frac": 4,
                "out_bits": 8, "out_frac": 2, "out_signed": not relu}
    L = [dense(4, 6, True), dense(6, 5, True), dense(5, 3, False)]
    x = [rnd.randint(-32, 31) for _ in range(4)]
    return L, x


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
@pytest.mark.parametrize("qs", [(6, 5, 3), (1, 1, 1), (3, 2, 1), (2, 5, 1)])
def test_multi_layer_chain(tmp_path: Path, qs) -> None:
    """A sequenced tiled chain is bit-exact to the numpy chain oracle at any
    per-layer Q combination (fold-invariant per layer)."""
    L, x = _chain_layers(4)
    for spec, q in zip(L, qs):
        spec["Q"] = q
    gold = chain_oracle(x, L, x_frac=3, x_signed=True)
    ch = emit_folded_dense_chain("chn", L, x_bits=6, x_frac=3, x_signed=True)
    got = _run_chain_sim(tmp_path, ch, F_in=4, x=x)
    assert got == gold, f"Q={qs}: {got} != oracle {gold}"


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
def test_chain_per_feature_edge(tmp_path: Path) -> None:
    """A 2-layer chain whose inter-layer edge is a PER-FEATURE grid (layer0
    out_kif -> layer1 in_kif) — the real tail's edge shape."""
    rnd = random.Random(31)
    edge = [(0, 2, 2), (0, 1, 3), (0, 3, 1), (0, 2, 2), (0, 1, 4)]   # 5 unsigned feats
    L = [
        {"W": [[rnd.randint(-8, 7) for _ in range(4)] for _ in range(5)],
         "b": [rnd.randint(-16, 15) for _ in range(5)],
         "w_frac": 4, "b_frac": 4, "out_kif": edge},                  # per-feature edge
        {"W": [[rnd.randint(-8, 7) for _ in range(5)] for _ in range(3)],
         "b": [rnd.randint(-16, 15) for _ in range(3)],
         "w_frac": 4, "b_frac": 4, "out_bits": 8, "out_frac": 1, "out_signed": True},
    ]
    x = [rnd.randint(-32, 31) for _ in range(4)]
    gold = chain_oracle(x, L, x_frac=3, x_signed=True)
    seen = {}
    for qs in ((5, 3), (1, 1), (2, 1)):
        for spec, q in zip(L, qs):
            spec["Q"] = q
        ch = emit_folded_dense_chain(f"cpf_{qs[0]}{qs[1]}", L, x_bits=6,
                                     x_frac=3, x_signed=True)
        seen[qs] = _run_chain_sim(tmp_path / f"q{qs[0]}{qs[1]}", ch, F_in=4, x=x)
        assert seen[qs] == gold, f"Q={qs}: {seen[qs]} != oracle {gold}"
    assert len({tuple(v) for v in seen.values()}) == 1


@pytest.mark.skipif(verilator is None, reason="verilator not installed")
def test_chain_fold_invariant(tmp_path: Path) -> None:
    """All-spatial vs all-folded give bit-identical chain outputs."""
    L, x = _chain_layers(11)
    res = {}
    for tag, qs in (("spatial", (6, 5, 3)), ("folded", (1, 1, 1))):
        for spec, q in zip(L, qs):
            spec["Q"] = q
        ch = emit_folded_dense_chain(f"chi_{tag}", L, x_bits=6, x_frac=3, x_signed=True)
        res[tag] = _run_chain_sim(tmp_path / tag, ch, F_in=4, x=x)
    assert res["spatial"] == res["folded"]


@pytest.mark.skipif(not (JEDI / "graph_p8x3f").exists(),
                    reason="JEDI graph fixture not present")
def test_real_layer_weights_round_trip() -> None:
    """A real trained dense layer's quantised weights encode into the ROM
    intact — proves the extraction -> emit_folded_dense plumbing on real data."""
    sys.path.insert(0, str(JEDI.parent.parent))
    import numpy as np
    from ir.graph_import import load_graph, weight_qint
    spec, kernels = load_graph(str(JEDI / "graph_p8x3f"))
    layer = "q_einsum_dense_batchnorm_6"            # W(32,16) dense tail layer
    nd = next(n for n in spec["nodes"] if n["name"] == layer)
    Wf = np.asarray(kernels[layer])                 # [F_in, F_out] float on-grid
    wq = weight_qint(Wf)
    w_frac = wq["frac_bits"]
    W_int = np.round(Wf * (1 << w_frac)).astype(int).T.tolist()   # -> [F_out][F_in]
    Bf = np.asarray(kernels[layer + "__bias"])
    b_int = np.round(Bf * (1 << w_frac)).astype(int).tolist()
    k, i, f = (int(v) for v in nd["iq_kif"])
    fd = emit_folded_dense(
        "real6", W_int, b_int, Q=4, x_bits=i + f, x_frac=f, x_signed=bool(k),
        w_frac=w_frac, b_frac=w_frac, out_bits=16, out_frac=6, out_signed=True)
    (mem,) = fd.memfiles.values()
    words = [int(line, 16) for line in mem.split()]
    assert len(words) == fd.F_out == 16
    flat = [W_int[a][bb] for a in range(fd.F_out) for bb in range(fd.F_in)]
    wb = _signed_width(min(flat), max(flat))
    for row, word in enumerate(words):
        for col in range(fd.F_in):
            raw = (word >> (col * wb)) & ((1 << wb) - 1)
            val = raw - (1 << wb) if raw & (1 << (wb - 1)) else raw
            assert val == W_int[row][col]
