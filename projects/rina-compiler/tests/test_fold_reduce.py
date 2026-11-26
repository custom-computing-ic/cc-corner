"""Bit-exact verification of the folded REDUCE emit (fold-boundary primitive).

The claim: summing N lane results by streaming P lanes/cycle over T cycles
(spatial adder across P + temporal accumulator across T — Fold-IR's `hybrid`
reduce) equals the reference sum of all N per-lane kernel outputs, for every
fold factor, padding lanes masked. This is the `temporal_accumulator` /
`all_consume` boundary the binding report models, realised and simulated.

Skipped where verilator is unavailable.
"""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import pytest

from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
from optimisation.emit import FieldSpec, emit_folded_reduce, emit_pe_affine

verilator = shutil.which("verilator")
pytestmark = pytest.mark.skipif(verilator is None, reason="verilator not installed")


def _records(N: int, P: int):
    T = math.ceil(N / P)
    la = LaneAssignment("r0", 0, "SumReduce", P, T, N, _lane_slots(N, P, T), P * T - N)
    fsm = ControlFSM(0, T, _sel_bits(T), ("r0",), {"r0": tuple(range(T))})
    return la, fsm


def _wrap_signed(v: int, W: int) -> int:
    m = 1 << W
    v &= (m - 1)
    return v - m if v & (1 << (W - 1)) else v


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
    int N, P, T, INB, ACCB;
    if (scanf("%d %d %d %d %d", &N, &P, &T, &INB, &ACCB) != 5) return 2;
    std::vector<unsigned long long> lane_in(N, 0);
    for (int k = 0; k < N; k++) scanf("%llu", &lane_in[k]);
    top = new V{top};
    unsigned long long imask = (INB >= 64) ? ~0ULL : ((1ULL << INB) - 1);
    unsigned long long amask = (ACCB >= 64) ? ~0ULL : ((1ULL << ACCB) - 1);
    top->rst = 1; top->start = 0; top->x_in = 0; tick();
    top->rst = 0;
    top->start = 1; top->x_in = 0; tick();          // arm
    top->start = 0;
    for (int s = 0; s < T; s++) {{
        unsigned long long xb = 0;
        for (int p = 0; p < P; p++) {{
            int k = s * P + p;
            if (k < N) xb |= (lane_in[k] & imask) << (p * INB);
        }}
        top->x_in = xb; tick();
    }}
    if (!top->done) {{ fprintf(stderr, "done not asserted\n"); return 3; }}
    printf("%llu\n", (unsigned long long)top->acc_out & amask);
    delete top; return 0;
}}
"""


def _run_reduce_sim(tmp: Path, N: int, P: int, W: int, acc: int,
                    mul: int, add: int, xs: list[int]) -> int:
    tmp.mkdir(parents=True, exist_ok=True)
    la, fsm = _records(N, P)
    region = emit_folded_reduce(
        la, fsm, in_bits=W, out_bits=W,
        fields=[FieldSpec(offset=0, width=W, signed=True, acc_bits=acc)],
        kernel_module="pe", kernel_in_port="x", kernel_out_port="y",
        kernel_params={"W": W})
    top = region.name
    (tmp / f"{top}.v").write_text(emit_pe_affine("pe", W, mul, add) + "\n"
                                  + region.verilog)
    (tmp / "sim_main.cpp").write_text(_HARNESS.format(top=top))
    obj = tmp / "obj"
    r = subprocess.run(
        [verilator, "-Wall", "-Wno-fatal", "--top-module", top,
         "--cc", f"{top}.v", "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j2"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr[-3000:]
    T = math.ceil(N / P)
    lines = [f"{N} {P} {T} {W} {acc}"] + [str(v & ((1 << W) - 1)) for v in xs]
    run = subprocess.run([str(obj / f"V{top}")], input="\n".join(lines) + "\n",
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    vals = [int(t) for t in run.stdout.split() if t.isdigit()]
    assert len(vals) == 1
    return vals[0]


# ---------- the bit-exact tests ---------------------------------------------

@pytest.mark.parametrize("N,P", [(4, 1), (4, 2), (4, 4), (8, 2), (6, 4), (5, 2)])
def test_folded_reduce_matches_reference(tmp_path, N, P) -> None:
    """sum over lanes of (mul*x+add), any fold factor, == wrapped Python sum."""
    W, acc, mul, add = 8, 12, 3, 1
    xs = [(-7 + 2 * k) for k in range(N)]
    got = _run_reduce_sim(tmp_path, N, P, W, acc, mul, add, xs)
    want = sum(_wrap_signed(mul * x + add, W) for x in xs) & ((1 << acc) - 1)
    assert got == want, f"N={N} P={P}: got {got} want {want}"


def test_reduce_fold_factor_invariance(tmp_path) -> None:
    """Pure spatial (P=N), hybrid, and pure temporal (P=1) sums are identical."""
    W, acc, mul, add, N = 8, 12, 2, -3, 8
    xs = [k - 3 for k in range(N)]
    sums = {P: _run_reduce_sim(tmp_path / f"p{P}", N, P, W, acc, mul, add, xs)
            for P in (8, 4, 2, 1)}
    assert len(set(sums.values())) == 1, sums


def test_reduce_masks_padding_lanes(tmp_path) -> None:
    """N=5, P=2 -> T=3 with one padding lane; it must contribute zero."""
    W, acc, mul, add, N, P = 8, 12, 1, 0, 5, 2   # kernel = identity
    xs = [10, 20, 30, 40, 50]
    got = _run_reduce_sim(tmp_path, N, P, W, acc, mul, add, xs)
    assert got == sum(xs)


def test_reduce_negative_running_sum(tmp_path) -> None:
    """Accumulator must carry a negative running total correctly."""
    W, acc, mul, add, N, P = 8, 12, 1, 0, 4, 2
    xs = [-100, -50, 30, 40]                     # sum = -80
    got = _run_reduce_sim(tmp_path, N, P, W, acc, mul, add, xs)
    assert got == (-80 & ((1 << acc) - 1))
