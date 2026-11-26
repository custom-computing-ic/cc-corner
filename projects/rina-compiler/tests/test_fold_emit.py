"""Bit-exact verification of the folded RTL emit (Stage 7-fold, fold_emit.py).

The claim under test: a folded region streaming P lanes/cycle over T cycles
produces the SAME N results as applying the per-lane kernel to all N lanes at
once. Folding changes area/latency, never the function. We prove it by compiling
the emitted Verilog with verilator and comparing every lane to a Python model of
the same kernel.

Skipped automatically where verilator is unavailable.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
from optimisation.emit import emit_folded_region, emit_pe_affine

verilator = shutil.which("verilator")
pytestmark = pytest.mark.skipif(verilator is None, reason="verilator not installed")


# ---------- helpers ---------------------------------------------------------

def _records(N: int, P: int):
    """A LaneAssignment + ControlFSM for a single folded region (cyclic)."""
    import math
    T = math.ceil(N / P)
    la = LaneAssignment(
        resource_id="r0", source_vertex=0, op_type="MatMul",
        lanes_P=P, temporal_steps_T=T, parallelism_N=N,
        slots=_lane_slots(N, P, T), pad_lanes=P * T - N,
    )
    fsm = ControlFSM(fold_group=0, temporal_steps_T=T, state_bits=_sel_bits(T),
                     member_resources=("r0",), active_steps={"r0": tuple(range(T))})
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
    int N, P, T, W;
    if (scanf("%d %d %d %d", &N, &P, &T, &W) != 4) return 2;
    std::vector<std::vector<long long>> blocks(T, std::vector<long long>(P, 0));
    for (int s = 0; s < T; s++)
        for (int p = 0; p < P; p++) scanf("%lld", &blocks[s][p]);
    top = new V{top};
    unsigned long long mask = (W >= 64) ? ~0ULL : ((1ULL << W) - 1);
    top->rst = 1; top->start = 0; top->x_in = 0; tick();
    top->rst = 0;
    top->start = 1; top->x_in = 0; tick();        // arm
    top->start = 0;
    for (int s = 0; s < T; s++) {{
        unsigned long long xb = 0;
        for (int p = 0; p < P; p++)
            xb |= ((unsigned long long)(blocks[s][p]) & mask) << (p * W);
        top->x_in = xb; tick();
    }}
    if (!top->done) {{ fprintf(stderr, "done not asserted\n"); return 3; }}
    unsigned long long yb = (unsigned long long)top->y_out;
    for (int k = 0; k < N; k++) {{
        long long v = (long long)((yb >> (k * W)) & mask);
        if (W < 64 && (v & (1LL << (W - 1)))) v -= (1LL << W);  // sign-extend
        printf("%lld\n", v);
    }}
    delete top; return 0;
}}
"""


def _run_folded_sim(tmp: Path, N: int, P: int, W: int, mul: int, add: int,
                    xs: list[int]) -> list[int]:
    tmp.mkdir(parents=True, exist_ok=True)
    la, fsm = _records(N, P)
    region = emit_folded_region(la, fsm, in_bits=W, out_bits=W,
                                kernel_module="pe", kernel_in_port="x",
                                kernel_out_port="y", kernel_params={"W": W})
    top = region.name
    (tmp / f"{top}.v").write_text(emit_pe_affine("pe", W, mul, add) + "\n"
                                  + region.verilog)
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
    # feed: header + T blocks of P lanes (cyclic: step s -> lanes s*P..s*P+P-1)
    T = region.T
    lines = [f"{N} {P} {T} {W}"]
    for s in range(T):
        row = [xs[s * P + p] if s * P + p < N else 0 for p in range(P)]
        lines.append(" ".join(str(v) for v in row))
    run = subprocess.run([str(obj / f"V{top}")], input="\n".join(lines) + "\n",
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return [int(t) for t in run.stdout.split()]


# ---------- the bit-exact tests ---------------------------------------------

@pytest.mark.parametrize("N,P", [(4, 1), (4, 2), (4, 4), (8, 2), (6, 4), (5, 2)])
def test_folded_matches_unrolled(tmp_path, N, P) -> None:
    """Every fold factor of the same N yields identical per-lane results."""
    W, mul, add = 8, 3, 1
    xs = [(-7 + 2 * k) for k in range(N)]          # a spread of signed inputs
    got = _run_folded_sim(tmp_path, N, P, W, mul, add, xs)
    want = [_wrap_signed(mul * x + add, W) for x in xs]
    assert got == want, f"N={N} P={P}: got {got} want {want}"


def test_fold_factor_invariance(tmp_path) -> None:
    """P=1 (max fold) and P=N (spatial) must produce bit-identical output."""
    W, mul, add, N = 8, 2, -3, 8
    xs = [k - 3 for k in range(N)]
    spatial = _run_folded_sim(tmp_path / "a", N, N, W, mul, add, xs)
    maxfold = _run_folded_sim(tmp_path / "b", N, 1, W, mul, add, xs)
    assert spatial == maxfold


def test_twos_complement_wrap(tmp_path) -> None:
    """Kernel arithmetic wraps in W bits; the RTL must wrap the same way."""
    W, mul, add, N, P = 6, 5, 7, 4, 2       # 5*x+7 overflows 6 bits for large x
    xs = [15, -16, 8, -1]
    got = _run_folded_sim(tmp_path, N, P, W, mul, add, xs)
    want = [_wrap_signed(mul * x + add, W) for x in xs]
    assert got == want
