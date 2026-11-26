"""Bit-exact verification of the LATENCY-AWARE folded RTL emit (Phase A.2).

The claim under test: a folded region whose per-lane kernel is PIPELINED with
latency L (issue one fold step per cycle, retire L cycles later) produces the
SAME N results as (a) the combinational folded region and (b) applying the
kernel function to all N lanes at once — and `done` arrives after T+L cycles,
not T*(L+1): the issue side never stalls.

Uses the pipelined affine stand-in kernel (`emit_pe_affine_pipelined`), same
function as the combinational stub, so the wrapper mechanics are isolated from
kernel arithmetic (which the unfolded chain already proves).

Skipped automatically where verilator is unavailable.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
from optimisation.emit import (FieldSpec, emit_folded_reduce,
                               emit_folded_region, emit_pe_affine,
                               emit_pe_affine_pipelined)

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


# The harness feeds block s on the s-th processing cycle (issue side is the
# SAME cadence as the combinational wrapper), then keeps ticking until `done`,
# recording how many extra cycles that took — the retire lag under test.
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
    int N, P, T, W, MAXLAG;
    if (scanf("%d %d %d %d %d", &N, &P, &T, &W, &MAXLAG) != 5) return 2;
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
    int lag = 0;
    while (!top->done && lag <= MAXLAG) {{ tick(); lag++; }}
    if (!top->done) {{ fprintf(stderr, "done not asserted within lag %d\n", MAXLAG); return 3; }}
    printf("%d\n", lag);                           // measured retire lag
    unsigned long long yb = (unsigned long long)top->{out_sig};
    for (int k = 0; k < {n_out}; k++) {{
        long long v = (long long)((yb >> (k * {out_w})) & {out_mask}ULL);
        if ({out_w} < 64 && (v & (1LL << ({out_w} - 1)))) v -= (1LL << {out_w});
        printf("%lld\n", v);
    }}
    delete top; return 0;
}}
"""


def _compile_and_run(tmp: Path, top: str, verilog: str, harness: str,
                     feed: str) -> list[int]:
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / f"{top}.v").write_text(verilog)
    (tmp / "sim_main.cpp").write_text(harness)
    obj = tmp / "obj"
    r = subprocess.run(
        [verilator, "-Wall", "-Wno-fatal", "--cc", f"{top}.v",
         "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=tmp, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j2"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr
    run = subprocess.run([str(obj / f"V{top}")], input=feed,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return [int(t) for t in run.stdout.split()]


def _feed(N, P, T, W, maxlag, xs):
    lines = [f"{N} {P} {T} {W} {maxlag}"]
    for s in range(T):
        row = [xs[s * P + p] if s * P + p < N else 0 for p in range(P)]
        lines.append(" ".join(str(v) for v in row))
    return "\n".join(lines) + "\n"


def _run_region(tmp: Path, N: int, P: int, W: int, mul: int, add: int,
                xs: list[int], latency: int) -> tuple[int, list[int]]:
    """Run one folded region; returns (measured retire lag, N results)."""
    la, fsm = _records(N, P)
    if latency:
        pe = emit_pe_affine_pipelined("pe", W, mul, add, latency)
    else:
        pe = emit_pe_affine("pe", W, mul, add)
    region = emit_folded_region(la, fsm, in_bits=W, out_bits=W,
                                kernel_module="pe", kernel_in_port="x",
                                kernel_out_port="y", kernel_params={"W": W},
                                kernel_latency=latency)
    top = region.name
    harness = _HARNESS.format(top=top, out_sig="y_out", n_out=N, out_w=W,
                              out_mask=(1 << W) - 1)
    out = _compile_and_run(tmp, top, pe + "\n" + region.verilog, harness,
                           _feed(N, P, region.T, W, latency + 2, xs))
    return out[0], out[1:]


def _run_reduce(tmp: Path, N: int, P: int, W: int, mul: int, add: int,
                acc_bits: int, xs: list[int], latency: int) -> tuple[int, int]:
    """Run one folded reduce (single signed field = the whole kernel word);
    returns (measured retire lag, accumulated sum)."""
    la, fsm = _records(N, P)
    if latency:
        pe = emit_pe_affine_pipelined("pe", W, mul, add, latency)
    else:
        pe = emit_pe_affine("pe", W, mul, add)
    fields = [FieldSpec(offset=0, width=W, signed=True, acc_bits=acc_bits)]
    region = emit_folded_reduce(la, fsm, in_bits=W, out_bits=W, fields=fields,
                                kernel_module="pe", kernel_in_port="x",
                                kernel_out_port="y", kernel_params={"W": W},
                                kernel_latency=latency)
    top = region.name
    harness = _HARNESS.format(top=top, out_sig="acc_out", n_out=1,
                              out_w=acc_bits, out_mask=(1 << acc_bits) - 1)
    out = _compile_and_run(tmp, top, pe + "\n" + region.verilog, harness,
                           _feed(N, P, region.T, W, latency + 2, xs))
    return out[0], out[1]


# ---------- the bit-exact tests ---------------------------------------------

@pytest.mark.parametrize("N,P,L", [(4, 2, 1), (4, 2, 3), (8, 2, 2), (4, 4, 3),
                                   (4, 1, 2), (6, 4, 3), (5, 2, 4)])
def test_pipelined_matches_reference(tmp_path, N, P, L) -> None:
    """Pipelined folded results == kernel applied to all N lanes at once,
    including padded folds (6,4) and (5,2)."""
    W, mul, add = 8, 3, 1
    xs = [(-7 + 2 * k) for k in range(N)]
    lag, got = _run_region(tmp_path, N, P, W, mul, add, xs, latency=L)
    want = [_wrap_signed(mul * x + add, W) for x in xs]
    assert got == want, f"N={N} P={P} L={L}: got {got} want {want}"


@pytest.mark.parametrize("N,P,L", [(8, 2, 3), (6, 4, 2)])
def test_pipelined_matches_combinational(tmp_path, N, P, L) -> None:
    """Latency-invariance: L=0 and L>0 wrappers produce identical outputs."""
    W, mul, add = 8, 5, -3
    xs = [k - 3 for k in range(N)]
    _, comb = _run_region(tmp_path / "comb", N, P, W, mul, add, xs, latency=0)
    _, pipe = _run_region(tmp_path / "pipe", N, P, W, mul, add, xs, latency=L)
    assert comb == pipe


@pytest.mark.parametrize("L", [1, 2, 4])
def test_done_lags_by_exactly_L(tmp_path, L) -> None:
    """T+L schedule, NOT T*(L+1): after the T issue cycles, `done` arrives
    exactly L cycles later (the combinational wrapper's done is high on the
    cycle after the last issue tick — lag 0)."""
    N, P, W, mul, add = 8, 2, 8, 3, 1
    xs = [k for k in range(N)]
    lag0, _ = _run_region(tmp_path / "c", N, P, W, mul, add, xs, latency=0)
    lagL, _ = _run_region(tmp_path / "p", N, P, W, mul, add, xs, latency=L)
    assert lag0 == 0, f"combinational lag {lag0} != 0"
    assert lagL == L, f"latency {L}: measured lag {lagL} != {L}"


@pytest.mark.parametrize("N,P,L", [(8, 2, 3), (6, 4, 2), (5, 2, 3)])
def test_pipelined_reduce_matches_reference(tmp_path, N, P, L) -> None:
    """The fold-boundary accumulator (the one feedback structure) sums delayed
    retirements correctly, incl. the padding mask on the DELAYED step."""
    W, mul, add, acc = 8, 3, 1, 16
    xs = [(-7 + 2 * k) for k in range(N)]
    want = sum(_wrap_signed(mul * x + add, W) for x in xs)
    want = _wrap_signed(want, acc)
    _, comb = _run_reduce(tmp_path / "comb", N, P, W, mul, add, acc, xs, 0)
    lagL, pipe = _run_reduce(tmp_path / "pipe", N, P, W, mul, add, acc, xs, L)
    assert comb == want, f"combinational reduce: got {comb} want {want}"
    assert pipe == want, f"L={L} reduce: got {pipe} want {want}"
    assert lagL == L
