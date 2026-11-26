"""Slice C: the two-pass interaction sequencing is fold-invariant.

The permutation-invariant JEDI block is two folded reduce passes with a
combinational "global" (pool -> dense) broadcast into the second:

    pass1:  fold-reduce K1 over N particles          -> pool0
    global = G(pool0)                                 (combinational)
    pass2:  fold-reduce [K2 -> bcast_add(global) -> K3] over N -> pool1

Correctness criterion for FOLDING (see the fold-emit design notes): feed the
same inputs at every fold factor and assert bit-identical outputs. Here pool0
and pool1 must be identical for P in {8,4,2,1}. Stub affine kernels isolate the
*sequencing* machinery — the real DA kernels are fold-proven bit-exact in
test_fold_emit_jedi (Slice A) and test_fold_emit_alkaid; the broadcast-add in
test_fold_bcast_add. Composition of fold-invariant stages with fold-independent
glue (global, bcast-add) is fold-invariant, and this test shows it end-to-end.
"""
from __future__ import annotations

import math
import shutil
import subprocess

import numpy as np
import pytest

from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
from optimisation.emit import (AddField, FieldSpec, emit_bcast_add, emit_folded_reduce,
                       emit_interaction_lane, emit_pe_affine)

verilator = shutil.which("verilator")
pytestmark = pytest.mark.skipif(verilator is None, reason="verilator not installed")

W = 12
N = 8
AB = W + 4


def _records(P):
    T = math.ceil(N / P)
    la = LaneAssignment("r", 0, "MatMul", P, T, N, _lane_slots(N, P, T), P * T - N)
    fsm = ControlFSM(0, T, _sel_bits(T), ("r",), {"r": tuple(range(T))})
    return la, fsm


def _dut(P):
    la, fsm = _records(P)
    p1 = emit_folded_reduce(la, fsm, in_bits=W, out_bits=W,
                            fields=[FieldSpec(0, W, True, AB)],
                            kernel_module="k1", kernel_in_port="x", kernel_out_port="y",
                            kernel_params={"W": W}, name="pass1")
    p2 = emit_folded_reduce(la, fsm, in_bits=W, out_bits=W,
                            fields=[FieldSpec(0, W, True, AB)],
                            kernel_module="ilane", kernel_in_port="pin",
                            kernel_out_port="y", bcast_bits=W, name="pass2")
    parts = [
        emit_pe_affine("k1", W, 3, -2),
        emit_pe_affine("k2", W, 2, 1),
        emit_pe_affine("k3", W, 1, 3),
        emit_bcast_add("ba1", [AddField(0, W, 0, True, 0, W, 0, True, 0, W, 0, True)]),
        emit_interaction_lane("ilane", x_bits=W, g_bits=W, mid_bits=W, out_bits=W,
                              k2_module="k2", k3_module="k3", add_module="ba1",
                              k2_params={"W": W}, k3_params={"W": W}),
        p1.verilog, p2.verilog,
        f"""module dut (
    input wire clk, input wire rst,
    input wire p1_start, input wire [{P*W-1}:0] p1_x_in,
    output wire [{AB-1}:0] p1_acc, output wire p1_done,
    input wire p2_start, input wire [{P*W-1}:0] p2_x_in,
    input wire [{W-1}:0] p2_bcast, output wire [{AB-1}:0] p2_acc, output wire p2_done);
  pass1 u1 (.clk(clk),.rst(rst),.start(p1_start),.x_in(p1_x_in),.acc_out(p1_acc),.done(p1_done));
  pass2 u2 (.clk(clk),.rst(rst),.start(p2_start),.x_in(p2_x_in),.bcast_in(p2_bcast),.acc_out(p2_acc),.done(p2_done));
endmodule
""",
    ]
    return "\n".join(parts)


_HARNESS = r"""
#include "Vdut.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <vector>
#include <type_traits>
static Vdut* d;
static void tick(){ d->clk=0; d->eval(); d->clk=1; d->eval(); }
static long long sx(unsigned long long v,int w){ return (v&(1ULL<<(w-1)))?(long long)(v-(1ULL<<w)):(long long)v; }
template <typename T, typename std::enable_if<std::is_integral<T>::value,int>::type=0>
void clr(T& s){ s=0; }
template <typename T, typename std::enable_if<!std::is_integral<T>::value,int>::type=0>
void clr(T& s){ for(int i=0;i<(int)(sizeof(s)/4);i++) s[i]=0; }
template <typename T, typename std::enable_if<std::is_integral<T>::value,int>::type=0>
void put1(T& s,int b){ s=(T)(s|((unsigned long long)1<<b)); }
template <typename T, typename std::enable_if<!std::is_integral<T>::value,int>::type=0>
void put1(T& s,int b){ s[b/32]|=(1U<<(b%32)); }
template <typename T> void pack(T& s,const std::vector<long long>&xs,int N,int P,int st,int W){
  clr(s); unsigned long long m=(1ULL<<W)-1;
  for(int q=0;q<P;q++){int k=st*P+q; if(k<N){unsigned long long v=((unsigned long long)xs[k])&m;
    for(int b=0;b<W;b++) if((v>>b)&1ULL) put1(s,q*W+b);}}
}
int main(int c,char**v){
  Verilated::commandArgs(c,v);
  int N,P,T,W,AB; if(scanf("%d %d %d %d %d",&N,&P,&T,&W,&AB)!=5) return 2;
  std::vector<long long> xs(N); for(int k=0;k<N;k++) scanf("%lld",&xs[k]);
  unsigned long long m=(1ULL<<W)-1, mAB=(1ULL<<AB)-1;
  d=new Vdut; d->clk=0; d->rst=1; d->p1_start=0; d->p2_start=0; clr(d->p1_x_in); clr(d->p2_x_in); d->p2_bcast=0;
  d->eval(); tick(); d->rst=0;
  d->p1_start=1; tick(); d->p1_start=0;
  for(int s=0;s<T;s++){ pack(d->p1_x_in,xs,N,P,s,W); tick(); }
  long long pool0=sx((unsigned long long)d->p1_acc & mAB, AB);
  long long glob=((pool0>>1)+5)&m;
  d->p2_bcast=(glob&m); d->p2_start=1; tick(); d->p2_start=0;
  for(int s=0;s<T;s++){ pack(d->p2_x_in,xs,N,P,s,W); tick(); }
  long long pool1=sx((unsigned long long)d->p2_acc & mAB, AB);
  printf("%lld %lld\n", pool0, pool1);
  return 0;
}
"""


def _run(tmp, P, xs):
    b = tmp / f"p{P}"; b.mkdir(parents=True, exist_ok=True)
    (b / "dut.v").write_text(_dut(P))
    (b / "sim_main.cpp").write_text(_HARNESS)
    obj = b / "obj"
    r = subprocess.run([verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND",
        "-Wno-UNOPTFLAT", "-Wno-MULTITOP", "--cc", "dut.v", "--exe", "sim_main.cpp",
        "--Mdir", str(obj), "--top-module", "dut"], cwd=b, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2500:]
    m = subprocess.run(["make", "-C", str(obj), "-f", "Vdut.mk", "-j4"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr[-2500:]
    T = math.ceil(N / P)
    run = subprocess.run([str(obj / "Vdut")],
                         input=f"{N} {P} {T} {W} {AB}\n" + "\n".join(str(v) for v in xs) + "\n",
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return tuple(int(t) for t in run.stdout.split())


def test_two_pass_sequencing_fold_invariant(tmp_path) -> None:
    rng = np.random.default_rng(4)
    xs = [int(v) for v in rng.integers(-(1 << (W - 1)), 1 << (W - 1), size=N)]
    ref = _run(tmp_path, 8, xs)          # P=8 spatial (T=1)
    for P in (4, 2, 1):
        assert _run(tmp_path, P, xs) == ref, f"P={P} not fold-invariant vs P=8"
    # sanity: the two passes actually did non-trivial work
    assert ref[0] != 0 and ref[1] != 0
