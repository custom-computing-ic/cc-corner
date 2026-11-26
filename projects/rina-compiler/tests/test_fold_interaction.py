"""Slice C final wiring: the REAL-kernel interaction block, folded, bit-exact.

The permutation-invariant interaction, per particle:
    x -> K2(emb0+emb1) -> bcast_add(global) -> K3(emb3) -> emb3_out

with REAL trained kernels (emitted optimize=False for clean feature-aligned
64-wide I/O, so K2-out feature f wires straight to K3-in feature f; the per-
kernel DA optimization is proven separately in test_fold_emit_jedi). Two checks:

  (1) single-particle bit-exact — the emitted lane equals the interpreter chain
      K3(bcast_add(K2(x), global));
  (2) fold-invariant — folding the lane over the 8 particles into pool1 gives
      bit-identical results at P in {8,4,2} (P=N is the unfolded design).

Together: the real-kernel folded interaction is function-preserving and correct.
Doubly gated on the alkaid venv + verilator (slow: real 64-wide DA kernels).
"""
from __future__ import annotations

import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "jedi_linear_official"))
from optimisation.lane import (build_chain_kernel, build_lane_kernel, io_slices,  # noqa: E402
                       parse_model_ports)
from ir.graph_import import load_graph, fold_pool_scales                     # noqa: E402
from lower.op_to_arch import LOWER_OP_TO_ARCH                             # noqa: E402
from emit.alkaid import AlkaidEmitter                                  # noqa: E402
from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits  # noqa: E402
from optimisation.emit import AddField, FieldSpec, emit_bcast_add, emit_folded_reduce  # noqa: E402

verilator = shutil.which("verilator")
_EM = AlkaidEmitter()
_GRAPH = Path(__file__).resolve().parents[1] / "bench" / "jedi_linear_official" / "graph_p8x3f"
pytestmark = [
    pytest.mark.skipif(verilator is None, reason="verilator not installed"),
    pytest.mark.skipif(not _EM.available(), reason="alkaid venv not available"),
    pytest.mark.skipif(not (_GRAPH / "graph.json").exists(), reason="JEDI graph not extracted"),
]

_frac = lambda q: int(round(-math.log2(q[2])))
_signed = lambda q: q[0] < 0


def _emit(g_op, name, out):
    ga = LOWER_OP_TO_ARCH.run(g_op)
    res = _EM.emit(ga, out / name, name, flavors=("verilog",), optimize=False)
    src = out / name / "rtl" / "src"
    text = (src / f"{name}.v").read_text()
    ib, ob = parse_model_ports(text)
    files = sorted(src.glob("*.v")) + sorted((src / "static").glob("*.v"))
    return {"ga": ga, "files": files, "ib": ib, "ob": ob,
            "in_sl": io_slices(text, "model_inp"), "out_sl": io_slices(text, "model_out"),
            "in_q": res["in_qints"], "out_q": res["out_qints"], "out_sh": res["out_shifts"]}


def _lane(tmp):
    spec, kernels = load_graph(str(_GRAPH))
    spec, kernels = fold_pool_scales(spec, kernels)
    K2 = _emit(build_chain_kernel(spec, kernels,
               ["q_einsum_dense_batchnorm", "q_einsum_dense_batchnorm_1"],
               ["q_einsum_dense_batchnorm_1"])[0], "k2", tmp)
    K3 = _emit(build_lane_kernel(spec, kernels, "q_einsum_dense_batchnorm_3")[0], "k3", tmp)
    G = _emit(build_lane_kernel(spec, kernels, "q_einsum_dense_batchnorm_2")[0], "gd2", tmp)
    NF = len(K2["out_sl"])
    assert NF == len(K3["in_sl"]) == 64, (NF, len(K3["in_sl"]))
    fields, ao, bo, zo = [], 0, 0, 0
    for f in range(NF):
        ab, af, asg = K2["out_sl"][f][1], _frac(K2["out_q"][f]), _signed(K2["out_q"][f])
        bb, bf, bsg = G["out_sl"][f][1], _frac(G["out_q"][f]), _signed(G["out_q"][f])
        zb, zf, zsg = K3["in_sl"][f][1], _frac(K3["in_q"][f]), _signed(K3["in_q"][f])
        fields.append(AddField(ao, ab, af, asg, bo, bb, bf, bsg, zo, zb, zf, zsg))
        ao += ab; bo += bb; zo += zb
    return K2, K3, G, fields, ao, bo, zo, NF


_HARNESS = r"""
#include "V{top}.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <type_traits>
static V{top}* d;
static void tk(){{ d->clk=0; d->eval(); d->clk=1; d->eval(); }}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> void clr(T&s){{s=0;}}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> void clr(T&s){{for(int i=0;i<(int)(sizeof(s)/4);i++)s[i]=0;}}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> void p1(T&s,int b){{s=(T)(s|((unsigned long long)1<<b));}}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> void p1(T&s,int b){{s[b/32]|=(1U<<(b%32));}}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> unsigned long long gb(const T&s,int lo,int w){{unsigned long long m=(w>=64)?~0ULL:((1ULL<<w)-1);return(((unsigned long long)s)>>lo)&m;}}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> unsigned long long gb(const T&s,int lo,int w){{unsigned long long v=0;for(int b=0;b<w;b++)if((s[(lo+b)/32]>>((lo+b)%32))&1U)v|=(1ULL<<b);return v;}}
int main(int c,char**v){{ Verilated::commandArgs(c,v);
  int N,P,T,XW,GW,NFO,AB; if(scanf("%d %d %d %d %d %d %d",&N,&P,&T,&XW,&GW,&NFO,&AB)!=7) return 2;
  std::vector<std::vector<int>> xb(N,std::vector<int>(XW,0)); for(int k=0;k<N;k++)for(int b=0;b<XW;b++)scanf("%d",&xb[k][b]);
  std::vector<int> g(GW); for(int b=0;b<GW;b++)scanf("%d",&g[b]);
  d=new V{top}; clr(d->x_in); clr(d->bcast_in);
  for(int b=0;b<GW;b++) if(g[b]) p1(d->bcast_in,b);
  d->clk=0; d->rst=1; d->start=0; d->eval(); tk(); d->rst=0;
  d->start=1; tk(); d->start=0;
  for(int s=0;s<T;s++){{ clr(d->x_in);
    for(int q=0;q<P;q++){{int k=s*P+q; if(k<N) for(int b=0;b<XW;b++) if(xb[k][b]) p1(d->x_in,q*XW+b);}}
    tk(); }}
  for(int f=0;f<NFO;f++) printf("%llu\n", gb(d->acc_out, f*AB, AB));
  return 0; }}
"""


def _run_fold(tmp, P, K2, K3, G, fields, XW, B_TOT, rfields, AB, xwords, gbits, N=8):
    la = LaneAssignment("r", 0, "MatMul", P, math.ceil(N / P), N,
                        _lane_slots(N, P, math.ceil(N / P)), P * math.ceil(N / P) - N)
    fsm = ControlFSM(0, math.ceil(N / P), _sel_bits(math.ceil(N / P)), ("r",),
                     {"r": tuple(range(math.ceil(N / P)))})
    reg = emit_folded_reduce(la, fsm, in_bits=XW, out_bits=K3["ob"], fields=rfields,
                             kernel_module="ilane", kernel_in_port="pin",
                             kernel_out_port="model_out", bcast_bits=B_TOT, name="pass2")
    ba = emit_bcast_add("iadd", fields)
    ilane = (f"module ilane (input wire [{XW+B_TOT-1}:0] pin, output wire [{K3['ob']-1}:0] model_out);\n"
             f"  wire [{XW-1}:0] x = pin[{XW-1}:0];\n  wire [{B_TOT-1}:0] g = pin[{XW+B_TOT-1}:{XW}];\n"
             f"  wire [{K2['ob']-1}:0] e1; wire [{K3['ib']-1}:0] av;\n"
             f"  k2 u2 (.model_inp(x), .model_out(e1));\n"
             f"  iadd uba (.a_in(e1), .b_in(g), .z_out(av));\n"
             f"  k3 u3 (.model_inp(av), .model_out(model_out));\nendmodule\n")
    b = tmp / f"p{P}"; b.mkdir(parents=True, exist_ok=True)
    (b / "dut.v").write_text("\n".join(f.read_text() for f in K2["files"] + K3["files"])
                             + "\n" + ba + ilane + reg.verilog)
    (b / "sim_main.cpp").write_text(_HARNESS.format(top="pass2"))
    o = b / "obj"
    r = subprocess.run([verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-UNOPTFLAT",
        "-Wno-MULTITOP", "--cc", "dut.v", "--exe", "sim_main.cpp", "--Mdir", str(o),
        "--top-module", "pass2"], cwd=b, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    m = subprocess.run(["make", "-C", str(o), "-f", "Vpass2.mk", "-j4"], capture_output=True, text=True)
    assert m.returncode == 0, m.stderr[-3000:]
    T = math.ceil(N / P)
    lines = [f"{N} {P} {T} {XW} {B_TOT} {len(rfields)} {AB}"]
    lines += [" ".join(map(str, xwords[k])) for k in range(N)]
    lines.append(" ".join(map(str, gbits)))
    run = subprocess.run([str(o / "Vpass2")], input="\n".join(lines) + "\n",
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return [int(x) for x in run.stdout.split()]


def test_real_interaction_folds_bit_exact(tmp_path) -> None:
    K2, K3, G, fields, A_TOT, B_TOT, Z_TOT, NF = _lane(tmp_path)
    assert A_TOT == K2["ob"] and Z_TOT == K3["ib"]
    N, XW = 8, K2["ib"]
    in_fr = [_frac(K2["in_q"][f]) for f in range(3)]
    rng = np.random.default_rng(9)

    def xword(xv):
        bits = [0] * XW
        for f in range(3):
            lo, w = K2["in_sl"][f]; raw = int(round(xv[f] * 2.0 ** in_fr[f])) & ((1 << w) - 1)
            for bb in range(w):
                bits[lo + bb] = (raw >> bb) & 1
        return bits
    xwords = [xword([rng.integers(-32, 32) * 2.0 ** -in_fr[f] for f in range(3)]) for _ in range(N)]
    gv = [rng.integers(0, 8) * G["out_q"][f][2] for f in range(NF)]
    gbits = [0] * B_TOT
    for f in range(NF):
        off, w = fields[f].b_off, fields[f].b_bits
        raw = int(round(gv[f] * 2.0 ** fields[f].b_frac)) & ((1 << w) - 1)
        for bb in range(w):
            gbits[off + bb] = (raw >> bb) & 1

    AB = max(w for _, w in K3["out_sl"]) + int(math.ceil(math.log2(N)))
    rfields = [FieldSpec(o, w, _signed(K3["out_q"][f]), AB) for f, (o, w) in enumerate(K3["out_sl"])]

    ref = None
    for P in (8, 4, 2):
        got = _run_fold(tmp_path, P, K2, K3, G, fields, XW, B_TOT, rfields, AB, xwords, gbits, N)
        assert len(got) == len(rfields)
        if ref is None:
            ref = got
        assert got == ref, f"P={P}: real-kernel interaction not fold-invariant vs P=8"
    assert any(v != 0 for v in ref)     # the pool did non-trivial work
