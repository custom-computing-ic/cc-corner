"""Slice A: the REAL JEDI embedding layer, folded, bit-exact.

Emits emb0 (q_einsum_dense_batchnorm, 3->64, real trained weights + learned
qints) as an Alkaid per-lane kernel, folds it over the 8 particles into a QSum
pool via emit_folded_reduce, and verilator-proves:
  (1) fold-invariance — the pooled result is bit-identical for P in {8,4,2,1};
  (2) numpy raw-exact — it equals the sum of per-lane raw field ints.
This makes "the real embedding layer, 8 particles, folded" a proven claim on the
real kernel, not a proxy.

Doubly gated on the alkaid venv (emit) and verilator (simulate).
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
from optimisation.lane import build_lane_kernel, model_out_slices, parse_model_ports  # noqa: E402

from ir.graph_import import load_graph                                          # noqa: E402
from lower.op_to_arch import LOWER_OP_TO_ARCH                                # noqa: E402
from emit.alkaid import AlkaidEmitter, evaluate_arch                     # noqa: E402
from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits    # noqa: E402
from optimisation.emit import FieldSpec, emit_folded_reduce                          # noqa: E402

verilator = shutil.which("verilator")
_EMITTER = AlkaidEmitter()
_GRAPH = Path(__file__).resolve().parents[1] / "bench" / "jedi_linear_official" / "graph_p8x3f"
pytestmark = [
    pytest.mark.skipif(verilator is None, reason="verilator not installed"),
    pytest.mark.skipif(not _EMITTER.available(), reason="alkaid venv not available"),
    pytest.mark.skipif(not (_GRAPH / "graph.json").exists(), reason="JEDI graph not extracted"),
]

# width-generic harness: wide x_in (P*39b) and wide acc_out (NF*acc bits)
_HARNESS = r"""
#include "V{top}.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
static V{top}* top;
static void tick() {{ top->clk=0; top->eval(); top->clk=1; top->eval(); }}
template <typename T, typename std::enable_if<std::is_integral<T>::value,int>::type=0>
void put1(T& s,int lo){{ s=(T)(s|((unsigned long long)1<<lo)); }}
template <typename T, typename std::enable_if<!std::is_integral<T>::value,int>::type=0>
void put1(T& s,int lo){{ s[lo/32]|=(1U<<(lo%32)); }}
template <typename T, typename std::enable_if<std::is_integral<T>::value,int>::type=0>
unsigned long long getb(const T& s,int lo,int w){{ unsigned long long m=(w>=64)?~0ULL:((1ULL<<w)-1); return (((unsigned long long)s)>>lo)&m; }}
template <typename T, typename std::enable_if<!std::is_integral<T>::value,int>::type=0>
unsigned long long getb(const T& s,int lo,int w){{ unsigned long long v=0; for(int b=0;b<w;b++) if((s[(lo+b)/32]>>((lo+b)%32))&1U) v|=(1ULL<<b); return v; }}
template <typename T> void clr(T& s){{ memset(&s,0,sizeof(s)); }}
int main(int argc,char** argv){{
    Verilated::commandArgs(argc,argv);
    int N,P,T,INB,NF,AB;
    if(scanf("%d %d %d %d %d %d",&N,&P,&T,&INB,&NF,&AB)!=6) return 2;
    int nw=(INB+63)/64;
    std::vector<std::vector<unsigned long long>> lane(N, std::vector<unsigned long long>(nw,0));
    for(int k=0;k<N;k++) for(int c=0;c<nw;c++) scanf("%llu",&lane[k][c]);
    top=new V{top};
    top->rst=1; top->start=0; clr(top->x_in); tick();
    top->rst=0; top->start=1; tick(); top->start=0;
    for(int s=0;s<T;s++){{
        clr(top->x_in);
        for(int p=0;p<P;p++){{ int k=s*P+p; if(k<N)
            for(int b=0;b<INB;b++){{ int c=b/64,o=b%64; if((lane[k][c]>>o)&1ULL) put1(top->x_in,p*INB+b);}}
        }}
        tick();
    }}
    if(!top->done){{ fprintf(stderr,"no done\n"); return 3; }}
    for(int fi=0;fi<NF;fi++) printf("%llu\n", getb(top->acc_out, fi*AB, AB));
    delete top; return 0;
}}
"""


def _run(build, top, region_v, kfiles, N, P, INB, NF, AB, lane_words):
    build.mkdir(parents=True, exist_ok=True)
    (build / f"{top}.v").write_text(region_v + "\n" + "\n".join(f.read_text() for f in kfiles))
    (build / "sim_main.cpp").write_text(_HARNESS.format(top=top))
    obj = build / "obj"
    r = subprocess.run([verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND",
        "-Wno-UNOPTFLAT", "-Wno-MULTITOP", "-Wno-TIMESCALEMOD", "--top-module", top,
        "--cc", f"{top}.v", "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=build, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2500:]
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j4"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr[-2500:]
    T = math.ceil(N / P); nw = (INB + 63) // 64
    lines = [f"{N} {P} {T} {INB} {NF} {AB}"]
    for k in range(N):
        lines += [str((lane_words[k] >> (64 * c)) & ((1 << 64) - 1)) for c in range(nw)]
    run = subprocess.run([str(obj / f"V{top}")], input="\n".join(lines) + "\n",
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return [int(t) for t in run.stdout.split() if t.isdigit()]


def _check_lane_folds(tmp_path, g_op, info, kname, check_numpy=True) -> None:
    g_arch = LOWER_OP_TO_ARCH.run(g_op)
    res = _EMITTER.emit(g_arch, tmp_path / "kern", kname, flavors=("verilog",))
    srcdir = tmp_path / "kern" / "rtl" / "src"
    ktext = (srcdir / f"{kname}.v").read_text()
    in_bits, out_bits = parse_model_ports(ktext)
    kfiles = [srcdir / f"{kname}.v"] + sorted((srcdir / "static").glob("*.v"))

    oq, osh = res["out_qints"], res["out_shifts"]
    nonconst = [j for j, q in enumerate(oq) if q[0] != q[1]]
    slices = model_out_slices(ktext)
    assert len(slices) == len(nonconst)          # non-const feature <-> slice
    N = 8
    AB = max(w for _, w in slices) + int(math.ceil(math.log2(N)))
    fields = [FieldSpec(offset=o, width=w, signed=False, acc_bits=AB) for o, w in slices]
    NF = len(fields)

    inq = info["input_qint"]
    step = 2.0 ** -inq["frac_bits"]
    fb = inq["int_bits"] + inq["frac_bits"] + (1 if inq["signed"] else 0)
    rng = np.random.default_rng(7)
    parts = [(rng.integers(-(2**inq["int_bits"]), 2**inq["int_bits"], size=info["in_features"])
              ).astype(float) * step for _ in range(N)]

    def pack(x):
        w = 0
        for j, v in enumerate(x):
            w |= (int(round(v / step)) & ((1 << fb) - 1)) << (j * fb)
        return w
    lane_words = [pack(x) for x in parts]

    # numpy reference: per-lane raw field int, summed over particles
    per_lane = [np.asarray(evaluate_arch(g_arch, x)) for x in parts]
    u = [oq[j][2] * (2.0 ** osh[j]) for j in nonconst]
    gold_raw = [sum(int(round(pl[j] / u[i])) for pl in per_lane) & ((1 << AB) - 1)
                for i, j in enumerate(nonconst)]

    ref = None
    for P in (8, 4, 2, 1):
        T = math.ceil(N / P)
        la = LaneAssignment("r0", 0, "MatMul", P, T, N, _lane_slots(N, P, T), P * T - N)
        fsm = ControlFSM(0, T, _sel_bits(T), ("r0",), {"r0": tuple(range(T))})
        region = emit_folded_reduce(la, fsm, in_bits=in_bits, out_bits=out_bits,
                                    fields=fields, kernel_module=kname,
                                    kernel_in_port="model_inp", kernel_out_port="model_out",
                                    name=f"{kname}_fold_p{P}")
        got = _run(tmp_path / f"p{P}", region.name, region.verilog, kfiles,
                   N, P, in_bits, NF, AB, lane_words)
        assert len(got) == NF
        if ref is None:
            ref = got
        assert got == ref, f"P={P}: not fold-invariant vs P=8"
        if check_numpy:
            # evaluate_arch models Quantize with the uniform qint, not the
            # per-element elem_kif a fused chain carries — so numpy-raw only
            # applies to single-layer kernels (no internal per-element quant).
            assert got == gold_raw, \
                f"P={P}: {sum(a!=b for a,b in zip(got,gold_raw))}/{NF} fields != numpy pool"


def test_real_embedding_folds_bit_exact(tmp_path) -> None:
    spec, kernels = load_graph(str(_GRAPH))
    g_op, info = build_lane_kernel(spec, kernels, "q_einsum_dense_batchnorm")
    _check_lane_folds(tmp_path, g_op, info, "emb0_kernel")


def test_real_fused_emb0_emb1_chain_folds_bit_exact(tmp_path) -> None:
    """The FUSED emb0->emb1 chain kernel (real weights + uniform edge quant) is
    single-input, so it folds by the same machinery as Slice A: bit-exact +
    fold-invariant over the 8 particles. This is pass-2's per-particle precursor
    kernel in the interaction block."""
    from optimisation.lane import build_chain_kernel
    spec, kernels = load_graph(str(_GRAPH))
    g_op, info = build_chain_kernel(
        spec, kernels,
        ["q_einsum_dense_batchnorm", "q_einsum_dense_batchnorm_1"],
        ["q_einsum_dense_batchnorm_1"])
    # fold-invariance only: the fused chain carries a per-element edge Quantize
    # that evaluate_arch (uniform-qint) doesn't model, so skip the numpy tie
    # (the real-kernel value correctness comes via the Alkaid chain itself).
    _check_lane_folds(tmp_path, g_op, info, "emb0emb1_kernel", check_numpy=False)
