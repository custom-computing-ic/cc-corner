"""Stage-1 join: fold the REAL Alkaid-emitted per-lane kernel (bit-exact).

This closes the folded-emit loop with a real DA kernel instead of the stand-in:
Alkaid emits a combinational per-lane kernel (`dense_kernel`, model_inp ->
model_out); `fold_emit` instances P of them in the sequential wrapper. We prove
folding is function-preserving on the real kernel — every fold factor of the
same N produces bit-identical per-lane output words. Combined with
test_emit_bridge (dense_kernel == numpy reference), this makes the folded real
design == the reference.

Doubly gated: needs both the Alkaid venv (to emit the kernel) and verilator
(to simulate the folded design).
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from heterograph import HGraph

from optimisation.bind import ControlFSM, LaneAssignment, _lane_slots, _sel_bits
from optimisation.emit import FieldSpec, emit_folded_reduce, emit_folded_region
from lower.op_to_arch import LOWER_OP_TO_ARCH
from emit.alkaid import AlkaidEmitter

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_emit_bridge import _dense_graph            # real 3->2 dense, real weights

verilator = shutil.which("verilator")
_EMITTER = AlkaidEmitter()
pytestmark = [
    pytest.mark.skipif(verilator is None, reason="verilator not installed"),
    pytest.mark.skipif(not _EMITTER.available(), reason="alkaid venv not available"),
]


def _records(N: int, P: int):
    T = math.ceil(N / P)
    la = LaneAssignment("r0", 0, "MatMul", P, T, N, _lane_slots(N, P, T), P * T - N)
    fsm = ControlFSM(0, T, _sel_bits(T), ("r0",), {"r0": tuple(range(T))})
    return la, fsm


def _port_width(v_text: str, name: str) -> int:
    m = re.search(rf"(?:input|output)\s*\[(\d+):0\]\s*{name}", v_text)
    assert m, f"port {name} not found"
    return int(m.group(1)) + 1


_HARNESS = r"""
#include "V{top}.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
static V{top}* top;
static void tick() {{ top->clk = 0; top->eval(); top->clk = 1; top->eval(); }}
// width-generic signal access: integral verilator types (<=64b) or VlWide
template <typename T,
          typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
void put_bits(T& sig, int lo, int w, unsigned long long v) {{
    unsigned long long m = (w >= 64) ? ~0ULL : ((1ULL << w) - 1);
    sig = (T)(sig | ((v & m) << lo));
}}
template <typename T,
          typename std::enable_if<!std::is_integral<T>::value, int>::type = 0>
void put_bits(T& sig, int lo, int w, unsigned long long v) {{
    for (int b = 0; b < w; b++)
        if ((v >> b) & 1ULL) sig[(lo + b) / 32] |= (1U << ((lo + b) % 32));
}}
template <typename T,
          typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
unsigned long long get_bits(const T& sig, int lo, int w) {{
    unsigned long long m = (w >= 64) ? ~0ULL : ((1ULL << w) - 1);
    return (((unsigned long long)sig) >> lo) & m;
}}
template <typename T,
          typename std::enable_if<!std::is_integral<T>::value, int>::type = 0>
unsigned long long get_bits(const T& sig, int lo, int w) {{
    unsigned long long v = 0;
    for (int b = 0; b < w; b++)
        if ((sig[(lo + b) / 32] >> ((lo + b) % 32)) & 1U) v |= (1ULL << b);
    return v;
}}
template <typename T> void clear_sig(T& sig) {{ memset(&sig, 0, sizeof(sig)); }}
int main(int argc, char** argv) {{
    Verilated::commandArgs(argc, argv);
    int N, P, T, INB, OUTB;
    if (scanf("%d %d %d %d %d", &N, &P, &T, &INB, &OUTB) != 5) return 2;
    std::vector<unsigned long long> lane_in(N, 0);
    for (int k = 0; k < N; k++) scanf("%llu", &lane_in[k]);
    top = new V{top};
    top->rst = 1; top->start = 0; clear_sig(top->x_in); tick();
    top->rst = 0;
    top->start = 1; tick();                          // arm
    top->start = 0;
    for (int s = 0; s < T; s++) {{
        clear_sig(top->x_in);
        for (int p = 0; p < P; p++) {{
            int k = s * P + p;
            if (k < N) put_bits(top->x_in, p * INB, INB, lane_in[k]);
        }}
        tick();
    }}
    if (!top->done) {{ fprintf(stderr, "done not asserted\n"); return 3; }}
    for (int k = 0; k < N; k++)
        printf("%llu\n", get_bits(top->y_out, k * OUTB, OUTB));
    delete top; return 0;
}}
"""


def _run(build: Path, kernel_files: list[Path], top: str, region_v: str,
         N: int, P: int, in_bits: int, out_bits: int,
         lane_inputs: list[int]) -> list[int]:
    build.mkdir(parents=True, exist_ok=True)
    src = build / f"{top}.v"
    # wrapper first, then kernel + its static support modules, one TU
    parts = [region_v] + [f.read_text() for f in kernel_files]
    src.write_text("\n".join(parts))
    (build / "sim_main.cpp").write_text(_HARNESS.format(top=top))
    obj = build / "obj"
    r = subprocess.run(
        [verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-UNOPTFLAT",
         "-Wno-MULTITOP", "-Wno-TIMESCALEMOD", "--top-module", top,
         "--cc", f"{top}.v", "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=build, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j2"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr[-3000:]
    T = math.ceil(N / P)
    lines = [f"{N} {P} {T} {in_bits} {out_bits}"]
    lines += [str(v) for v in lane_inputs]
    run = subprocess.run([str(obj / f"V{top}")], input="\n".join(lines) + "\n",
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    # tolerate any verilator runtime warning lines; keep pure-integer outputs
    return [int(t) for t in run.stdout.split() if t.lstrip("-").isdigit()]


@pytest.fixture(scope="module")
def dense_kernel(tmp_path_factory):
    """Emit the real Alkaid dense kernel once; return
    (files, in_bits, out_bits, emit_result)."""
    out = tmp_path_factory.mktemp("alk")
    g_arch = LOWER_OP_TO_ARCH.run(_dense_graph())
    res = _EMITTER.emit(g_arch, out, "dense_kernel", flavors=("verilog",))
    srcdir = out / "rtl" / "src"
    kernel_v = srcdir / "dense_kernel.v"
    text = kernel_v.read_text()
    in_bits = _port_width(text, "model_inp")
    out_bits = _port_width(text, "model_out")
    # kernel + its static support modules (exclude Alkaid's own top wrapper)
    files = [kernel_v] + sorted((srcdir / "static").glob("*.v"))
    return files, in_bits, out_bits, res


def test_real_kernel_fold_is_bit_exact(dense_kernel, tmp_path) -> None:
    """N=2: max-fold (P=1,T=2) must equal spatial (P=2,T=1) bit-for-bit,
    with the real Alkaid DA kernel instanced in both."""
    files, in_bits, out_bits, _res = dense_kernel
    N = 2
    assert N * out_bits <= 64 and 2 * in_bits <= 64   # harness bus-width guard
    rng = np.random.default_rng(11)
    lane_inputs = [int(rng.integers(0, 1 << in_bits)) for _ in range(N)]

    outs = {}
    for P in (2, 1):
        la, fsm = _records(N, P)
        region = emit_folded_region(
            la, fsm, in_bits=in_bits, out_bits=out_bits,
            kernel_module="dense_kernel", kernel_in_port="model_inp",
            kernel_out_port="model_out", name=f"folded_dense_p{P}")
        outs[P] = _run(tmp_path / f"p{P}", files, region.name, region.verilog,
                       N, P, in_bits, out_bits, lane_inputs)

    assert outs[1] == outs[2], f"folded {outs[1]} != spatial {outs[2]}"
    # sanity: the kernel actually produced per-lane output (not all-zero)
    assert any(o != 0 for o in outs[2])


# ---------- folded SumPool over the real kernel ------------------------------

_REDUCE_HARNESS = r"""
#include "V{top}.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>
static V{top}* top;
static void tick() {{ top->clk = 0; top->eval(); top->clk = 1; top->eval(); }}
// width-generic signal writers: integral verilator types (<=64b) or VlWide
template <typename T,
          typename std::enable_if<std::is_integral<T>::value, int>::type = 0>
void put_bits(T& sig, int lo, int w, unsigned long long v) {{
    unsigned long long m = (w >= 64) ? ~0ULL : ((1ULL << w) - 1);
    sig = (T)(sig | ((v & m) << lo));
}}
template <typename T,
          typename std::enable_if<!std::is_integral<T>::value, int>::type = 0>
void put_bits(T& sig, int lo, int w, unsigned long long v) {{
    for (int b = 0; b < w; b++)
        if ((v >> b) & 1ULL) sig[(lo + b) / 32] |= (1U << ((lo + b) % 32));
}}
template <typename T> void clear_sig(T& sig) {{ memset(&sig, 0, sizeof(sig)); }}
int main(int argc, char** argv) {{
    Verilated::commandArgs(argc, argv);
    int N, P, T, INB;
    if (scanf("%d %d %d %d", &N, &P, &T, &INB) != 4) return 2;
    std::vector<unsigned long long> lane_in(N, 0);
    for (int k = 0; k < N; k++) scanf("%llu", &lane_in[k]);
    top = new V{top};
    top->rst = 1; top->start = 0; clear_sig(top->x_in); tick();
    top->rst = 0;
    top->start = 1; tick();                          // arm
    top->start = 0;
    for (int s = 0; s < T; s++) {{
        clear_sig(top->x_in);
        for (int p = 0; p < P; p++) {{
            int k = s * P + p;
            if (k < N) put_bits(top->x_in, p * INB, INB, lane_in[k]);
        }}
        tick();
    }}
    if (!top->done) {{ fprintf(stderr, "done not asserted\n"); return 3; }}
    printf("%llu\n", (unsigned long long)top->acc_out);   // acc_out <= 64b
    delete top; return 0;
}}
"""


def _out_fields(kernel_text: str, n_extra_bits: int) -> list[FieldSpec]:
    """Parse the kernel's model_out packing into FieldSpecs (unsigned,
    post-ReLU), accumulators sized for an exact N-lane sum."""
    fields = []
    for m in re.finditer(r"assign model_out\[(\d+):(\d+)\]", kernel_text):
        hi, lo = int(m.group(1)), int(m.group(2))
        fields.append(FieldSpec(offset=lo, width=hi - lo + 1, signed=False,
                                acc_bits=hi - lo + 1 + n_extra_bits))
    fields.sort(key=lambda f: f.offset)
    assert fields, "no model_out field assigns found in kernel"
    return fields


def _run_reduce(build: Path, kernel_files: list[Path], region, N: int, P: int,
                in_bits: int, lane_words: list[int]) -> int:
    build.mkdir(parents=True, exist_ok=True)
    top = region.name
    parts = [region.verilog] + [f.read_text() for f in kernel_files]
    (build / f"{top}.v").write_text("\n".join(parts))
    (build / "sim_main.cpp").write_text(_REDUCE_HARNESS.format(top=top))
    obj = build / "obj"
    r = subprocess.run(
        [verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-UNOPTFLAT",
         "-Wno-MULTITOP", "-Wno-TIMESCALEMOD", "--top-module", top,
         "--cc", f"{top}.v", "--exe", "sim_main.cpp", "--Mdir", str(obj)],
        cwd=build, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", "-j2"],
                       capture_output=True, text=True)
    assert m.returncode == 0, m.stderr[-3000:]
    T = math.ceil(N / P)
    lines = [f"{N} {P} {T} {in_bits}"] + [str(w) for w in lane_words]
    run = subprocess.run([str(obj / f"V{top}")], input="\n".join(lines) + "\n",
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    vals = [int(t) for t in run.stdout.split() if t.isdigit()]
    assert len(vals) == 1
    return vals[0]


def test_real_kernel_folded_sumpool(dense_kernel, tmp_path) -> None:
    """Fold-reduce N=4 particles through the real DA kernel (SumPool over the
    fold axis): at every fold factor the RTL accumulator must equal, bit-for-
    bit, the sum of the per-lane output words the kernel actually produces
    (measured with the already-proven spatial lane wrapper).

    NOTE on units: Alkaid RTL ports carry values in the op's retraced
    qiv-step units (here 2^-5 / 2^-6), NOT the declared qint frac (2^-8) —
    so the reference is built from raw lane words, no scale assumptions.
    Float-level kernel correctness is test_emit_bridge's claim; this test's
    claim is exactness of the folded reduction itself.
    """
    files, in_bits, out_bits, _res = dense_kernel
    kernel_text = files[0].read_text()
    N = 4
    fields = _out_fields(kernel_text, n_extra_bits=int(math.log2(N)))

    # on-grid lane inputs (3 features each, step 2^-4, well inside range),
    # packed as model_inp words: 3 x 9-bit two's complement, LSB-first
    rng = np.random.default_rng(23)
    lanes = [rng.integers(-32, 32, size=3) / 16.0 for _ in range(N)]

    def word(x):
        w = 0
        for i, v in enumerate(x):
            w |= (int(round(v * 16)) & 0x1FF) << (9 * i)
        return w
    lane_words = [word(x) for x in lanes]

    # reference: per-lane raw output words from the spatial lane wrapper
    la, fsm = _records(N, N)
    lane_region = emit_folded_region(
        la, fsm, in_bits=in_bits, out_bits=out_bits,
        kernel_module="dense_kernel", kernel_in_port="model_inp",
        kernel_out_port="model_out", name="lanes_spatial_ref")
    raw = _run(tmp_path / "ref", files, lane_region.name, lane_region.verilog,
               N, N, in_bits, out_bits, lane_words)
    want = [sum((w >> f.offset) & ((1 << f.width) - 1) for w in raw)
            & ((1 << f.acc_bits) - 1) for f in fields]

    for P in (4, 2, 1):
        la, fsm = _records(N, P)
        region = emit_folded_reduce(
            la, fsm, in_bits=in_bits, out_bits=out_bits, fields=fields,
            kernel_module="dense_kernel", kernel_in_port="model_inp",
            kernel_out_port="model_out", name=f"folded_sumpool_p{P}")
        acc = _run_reduce(tmp_path / f"p{P}", files, region, N, P, in_bits,
                          lane_words)
        got, off = [], 0
        for f in fields:
            got.append((acc >> off) & ((1 << f.acc_bits) - 1))
            off += f.acc_bits
        assert got == want, f"P={P}: RTL sum {got} != interpreter sum {want}"


# ---------- full composition: folded head -> SumPool boundary -> dense tail --

from ir.op import OP_IR
from ir.framework import stamp
from optimisation.emit import BoundaryPort, emit_folded_model

# pooled features are unsigned sums of 4 post-ReLU lanes: cover them with
# int_bits 8, and keep the tail on the coarser 2^-4 grid (a real, truncating
# fold-boundary quantize, exactly like SumPool -> Dense in JEDI)
QT_IN = {"signed": False, "int_bits": 8, "frac_bits": 4}
QT_ACC = {"signed": True, "int_bits": 10, "frac_bits": 8}
WT = [[0.5, -0.25], [1.25, 0.75]]     # [K=2, N=2] on the 2^-4 grid
BT = [0.5, -0.25]


def _tail_graph() -> HGraph:
    g = HGraph()

    def add(props: dict) -> int:
        v = g.add_vx()
        g.pmap[v] = props
        return v

    x = add({"_type": "Const", "shape": [2], "role": "input", "qint": QT_IN})
    w = add({"_type": "Const", "shape": [2, 2], "role": "weight",
             "values": [c for row in WT for c in row], "qint": QT_IN})
    mm = add({"_type": "MatMul", "shape": [2], "qint": QT_ACC})
    g.add_edge(x, mm); g.add_edge(w, mm)
    b = add({"_type": "Const", "shape": [2], "role": "bias", "values": BT,
             "qint": QT_IN})
    ad = add({"_type": "Add", "shape": [2], "qint": QT_ACC})
    g.add_edge(mm, ad); g.add_edge(b, ad)
    r = add({"_type": "ReLU", "shape": [2],
             "qint": {"signed": False, "int_bits": 10, "frac_bits": 8}})
    g.add_edge(ad, r)
    out = add({"_type": "Output", "shape": [2],
               "qint": {"signed": False, "int_bits": 10, "frac_bits": 8}})
    g.add_edge(r, out)
    stamp(g, OP_IR)
    assert OP_IR.validate(g).ok
    return g


@pytest.fixture(scope="module")
def tail_kernel(tmp_path_factory):
    out = tmp_path_factory.mktemp("alk_tail")
    g_arch = LOWER_OP_TO_ARCH.run(_tail_graph())
    res = _EMITTER.emit(g_arch, out, "tail_kernel", flavors=("verilog",))
    kernel_v = out / "rtl" / "src" / "tail_kernel.v"
    return kernel_v, res


def _in_slices(kernel_text: str) -> list[tuple[int, int]]:
    """(offset, width) of each model_inp slice, in buf order (ascending LSB)."""
    slices = [(int(m.group(2)), int(m.group(1)) - int(m.group(2)) + 1)
              for m in re.finditer(r"= model_inp\[(\d+):(\d+)\]", kernel_text)]
    return sorted(slices)


_MODEL_HARNESS = _REDUCE_HARNESS.replace("top->acc_out", "top->y_out")


def test_folded_model_head_pool_tail(dense_kernel, tail_kernel, tmp_path) -> None:
    """The full JEDI shape in real RTL: folded per-particle DA kernels ->
    SumPool accumulator -> combinational dense tail. The RTL output must
    equal the interpreter chain (per-lane head -> pooled -> boundary
    quantize -> tail), bit-for-bit, at every fold factor."""
    h_files, h_in_bits, h_out_bits, h_res = dense_kernel
    t_kernel_v, t_res = tail_kernel
    h_text = h_files[0].read_text()
    t_text = t_kernel_v.read_text()
    N = 4
    fields = _out_fields(h_text, n_extra_bits=int(math.log2(N)))
    t_slices = _in_slices(t_text)
    t_out_fields = [(int(m.group(2)), int(m.group(1)) - int(m.group(2)) + 1)
                    for m in re.finditer(r"assign model_out\[(\d+):(\d+)\]", t_text)]
    t_out_fields.sort()
    t_out_bits = _port_width(t_text, "model_out")
    assert len(fields) == len(t_slices) == 2
    assert all(int(s) == 0 for s in t_res["inp_shifts"])
    assert not any(h_res["out_negs"])

    # boundary alignment from the OPTIMIZED combs' reported qints:
    # head field f is in units u_f = step_f * 2^out_shift_f; the tail input
    # expects units t_f; the boundary is a truncating right-shift by log2(t/u)
    ports, off = [], 0
    for f_i, f in enumerate(fields):
        u = h_res["out_qints"][f_i][2] * 2.0 ** h_res["out_shifts"][f_i]
        t = t_res["in_qints"][f_i][2]
        sh = math.log2(t / u)
        assert sh >= 0 and sh == int(sh), f"field {f_i}: non-integer shift {sh}"
        ports.append(BoundaryPort(acc_offset=off, acc_bits=f.acc_bits,
                                  shift=int(sh), tail_offset=t_slices[f_i][0],
                                  tail_width=t_slices[f_i][1]))
        off += f.acc_bits

    # inputs: N particles, 3 on-grid features each
    rng = np.random.default_rng(31)
    lanes = [rng.integers(-32, 32, size=3) / 16.0 for _ in range(N)]

    def word(x):
        w = 0
        for i, v in enumerate(x):
            w |= (int(round(v * 16)) & 0x1FF) << (9 * i)
        return w
    lane_words = [word(x) for x in lanes]

    # reference: interpreter head per lane -> pool -> truncating boundary
    # quantize -> interpreter tail -> raw output words
    g_head = LOWER_OP_TO_ARCH.run(_dense_graph())
    per_lane = [np.asarray(_EMITTER.execute(g_head, x)) for x in lanes]
    pool = np.sum(per_lane, axis=0)
    q = []
    for f_i in range(len(fields)):
        t = t_res["in_qints"][f_i][2]
        q.append(math.floor(pool[f_i] / t) * t)
    tail_out = np.asarray(_EMITTER.execute(LOWER_OP_TO_ARCH.run(_tail_graph()),
                                           np.array(q)))
    want = []
    for k in range(len(t_out_fields)):
        unit = t_res["out_qints"][k][2] * 2.0 ** t_res["out_shifts"][k]
        raw = tail_out[k] / unit
        assert abs(raw - round(raw)) < 1e-9
        want.append(int(round(raw)))

    # RTL: compose head reduce + boundary + tail, run at every fold factor
    files = h_files + [t_kernel_v]
    for P in (4, 2, 1):
        la, fsm = _records(N, P)
        head = emit_folded_reduce(
            la, fsm, in_bits=h_in_bits, out_bits=h_out_bits, fields=fields,
            kernel_module="dense_kernel", kernel_in_port="model_inp",
            kernel_out_port="model_out", name=f"head_reduce_p{P}")
        model = emit_folded_model(
            head, tail_module="tail_kernel", tail_in_bits=_port_width(t_text, "model_inp"),
            tail_out_bits=t_out_bits, ports=ports, name=f"folded_model_p{P}")
        build = tmp_path / f"p{P}"
        build.mkdir(parents=True, exist_ok=True)
        (build / f"{model.name}.v").write_text(
            model.verilog + "\n" + head.verilog + "\n"
            + "\n".join(f.read_text() for f in files))
        (build / "sim_main.cpp").write_text(_MODEL_HARNESS.format(top=model.name))
        obj = build / "obj"
        r = subprocess.run(
            [verilator, "-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND", "-Wno-UNOPTFLAT",
             "-Wno-MULTITOP", "-Wno-TIMESCALEMOD", "--top-module", model.name,
             "--cc", f"{model.name}.v", "--exe", "sim_main.cpp", "--Mdir", str(obj)],
            cwd=build, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        m = subprocess.run(["make", "-C", str(obj), "-f", f"V{model.name}.mk", "-j2"],
                           capture_output=True, text=True)
        assert m.returncode == 0, m.stderr[-3000:]
        T = math.ceil(N / P)
        lines = [f"{N} {P} {T} {h_in_bits}"] + [str(w) for w in lane_words]
        run = subprocess.run([str(obj / f"V{model.name}")],
                             input="\n".join(lines) + "\n",
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        vals = [int(tk) for tk in run.stdout.split() if tk.isdigit()]
        assert len(vals) == 1
        got = [(vals[0] >> o) & ((1 << w) - 1) for o, w in t_out_fields]
        assert got == want, f"P={P}: RTL {got} != interpreter chain {want}"
