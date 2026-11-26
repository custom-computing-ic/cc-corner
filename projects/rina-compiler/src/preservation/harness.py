"""Shared verification harness for graphite's correctness/fold-invariance checks.

ONE module underneath every verify script in `preservation/` (model-free
equivalence) and `evaluation/` (model-anchored vs trained Keras gold). It
replaces the code that used to be copy-pasted across ~11 scripts: the Verilator
build helper, the C++ sim harness templates, the SymbiYosys BMC driver, the
Keras/Alkaid subprocess bridges, the bit-packing/decode, and the metric+verdict
plumbing.

Import-safety contract (load-bearing): this module's TOP-LEVEL imports are
stdlib + numpy ONLY. numpy is the single third-party package present in BOTH the
alkaid venv and the heterograph conda env, so `import preservation.harness`
succeeds in either. Every keras/hgq/alkaid/ir/fold/emit import is LAZY, inside
the function that needs it. Do not add a heavy module-scope import.

Interpreter model: some checks run under the heterograph env (they import
graphite packages + emit RTL), some under the alkaid venv (keras/hgq/alkaid).
Neither venv can import the other's stack, so cross-stack work is done by
SUBPROCESS to the other interpreter (keras_gold, rtlmodel_predict, comblogic_eval,
and the `alkaid` availability probe). This mirrors what the original scripts did.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

# --- anchors ----------------------------------------------------------------
# harness.py lives at <repo>/src/preservation/harness.py; bench data lives under
# <repo>/bench/<model>/. Checks resolve their data through BENCH, never through
# their own __file__ (they move out of bench/, __file__ would repoint).
REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "bench"
JEDI = BENCH / "jedi_linear_official"
TRANSFORMER = BENCH / "transformer_jsc"

DEFAULT_ALKAID_PYTHON = Path(
    os.environ.get("RINA_ALKAID_PYTHON", os.environ.get("ALKAID_PYTHON", sys.executable)))

# The verilator flag set every fold-invariance sim used, verbatim.
DEFAULT_VFLAGS = ("-Wall", "-Wno-fatal", "-Wno-WIDTHEXPAND",
                  "-Wno-UNOPTFLAT", "-Wno-MULTITOP")


# --- exceptions + exit-code contract ----------------------------------------

class EnvUnavailable(Exception):
    """A required tool/interpreter is missing -> the check SKIPs (exit 2)."""


class Degenerate(Exception):
    """A non-degeneracy guard tripped (constant output) -> exit 1."""


class SimError(Exception):
    """A verilated sim exited nonzero. rc==2 bad header, rc==3 done-poll timeout."""
    def __init__(self, msg: str, rc: int):
        super().__init__(msg)
        self.rc = rc


@dataclass
class SimResult:
    stdout: str
    stderr: str
    rc: int

    @property
    def lines(self) -> list[str]:
        return self.stdout.strip().split("\n") if self.stdout.strip() else []


@dataclass
class BmcResult:
    status: str          # 'PROVEN' | 'COUNTEREXAMPLE' | 'TOOL_ERROR'
    stdout: str
    stderr: str


# tool -> how to probe it. binaries via PATH, modules via import in THIS
# interpreter, and 'alkaid' via a cross-venv subprocess (it is never importable
# from heterograph even when the venv is healthy).
_BINARY_TOOLS = {"verilator", "make", "sby", "yosys", "z3"}
_MODULE_TOOLS = {"keras", "heterograph", "numpy"}


def _alkaid_ok() -> bool:
    """True iff the alkaid venv python exists and can `import alkaid`.

    A cross-venv subprocess probe (mirrors emit.alkaid.AlkaidEmitter.available()).
    In heterograph, importlib.find_spec('alkaid') is False even when the venv is
    fine, so it must NOT be used here.
    """
    py = DEFAULT_ALKAID_PYTHON
    if not py.exists():
        return False
    try:
        r = subprocess.run([str(py), "-c", "import alkaid"],
                           capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except Exception:
        return False


def require(*tools: str) -> None:
    """Raise EnvUnavailable (=> exit 2 SKIP) unless every tool is present.

    'alkaid' is probed cross-venv; other python modules via find_spec IN THIS
    interpreter; binaries via PATH. Pick the right tokens for the check's own
    interpreter (an alkaid-tier check may pass 'keras'; a heterograph check that
    bridges out passes 'alkaid').
    """
    import importlib.util
    for t in tools:
        if t == "alkaid":
            ok = _alkaid_ok()
        elif t in _BINARY_TOOLS:
            ok = shutil.which(t) is not None
        elif t in _MODULE_TOOLS:
            ok = importlib.util.find_spec(t) is not None
        else:
            raise ValueError(f"require: unknown tool {t!r}")
        if not ok:
            raise EnvUnavailable(t)


def guard_main(fn: Callable[[Sequence[str]], int]) -> Callable[[Sequence[str]], int]:
    """Wrap a check's main so it shares the exit-code contract:
    EnvUnavailable -> 2 (skip), Degenerate/AssertionError -> 1 (fail),
    otherwise fn's own return value.
    """
    def _wrapped(argv: Sequence[str] | None = None) -> int:
        try:
            return int(fn(list(sys.argv[1:] if argv is None else argv)))
        except EnvUnavailable as e:
            print(f"SKIP (env unavailable: {e})")
            return 2
        except Degenerate as e:
            print(f"FAIL (degenerate: {e})")
            return 1
        except AssertionError as e:
            print(f"FAIL (assertion: {e})")
            return 1
    return _wrapped


# --- qint helpers (single-sourced so they never drift from the emitter) ------

def qint_frac(q) -> int:
    """Fractional bit count of a (k, i, step)-style qint: round(-log2(step))."""
    return int(round(-math.log2(q[2])))


def qint_signed(q) -> bool:
    """Per-field signedness (q[0] < 0); never a blanket signed=True."""
    return q[0] < 0


# --- verilator build --------------------------------------------------------

def verilate(work: Path, dut_v: str, sim_cpp: str, top: str, *,
             memfiles: Sequence[Path] = (), lut_stub: bool = False,
             vflags: Sequence[str] = DEFAULT_VFLAGS, jobs: int = 4) -> Path:
    """Write dut.v + sim_main.cpp under `work`, verilate + make, return the exe.

    Replaces the build()/_build()/build_sim() helpers verbatim. `lut_stub` writes
    the unused whatever.mem='0\\n' some emitted netlists reference; `memfiles`
    are per-kernel LUT ROMs copied beside the sim by bare filename.
    """
    work.mkdir(parents=True, exist_ok=True)
    (work / "dut.v").write_text(dut_v)
    (work / "sim_main.cpp").write_text(sim_cpp)
    if lut_stub:
        (work / "whatever.mem").write_text("0\n")
    for mf in memfiles:
        shutil.copy(mf, work / Path(mf).name)
    obj = work / "obj"
    r = subprocess.run([shutil.which("verilator") or "verilator", *vflags,
                        "--cc", "dut.v", "--exe", "sim_main.cpp",
                        "--Mdir", str(obj), "--top-module", top],
                       cwd=work, capture_output=True, text=True)
    if r.returncode != 0:
        raise SimError(f"verilate failed:\n{r.stderr[-3500:]}", r.returncode)
    m = subprocess.run(["make", "-C", str(obj), "-f", f"V{top}.mk", f"-j{jobs}"],
                       capture_output=True, text=True)
    if m.returncode != 0:
        raise SimError(f"make failed:\n{m.stderr[-3500:]}", m.returncode)
    return obj / f"V{top}"


def run_sim(exe: Path, stdin: str, *, cwd: Path | None = None) -> SimResult:
    """Run a verilated sim on `stdin`; raise SimError on nonzero rc (2=bad header,
    3=done-poll timeout are preserved on the exception)."""
    r = subprocess.run([str(exe)], input=stdin, capture_output=True, text=True,
                       cwd=str(cwd) if cwd else None)
    if r.returncode != 0:
        raise SimError(f"sim rc={r.returncode}: {r.stderr[-2000:]}", r.returncode)
    return SimResult(r.stdout, r.stderr, r.returncode)


# --- C++ sim harness templates ----------------------------------------------
# The shared prelude + three faithful drive shapes. The C++ is transcribed
# verbatim from the original scripts (bit-exactness lives here), parameterized
# only where the originals genuinely differed. %PLACEHOLDER% substitution avoids
# brace-escaping the C++.

_PRELUDE = r"""
#include "V%TOP%.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <type_traits>
static V%TOP%* d;
static void tk(){d->clk=0;d->eval();d->clk=1;d->eval();}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> void clr(T&s){s=0;}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> void clr(T&s){for(int i=0;i<(int)(sizeof(s)/4);i++)s[i]=0;}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> void p1b(T&s,int b){s=(T)(s|((unsigned long long)1<<b));}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> void p1b(T&s,int b){s[b/32]|=(1U<<(b%32));}
template<typename T,typename std::enable_if<std::is_integral<T>::value,int>::type=0> unsigned long long gv(const T&s,int lo,int w){unsigned long long m=(w>=64)?~0ULL:((1ULL<<w)-1);return(((unsigned long long)s)>>lo)&m;}
template<typename T,typename std::enable_if<!std::is_integral<T>::value,int>::type=0> unsigned long long gv(const T&s,int lo,int w){unsigned long long v=0;for(int b=0;b<w;b++)if((s[(lo+b)/32]>>((lo+b)%32))&1U)v|=(1ULL<<b);return v;}
"""

# FNV-1a-64 over an int64 value, byte-by-byte (matches every digest script).
_FNV = ("      for(int by=0;by<8;by++){ h^=(val>>(8*by))&0xFF; h*=1099511628211ULL; }")


def _main_multipass(n_passes: int, out_mode: str) -> str:
    """main() for the p{k}_start/p{k}_x streamed multi-pass designs
    (fold_network / _keras / _da / _synthetic). out_mode: 'field_slice' prints
    gv(y_out,lo,w) per field; 'fnv_uniform' prints one FNV digest over NO fields
    of OW/NO bits."""
    clr_all = " ".join(f"d->p{k}_start=0; clr(d->p{k}_x);" for k in range(1, n_passes + 1))
    # After the T issue ticks, poll the pass's done before moving on: a
    # combinational-kernel pass raises done on the last issue tick (the poll
    # runs 0 iterations — schedule unchanged), a pipelined pass drains its
    # retire pipe for L more cycles (the T+L schedule).
    drive = "\n".join(
        f"    d->p{k}_start=1; tk(); d->p{k}_start=0;\n"
        f"    for(int s=0;s<T;s++){{ clr(d->p{k}_x); for(int q=0;q<P;q++){{int kk=s*P+q; "
        f"if(kk<N) for(int b=0;b<XW;b++) if(xb[kk][b]) p1b(d->p{k}_x,q*XW+b);}} tk(); }}\n"
        f"    {{int g=0; while(!d->p{k}_done && g++<10000) tk();}}"
        for k in range(1, n_passes + 1))
    if out_mode == "field_slice":
        header = ("  int NS,N,P,T,XW,NO; if(scanf(\"%d %d %d %d %d %d\",&NS,&N,&P,&T,&XW,&NO)!=6) return 2;\n"
                  "  std::vector<int> lo(NO),wd(NO); for(int f=0;f<NO;f++) if(scanf(\"%d %d\",&lo[f],&wd[f])!=2) return 2;")
        output = ('    for(int f=0;f<NO;f++) printf("%llu ", gv(d->y_out, lo[f], wd[f]));\n'
                  '    printf("\\n");')
    elif out_mode == "fnv_uniform":
        header = "  int NS,N,P,T,XW,OW,NO; if(scanf(\"%d %d %d %d %d %d %d\",&NS,&N,&P,&T,&XW,&OW,&NO)!=7) return 2;"
        output = ('    unsigned long long h=1469598103934665603ULL;\n'
                  '    for(int f=0;f<NO;f++){ unsigned long long val=gv(d->y_out, f*(OW/NO), OW/NO);\n'
                  + _FNV + " }\n"
                  '    printf("%llu\\n", h);')
    else:
        raise ValueError(f"multipass out_mode {out_mode!r}")
    return f"""int main(int c,char**v){{Verilated::commandArgs(c,v);
{header}
  d=new V%TOP%;
  for(int smp=0;smp<NS;smp++){{
    std::vector<std::vector<int>> xb(N,std::vector<int>(XW,0)); for(int k=0;k<N;k++)for(int b=0;b<XW;b++)scanf("%d",&xb[k][b]);
    d->clk=0; d->rst=1; {clr_all} d->eval(); tk(); d->rst=0;
{drive}
{output}
  }}
  return 0;}}
"""


def _main_reduce() -> str:
    """main() for the single-pass start/x_in + held bcast_in reduce design
    (fold_scale). Header 'NS N P T XW GW NFO AB'; FNV digest over NFO fields of
    AB bits from acc_out."""
    return r"""int main(int c,char**v){Verilated::commandArgs(c,v);
  int NS,N,P,T,XW,GW,NFO,AB; if(scanf("%d %d %d %d %d %d %d %d",&NS,&N,&P,&T,&XW,&GW,&NFO,&AB)!=8) return 2;
  d=new V%TOP%;
  for(int smp=0;smp<NS;smp++){
    std::vector<std::vector<int>> xb(N,std::vector<int>(XW,0)); for(int k=0;k<N;k++)for(int b=0;b<XW;b++)scanf("%d",&xb[k][b]);
    std::vector<int> g(GW); for(int b=0;b<GW;b++)scanf("%d",&g[b]);
    clr(d->x_in); clr(d->bcast_in);
    for(int b=0;b<GW;b++) if(g[b]) p1b(d->bcast_in,b);
    d->clk=0; d->rst=1; d->start=0; d->eval(); tk(); d->rst=0;
    d->start=1; tk(); d->start=0;
    for(int s=0;s<T;s++){ clr(d->x_in);
      for(int q=0;q<P;q++){int k=s*P+q; if(k<N) for(int b=0;b<XW;b++) if(xb[k][b]) p1b(d->x_in,q*XW+b);}
      tk(); }
    unsigned long long h=1469598103934665603ULL;
    for(int f=0;f<NFO;f++){ unsigned long long val=gv(d->acc_out,f*AB,AB);
""" + _FNV + r""" }
    printf("%llu\n", h);
  }
  return 0;}
"""


def _main_donepoll(guard_ticks: int = 10000) -> str:
    """main() for the flat net_in_0 + start + done-poll design (fold_transformer).
    Header 'NS XB NO EW'; prints gv(y_out, f*EW, EW) per field once done."""
    return r"""int main(int c,char**v){Verilated::commandArgs(c,v);
  int NS,XB,NO,EW; if(scanf("%d %d %d %d",&NS,&XB,&NO,&EW)!=4) return 2;
  d=new V%TOP%;
  for(int smp=0;smp<NS;smp++){
    std::vector<int> xb(XB); for(int b=0;b<XB;b++) scanf("%d",&xb[b]);
    d->clk=0; d->rst=1; d->start=0; clr(d->net_in_0); d->eval(); tk(); d->rst=0;
    for(int b=0;b<XB;b++) if(xb[b]) p1b(d->net_in_0,b);
    d->start=1; tk(); d->start=0;
    int guard=0; while(!d->done && guard++<%GUARD%) tk();
    if(guard>=%GUARD%){fprintf(stderr,"TIMEOUT\n");return 3;}
    for(int f=0;f<NO;f++) printf("%llu ", gv(d->y_out, f*EW, EW));
    printf("\n");
  }
  return 0;}
""".replace("%GUARD%", str(guard_ticks))


def render_harness(top: str, *, family: str, out_mode: str = "field_slice",
                   n_passes: int = 1, guard_ticks: int = 10000) -> str:
    """Assemble a full C++ sim harness for `top`.

    family='multipass' -> _main_multipass(n_passes, out_mode in
      {field_slice, fnv_uniform}); family='reduce' -> _main_reduce (fold_scale);
    family='donepoll' -> _main_donepoll (transformer).
    """
    if family == "multipass":
        body = _main_multipass(n_passes, out_mode)
    elif family == "reduce":
        body = _main_reduce()
    elif family == "donepoll":
        body = _main_donepoll(guard_ticks)
    else:
        raise ValueError(f"unknown harness family {family!r}")
    return (_PRELUDE + body).replace("%TOP%", top)


# --- stdin serialization + bit pack/decode ----------------------------------

def serialize_stdin(header: Sequence[int], sample_rows: Iterable[Sequence[Sequence[int]]],
                    *, field_specs: Sequence[tuple[int, int]] = (),
                    tail_rows: Sequence[Sequence[int]] | None = None) -> str:
    """Serialize a batch to a sim's stdin.

    header: the leading int line (NS N P T ...). field_specs: optional '{lo} {w}'
    lines (field_slice mode). sample_rows: per sample, an iterable of int-bit
    rows (the N per-lane rows, already packed by pack_lane). tail_rows: optional
    per-sample extra row appended AFTER the lane rows (fold_scale's held bcast
    row) — order matters, the C++ reads lanes then bcast.
    """
    lines = [" ".join(map(str, header))]
    lines += [f"{lo} {w}" for (lo, w) in field_specs]
    rows = list(sample_rows)
    tails = list(tail_rows) if tail_rows is not None else [None] * len(rows)
    for row_set, tail in zip(rows, tails):
        for r in row_set:
            lines.append(" ".join(map(str, r)))
        if tail is not None:
            lines.append(" ".join(map(str, tail)))
    return "\n".join(lines) + "\n"


def steps_for(n: int, p: int) -> int:
    """T = ceil(N/P), the fold's temporal step count."""
    return math.ceil(n / p)


def pack_lane(row: Sequence[float], in_sl: Sequence[tuple[int, int]],
              in_fr: Sequence[int]) -> list[int]:
    """Pack one lane's per-feature float values into its XW-bit port vector (LSB
    first, two's-complement masked into each (lo,w) slice). Replaces xbits()."""
    xw = max(lo + w for lo, w in in_sl)
    bits = [0] * xw
    for f, (lo, w) in enumerate(in_sl):
        raw = int(round(float(row[f]) * 2.0 ** in_fr[f])) & ((1 << w) - 1)
        for b in range(w):
            bits[lo + b] = (raw >> b) & 1
    return bits


def decode_fields(vals: Sequence[int], out_sl: Sequence[tuple[int, int]],
                  out_q: Sequence, out_sh: Sequence[int] | None = None) -> np.ndarray:
    """Decode one sample's raw per-field ints to floats. Replaces decode().

    Sign-extend by the PACKED slice width w (out_sl), NOT the qint's nominal
    width, when qint_signed(out_q[f]). Scale by 2**-(qint_frac - out_sh[f]);
    out_sh defaults to all-zero (nominal frac) — the DA path passes a real
    out_shift per field (the semantic fork the review flagged).
    """
    out = np.zeros(len(out_sl), dtype=np.float64)
    for f, (lo, w) in enumerate(out_sl):
        raw = int(vals[f])
        if qint_signed(out_q[f]) and raw >= (1 << (w - 1)):
            raw -= (1 << w)
        sh = 0 if out_sh is None else int(out_sh[f])
        out[f] = raw * 2.0 ** (-(qint_frac(out_q[f]) - sh))
    return out


# --- metrics + verdicts -----------------------------------------------------

def compare(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact (float64 ==, never isclose) agreement metrics between two output
    batches. Raises on output-arity mismatch. Replaces per-script stats()."""
    a = np.asarray(a, dtype=np.float64).reshape(len(a), -1)
    b = np.asarray(b, dtype=np.float64).reshape(len(b), -1)
    if a.shape[1] != b.shape[1]:
        raise RuntimeError(f"output arity mismatch: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    return {"exact_match_rate": float(np.mean(np.all(a == b, axis=1))),
            "max_abs_err": float(diff.max()),
            "mean_abs_err": float(diff.mean()),
            "argmax_agreement": float(np.mean(np.argmax(a, axis=1) == np.argmax(b, axis=1)))}


def assert_varied(series: Sequence) -> None:
    """Raise Degenerate unless `series` has >1 distinct value. The non-degeneracy
    guard — OPT-IN per check (only where the original had it: fold_network,
    fold_scale, fold_synthetic). Do NOT call it for transformer/carve_emit, whose
    originals allow a constant (untrained) output."""
    if len(set(series)) <= 1:
        raise Degenerate("reference output constant across samples — "
                         "fold-invariance would hold vacuously")


def fold_invariant(series_by_factor: dict[int, Sequence], ref: int) -> tuple[bool, dict[int, int]]:
    """Bit-identity of each non-ref factor's per-sample series to ref's. Returns
    (all_match, {P: n_mismatch}). `series` is raw stdout tokens/lines."""
    mism = {}
    ok = True
    for P, ser in series_by_factor.items():
        if P == ref:
            continue
        m = sum(1 for a, b in zip(series_by_factor[ref], ser) if a != b)
        mism[P] = m
        ok = ok and m == 0
    return ok, mism


# --- ground-truth backends (cross-venv subprocess bridges) ------------------

def keras_gold(model_path: Path, x: np.ndarray, *, batch: int = 2048,
               mode: str = "auto", alkaid_python: Path = DEFAULT_ALKAID_PYTHON) -> np.ndarray:
    """Keras/HGQ gold logits for inputs `x`. mode 'auto' runs in-process when the
    gold stack (keras AND hgq) is importable here, else subprocesses to the
    alkaid venv via a .npy round-trip. Loading the HGQ .keras requires `import
    hgq` to register layer classes — probing keras alone is not enough.
    """
    import importlib.util

    def _inproc_ok() -> bool:
        return (importlib.util.find_spec("keras") is not None
                and importlib.util.find_spec("hgq") is not None)

    if mode == "auto":
        mode = "inproc" if _inproc_ok() else "subprocess"
    if mode == "inproc":
        import keras
        import hgq  # noqa: F401  (registers HGQ layers)
        m = keras.saving.load_model(str(model_path))
        return np.asarray(m.predict(x.astype(np.float32), batch_size=batch, verbose=0),
                          dtype=np.float64)
    # subprocess: run under the alkaid venv
    with tempfile.TemporaryDirectory() as td:
        xp, gp = Path(td) / "x.npy", Path(td) / "g.npy"
        np.save(xp, x.astype(np.float32))
        code = ("import numpy as np, keras, hgq\n"
                f"x=np.load(r'{xp}')\n"
                f"m=keras.saving.load_model(r'{model_path}')\n"
                f"g=np.asarray(m.predict(x,batch_size={batch},verbose=0),dtype=np.float64)\n"
                f"np.save(r'{gp}', g)\n")
        r = subprocess.run([str(alkaid_python), "-c", code], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"keras_gold subprocess failed:\n{r.stderr[-3000:]}")
        return np.load(gp)


def comblogic_eval(comb_path: Path, x: np.ndarray, *, backend: str = "python",
                   alkaid_python: Path = DEFAULT_ALKAID_PYTHON) -> np.ndarray:
    """Evaluate an Alkaid CombLogic on flat inputs `x`. backend 'python' uses the
    per-sample reference interpreter (CombLogic.__call__ — the ONLY path that
    survives Graphite's wide-MUL/widening-quantize ops); 'cxx' uses the batched
    predict(). Runs under the alkaid venv (in-process if importable, else subprocess).
    """
    import importlib.util
    inproc = importlib.util.find_spec("alkaid") is not None
    if inproc:
        from alkaid.types import CombLogic
        comb = CombLogic.load(str(comb_path))
        if backend == "python":
            return np.array([np.asarray(comb(x[i]), dtype=np.float64) for i in range(len(x))])
        return np.asarray(comb.predict(x), dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        xp, op = Path(td) / "x.npy", Path(td) / "o.npy"
        np.save(xp, x)
        if backend == "python":
            ev = ("o=np.array([np.asarray(c(x[i]),dtype=np.float64) for i in range(len(x))])")
        else:
            ev = ("o=np.asarray(c.predict(x),dtype=np.float64)")
        code = ("import numpy as np\nfrom alkaid.types import CombLogic\n"
                f"c=CombLogic.load(r'{comb_path}')\nx=np.load(r'{xp}')\n{ev}\n"
                f"np.save(r'{op}', o)\n")
        r = subprocess.run([str(alkaid_python), "-c", code], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"comblogic_eval subprocess failed:\n{r.stderr[-3000:]}")
        return np.load(op)


def rtlmodel_predict(prj_dir: Path, x: np.ndarray, *, prj_name: str = "jedi_linear_graphite",
                     flavor: str = "verilog", alkaid_python: Path = DEFAULT_ALKAID_PYTHON) -> np.ndarray:
    """Rebuild + verilate the Alkaid RTLModel under `prj_dir`, run `x` through the
    SIMULATED Verilog, return float64 outputs. Replaces the absent rtl_probe.py +
    verify_rtl's inline flow, including the macOS binder fixups. Runs under the
    alkaid venv (in-process if importable, else subprocess .npy round-trip)."""
    import importlib.util
    body = _RTLMODEL_BODY
    if importlib.util.find_spec("alkaid") is not None:
        ns: dict = {}
        with tempfile.TemporaryDirectory() as td:
            xp, op = Path(td) / "x.npy", Path(td) / "o.npy"
            np.save(xp, x)
            exec(compile(body, "<rtlmodel>", "exec"), ns)
            ns["_run"](str(prj_dir), str(xp), str(op), prj_name, flavor)
            return np.load(op)
    with tempfile.TemporaryDirectory() as td:
        xp, op = Path(td) / "x.npy", Path(td) / "o.npy"
        np.save(xp, x)
        code = (body + "\n_run(%r,%r,%r,%r,%r)\n"
                % (str(prj_dir), str(xp), str(op), prj_name, flavor))
        r = subprocess.run([str(alkaid_python), "-c", code], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"rtlmodel_predict subprocess failed:\n{r.stderr[-3000:]}")
        return np.load(op)


# Body shared by rtlmodel_predict's in-process exec and its subprocess -c form.
# Mirrors verify_rtl.py: RTLModel.write() + macOS fixups + _compile() with an
# explicit nproc and -Wno-fatal, then predict().
_RTLMODEL_BODY = r"""
import os
import numpy as np
from pathlib import Path
def _run(prj_dir, xp, op, prj_name, flavor):
    from alkaid.types import CombLogic
    from alkaid.codegen.rtl import RTLModel
    prj = Path(prj_dir)
    comb = CombLogic.load(str(prj / "model" / "comb.json.gz"))
    model = RTLModel(comb, prj, prj_name=prj_name, flavor=flavor, print_latency=False)
    model.write()
    mk = prj / "sim" / "build_binder.mk"
    if mk.exists():
        mk.write_text(mk.read_text().replace("-Wl,--no-undefined", ""))
    binder = prj / "sim" / (prj_name + "_wrapper_binder.cc")
    if binder.exists():
        t = binder.read_text()
        if "sc_time_stamp" not in t:
            binder.write_text(t + "\ndouble sc_time_stamp() { return 0.0; }\n")
    model._compile(verbose=False, openmp=False, o3=False, clean=True,
                   nproc=max(1, os.cpu_count() or 1),
                   _env={"VERILATOR_FLAGS": "-Wall -Wno-fatal"})
    x = np.load(xp)
    out = np.asarray(model.predict(x), dtype=np.float64)
    np.save(op, out)
"""


# --- formal BMC (SymbiYosys) ------------------------------------------------

_SBY = """[options]
mode bmc
depth %DEPTH%

[engines]
%ENGINE%

[script]
read_verilog -sv dut.v
prep -top miter

[files]
dut.v
"""


def run_bmc(work: Path, dut_v: str, *, depth: int, engine: str = "smtbmc z3") -> BmcResult:
    """Write dut.v + proof.sby, run `sby -f proof.sby`, classify the result.

    PROVEN is decided EXACTLY as the original did: the literal substring
    '"DONE (PASS"' in sby stdout (sby's returncode is ignored — it can be nonzero
    on a proven run). A non-proven result is TOOL_ERROR when sby/z3 itself failed
    to run a proof, else COUNTEREXAMPLE. Callers translate TOOL_ERROR ->
    EnvUnavailable (skip) so a missing solver is not reported as a disproof.
    """
    work.mkdir(parents=True, exist_ok=True)
    (work / "dut.v").write_text(dut_v)
    (work / "proof.sby").write_text(_SBY.replace("%DEPTH%", str(depth)).replace("%ENGINE%", engine))
    r = subprocess.run(["sby", "-f", "proof.sby"], cwd=work, capture_output=True, text=True)
    if "DONE (PASS" in r.stdout:
        status = "PROVEN"
    elif "DONE (FAIL" in r.stdout:
        status = "COUNTEREXAMPLE"
    else:
        status = "TOOL_ERROR"     # sby/yosys/z3 error, missing engine, etc.
    return BmcResult(status, r.stdout, r.stderr)


# --- graph + input-sample helpers -------------------------------------------

def load_folded_graph(graph_dir: Path):
    """(spec, kernels) for an extracted graph dir, with fold_pool_scales applied
    once. Lazy graphite import (heterograph-only)."""
    from ir.graph_import import load_graph, fold_pool_scales
    s0, k0 = load_graph(str(graph_dir))
    return fold_pool_scales(s0, k0)


def ongrid_samples(shape, frac: int, *, low: int, high: int, seed: int) -> np.ndarray:
    """integers(low, high, shape) * 2**-frac on a fixed grid; the identity-grid
    generator used by correctness (seed 314) and the fold_scale/synthetic draws."""
    rng = np.random.default_rng(seed)
    return rng.integers(low, high, size=shape) * 2.0 ** -frac


def idempotent_samples(kernels: dict, first_layer: str, N: int, F: int, ns: int, *,
                       seed: int) -> np.ndarray:
    """(ns, N, F) inputs drawn so each (particle,feature) sits on its OWN input
    quant grid within its own range — making the per-element input quantizer a
    no-op (removed as a confound). Unsigned elements draw non-negative only; an
    element representing only {0} draws 0. Matches verify_fold_network_keras."""
    iqk = np.asarray(kernels[f"{first_layer}__iqkif0"])           # (3=kif, N, F)
    kb, ib, fb = iqk[0], iqk[1], iqk[2]
    rng = np.random.default_rng(seed)
    xv = np.zeros((ns, N, F), dtype=np.float64)
    for p in range(N):
        for f in range(F):
            kk, it, fr = int(kb[p, f]), int(ib[p, f]), int(fb[p, f])
            hi = min(1 << max(it + fr, 0), 1 << max(fr + 3, 0))
            lo = (-hi + 1) if kk else 0
            m = rng.integers(lo, hi, size=ns)
            xv[:, p, f] = m * 2.0 ** (-fr)
    return xv
