"""
Emit half of the ALIR <-> Graphite bridge (Stage 7).

Serializes a Graphite Arch-IR graph into an ALIR spec dict, hands it to a
worker running in the ALKAID venv (`alkaid_emit_worker.py`), which rebuilds
it as an `alkaid.types.CombLogic`, executes it with Alkaid's own ALIR
interpreter (verification), and emits a REAL Verilog RTL project through
Alkaid's `RTLModel` backend — real constants, real widths, OOC synthesis
scripts, not Graphite's pseudo-Verilog.

The vertex mapping is 1:1 by construction (Arch-IR is DAIS/ALIR-flavored;
docs/alir.md opcode table):

    Input(buf_idx)       -> opcode -1 (read input)
    Const(value)         -> opcode  5 (data = value / qint.step)
    AddSub(sign, shift)  -> opcode  0 / 1 (data = shift on operand 1)
    AddConst(constant)   -> opcode  4 (data_low = constant, data_high = frac)
    Mul                  -> opcode  7
    ReLU                 -> opcode  2
    Quantize             -> opcode  3
    Lookup(table)        -> opcode  8 (+ a table record; the worker builds the
                            LookupTable content from the registered function)

Graph-level `outputs` / `inp_shifts` map onto ALIR's out_idxs/out_shifts/
out_negs/inp_shifts verbatim.

Scope (v1): combinational kernels — the CombLogic is emitted unpipelined
(all op latencies 0; pass latency_cutoff to the worker to let Alkaid
pipeline it). Emits the fully-unrolled design or a single per-lane PE
kernel; the sequential folded wrapper (muxes + FSM per the Stage-2/5
schedule + hardware report) is the next increment.

Table semantics follow the HGQ2 softmax decomposition: 'exp' maps x ->
exp(-x) (stable-softmax inputs are max - score >= 0), 'inv' maps x -> 1/x
(guarded at 0). Register more via TABLE_FNS on the worker side.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from heterograph import HGraph

from emit.alkaid_cost import DEFAULT_ALKAID_PYTHON, qint_to_interval

_WORKER_PATH = Path(__file__).resolve().parent / "alkaid_worker.py"


# ---------- Arch-IR -> ALIR spec ---------------------------------------------

def _vp(g: HGraph, v: int) -> dict:
    """Arch-IR property slice for vertex `v` (empty dict if unannotated)."""
    return g.pmap[v]


def _topo(g: HGraph) -> list[int]:
    """DFS post-order topological sort of the Arch-IR graph."""
    seen: set[int] = set()
    order: list[int] = []

    def dfs(v: int) -> None:
        """Recurse successors, then append v — yields post-order."""
        seen.add(v)
        for u in g.out_vx(v):
            if u not in seen:
                dfs(u)
        order.append(v)

    for v in g.vertices:
        if v not in seen:
            dfs(v)
    order.reverse()
    return order


def _ports(g: HGraph, v: int) -> tuple[int, int]:
    """Return (port-0, port-1) predecessor vertices — raise if either is missing."""
    by_port: dict[int, int] = {}
    for u in g.in_vx(v):
        p = g.pmap[(u, v)].get("port")
        if p is not None:
            by_port[p] = u
    if set(by_port) != {0, 1}:
        raise RuntimeError(f"arch vertex {v}: missing port annotations")
    return by_port[0], by_port[1]


def arch_to_alir_spec(g_arch: HGraph, cmvm: bool = False) -> dict:
    """Serialize an Arch-IR graph to the bridge's ALIR spec dict.

    JSON-safe; the alkaid-venv worker turns it into a real CombLogic.

    cmvm=True: const-weight MatMul rows recorded by the lowering are NOT
    serialized as naive muls+adds; instead each row output becomes a
    ``cmvm_out`` placeholder (opcode 100) and the row's kernel + input
    references ship in ``spec["cmvm_regions"]`` — the worker solves each
    kernel with Alkaid's DA solver (cmvm_solve) and splices the shift-add
    fragment in. Downstream ops (bias adds, RND narrowing) are untouched.
    """
    prog = g_arch.pmap.get("arch", {})
    if not prog:
        raise RuntimeError("missing graph-level 'arch' program metadata")

    idx: dict[int, int] = {}
    ops: list[dict] = []
    tables: list[dict] = []
    table_idx: dict[tuple, int] = {}

    regions = prog.get("cmvm_regions") or [] if cmvm else []
    skip: set[int] = set()
    placeholder: dict[int, tuple[int, int, int]] = {}
    for r, reg in enumerate(regions):
        for i, row in enumerate(reg["rows"]):
            skip.update(row["op_ids"])
            for col, out_v in enumerate(row["outputs"]):
                placeholder[out_v] = (r, i, col)

    def emit(v: int, id0: int, id1: int, opcode: int, data: int) -> None:
        """Append one ALIR op for vertex `v`; record its index in `idx`."""
        slc = _vp(g_arch, v)
        # prefer the lowering's exact value interval over the envelope qint
        q = tuple(slc["qiv"]) if "qiv" in slc else qint_to_interval(slc["qint"])
        idx[v] = len(ops)
        ops.append({"id0": id0, "id1": id1, "opcode": opcode, "data": data,
                    "qint": list(q)})

    for v in _topo(g_arch):
        p = _vp(g_arch, v)
        op = p.get("_type")
        if op is None:
            continue
        if v in placeholder:
            r, i, col = placeholder[v]
            slc = _vp(g_arch, v)
            q = tuple(slc.get("qiv") or qint_to_interval(slc["qint"]))
            idx[v] = len(ops)
            ops.append({"id0": -1, "id1": -1, "opcode": 100, "data": 0,
                        "qint": list(q), "region": r, "row": i, "col": col})
            continue
        if v in skip:
            continue
        if op == "Input":
            emit(v, p["buf_idx"], -1, -1, 0)
        elif op == "Const":
            step = 2.0 ** (-p["qint"]["frac_bits"])
            emit(v, -1, -1, 5, int(round(p["value"] / step)))
        elif op == "AddSub":
            a, b = _ports(g_arch, v)
            emit(v, idx[a], idx[b], 0 if p.get("sign", 1) == 1 else 1,
                 int(p.get("shift", 0)))
        elif op == "AddConst":
            (a,) = list(g_arch.in_vx(v))
            frac = p["qint"]["frac_bits"]
            data = (int(p["constant"]) & 0xFFFFFFFF) | (int(frac) << 32)
            emit(v, idx[a], -1, 4, data)
        elif op == "Mul":
            a, b = _ports(g_arch, v)
            emit(v, idx[a], idx[b], 7, 0)
        elif op == "ReLU":
            if p.get("negate"):
                raise RuntimeError("negated ReLU not supported by the bridge")
            (a,) = list(g_arch.in_vx(v))
            emit(v, idx[a], -1, 2, 0)
        elif op == "Quantize":
            (a,) = list(g_arch.in_vx(v))
            emit(v, idx[a], -1, 3, 0)
        elif op == "Lookup":
            (a,) = list(g_arch.in_vx(v))
            # The table's domain must be the producer's EXACT interval (qiv) —
            # the same rule emit() applies to the op itself — because ALIR
            # asserts `table size == round((max-min)/step)+1` of the op's own
            # interval. Building from the envelope qint only works when the
            # producer's tracked interval fills its declared box (true for the
            # transformer's overflow-narrowed Quantizes — an accident, not an
            # invariant); any tighter producer (a weighted MatMul, a carved
            # elem_iv input) hard-fails at the worker. The dedup key uses the
            # same interval so equal-envelope/unequal-domain lookups cannot
            # collapse onto one (wrong) table. Table quantization semantics
            # (round/overflow modes, fn params) ride along — see
            # UnaryLUTProps; defaults reproduce the historical RND_CONV+SAT.
            aslc = _vp(g_arch, a)
            in_q = tuple(aslc["qiv"]) if "qiv" in aslc \
                else qint_to_interval(aslc["qint"])
            # gridding box = the oq's DECLARED range (grid_qint), not the
            # content envelope the op itself declares — SAT/SAT_SYM must
            # clip at the trained quantizer's rails
            out_q = qint_to_interval(p.get("grid_qint") or p["qint"])
            rnd = p.get("round_mode", "RND_CONV")
            ovf = p.get("overflow_mode", "SAT")
            prm = p.get("fn_params") or {}
            key = (p["table"], tuple(in_q), tuple(out_q), rnd, ovf,
                   tuple(sorted(prm.items())))
            if key not in table_idx:
                table_idx[key] = len(tables)
                tables.append({"fn": p["table"], "qint_in": list(in_q),
                               "qint_out": list(out_q), "round": rnd,
                               "overflow": ovf, "params": dict(prm)})
            emit(v, idx[a], -1, 8, table_idx[key])
        else:
            raise RuntimeError(f"unsupported Arch-IR op_type {op!r}")

    n_inputs = sum(1 for v in g_arch.vertices
                   if _vp(g_arch, v).get("_type") == "Input")
    outputs = prog["outputs"]
    spec = {
        "shape": [n_inputs, len(outputs)],
        "inp_shifts": list(prog.get("inp_shifts", [])),
        "out_idxs": [idx[o["vertex_id"]] for o in outputs],
        "out_shifts": [int(o.get("shift", 0)) for o in outputs],
        "out_negs": [bool(o.get("neg", False)) for o in outputs],
        "ops": ops,
        "tables": tables,
    }
    if regions:
        spec["cmvm_regions"] = [{
            "kernel": reg["kernel"],
            "rows": [{"input_idx": [idx[a] for a in row["inputs"]],
                      "in_qivs": row["in_qivs"]}
                     for row in reg["rows"]],
        } for reg in regions]
    return spec


# ---------- Graphite-side reference evaluator ---------------------------------

def evaluate_arch(g_arch: HGraph, inputs: np.ndarray) -> np.ndarray:
    """Numpy reference execution of an Arch-IR graph (float64).

    Used to cross-check Alkaid's ALIR interpreter. Linear ops (AddSub, Mul,
    Const, ReLU) are exact for on-grid, in-range values; Quantize/Lookup
    round to the output grid (RND), which may differ from ALIR's truncation
    by one step — compare with a one-step tolerance on those paths.
    """
    def grid(x: float, qint: dict) -> float:
        """Round `x` to the qint fixed-point grid and clamp to its range."""
        step = 2.0 ** (-qint["frac_bits"])
        lo = -(2.0 ** qint["int_bits"]) if qint["signed"] else 0.0
        hi = 2.0 ** qint["int_bits"] - step
        return float(np.clip(np.round(x / step) * step, lo, hi))

    val: dict[int, float] = {}
    for v in _topo(g_arch):
        p = _vp(g_arch, v)
        op = p.get("_type")
        if op is None:
            continue
        if op == "Input":
            val[v] = float(inputs[p["buf_idx"]])
        elif op == "Const":
            val[v] = grid(p["value"], p["qint"])
        elif op == "AddSub":
            a, b = _ports(g_arch, v)
            val[v] = val[a] + p.get("sign", 1) * val[b] * 2.0 ** p.get("shift", 0)
        elif op == "AddConst":
            (a,) = list(g_arch.in_vx(v))
            step = 2.0 ** (-p["qint"]["frac_bits"])
            val[v] = val[a] + p["constant"] * step
        elif op == "Mul":
            a, b = _ports(g_arch, v)
            val[v] = val[a] * val[b]
        elif op == "ReLU":
            (a,) = list(g_arch.in_vx(v))
            val[v] = max(val[a], 0.0)
        elif op == "Quantize":
            (a,) = list(g_arch.in_vx(v))
            val[v] = grid(val[a], p["qint"])
        elif op == "Lookup":
            (a,) = list(g_arch.in_vx(v))
            prm = p.get("fn_params") or {}
            fn = {"exp": lambda x: float(np.exp(-x)),
                  "inv": lambda x: 1.0 / max(x, 2.0 ** (-p["qint"]["frac_bits"])),
                  "sigmoid": lambda x: 1.0 / (1.0 + float(np.exp(-x))),
                  "tanh": lambda x: float(np.tanh(x)),
                  "exp_neg": lambda x: float(np.exp(-x * prm.get("scaler", 1.0))),
                  "inv_eps": lambda x: 1.0 / (x + prm.get("eps", 1e-7)),
                  }[p["table"]]
            # NOTE (documented above): this reference rounds/saturates where
            # the worker applies the table's own round/overflow modes and the
            # RTL wraps out-of-domain addresses — Lookup paths are NOT
            # oracle-grade here; gate against the ALIR interpreter/Verilator.
            val[v] = grid(fn(val[a]), p["qint"])
        else:
            raise RuntimeError(f"unsupported op {op!r}")

    prog = g_arch.pmap["arch"]
    out = []
    for o in prog["outputs"]:
        x = val[o["vertex_id"]] * 2.0 ** o.get("shift", 0)
        out.append(-x if o.get("neg") else x)
    return np.array(out)


# ---------- the emitter (drives the alkaid-venv worker) -----------------------

class AlkaidEmitter:
    """Emit real Verilog from Arch-IR via Alkaid's RTL backend."""

    def __init__(self, alkaid_python: Path | str = DEFAULT_ALKAID_PYTHON,
                 timeout: int = 900):
        """Bind the alkaid-venv python + subprocess timeout for the emit worker."""
        self.alkaid_python = Path(alkaid_python)
        self.timeout = timeout

    def available(self) -> bool:
        """True if the alkaid venv exists and imports."""
        if not self.alkaid_python.exists():
            return False
        r = subprocess.run([str(self.alkaid_python), "-c", "import alkaid"],
                           capture_output=True, text=True)
        return r.returncode == 0

    def _run(self, payload: dict) -> dict:
        """Run the emit worker in the alkaid venv — JSON in on stdin, JSON out."""
        r = subprocess.run([str(self.alkaid_python), str(_WORKER_PATH)],
                           input=json.dumps(payload), capture_output=True,
                           text=True, timeout=self.timeout)
        if r.returncode != 0:
            raise RuntimeError(f"alkaid emit worker failed:\n{r.stderr[-3000:]}")
        # Surface the worker's diagnostics (quarantine fallbacks etc.) even on
        # success -- they are load-bearing signals, not noise.
        import sys as _sys
        for line in r.stderr.splitlines():
            if "[alkaid_worker]" in line:
                print(line, file=_sys.stderr, flush=True)
        return json.loads(r.stdout)

    def execute(self, g_arch: HGraph, inputs: np.ndarray,
                cmvm: bool = False) -> np.ndarray:
        """Run the kernel through Alkaid's ALIR interpreter (verification)."""
        spec = arch_to_alir_spec(g_arch, cmvm=cmvm)
        out = self._run({"mode": "execute", "spec": spec,
                         "inputs": np.asarray(inputs, dtype=float).tolist()})
        return np.array(out["outputs"])

    def emit(self, g_arch: HGraph, out_dir: Path | str,
             module_name: str = "graphite_kernel",
             flavors: tuple[str, ...] = ("verilog",),
             latency_cutoff: float = -1,
             cmvm: bool = False,
             verify_inputs: np.ndarray | None = None,
             optimize: bool = True) -> dict:
        """Generate real hardware projects from an Arch-IR graph.

        flavors: any of "verilog" (RTL project under <out_dir>/rtl/) and
        "vitis" (HLS C++ project under <out_dir>/hls/). latency_cutoff > 0
        lets Alkaid pipeline the RTL; -1 emits pure combinational. If
        verify_inputs is given, the worker also runs the ALIR interpreter
        and returns its outputs for cross-checking. The result always
        carries Alkaid's analytical metrics (luts, comb_delay_ns).

        optimize (default True): run Alkaid's full pass pipeline
        (canon/DCE/CSE/null-quant/affine-interval retrace + surrogate) on the
        spliced CombLogic before emit — the same passes `alkaid convert`
        applies to its own designs. Semantics-preserving; closes the LUT gap
        to Alkaid. Set False to emit the un-optimised design (ablation).
        """
        spec = arch_to_alir_spec(g_arch, cmvm=cmvm)
        payload = {"mode": "emit", "spec": spec, "out_dir": str(out_dir),
                   "module_name": module_name, "flavors": list(flavors),
                   "latency_cutoff": latency_cutoff, "optimize": optimize}
        if verify_inputs is not None:
            payload["inputs"] = np.asarray(verify_inputs, dtype=float).tolist()
        return self._run(payload)

    def emit_verilog(self, g_arch: HGraph, out_dir: Path | str,
                     module_name: str = "graphite_kernel",
                     latency_cutoff: float = -1,
                     verify_inputs: np.ndarray | None = None) -> dict:
        """Back-compat wrapper: Verilog-only emit (project under <out_dir>/rtl/)."""
        return self.emit(g_arch, out_dir, module_name, ("verilog",),
                         latency_cutoff, verify_inputs=verify_inputs)

    def metrics(self, g_arch: HGraph) -> dict:
        """Alkaid's white-box metrics for the kernel, no emission: runs the
        surrogate pass on the bridged CombLogic and returns luts +
        comb_delay_ns (same model `alkaid convert` reports)."""
        spec = arch_to_alir_spec(g_arch)
        return self._run({"mode": "execute", "spec": spec})
