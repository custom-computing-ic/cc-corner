"""
Alkaid-backed cost oracle for Fold-IR (Stage 4).

Stages 1–3 use a proxy latency model and a physical-kernel-count area proxy.
This module replaces them with **real Alkaid cost**: each CMVM kernel is solved
by Alkaid's `cmvm_solve` (the da4ml+ distributed-arithmetic solver), which
returns the true LUT area and pipeline latency — the same cost that produced
the `bench/jedi_linear_official/` synthesis numbers.

Cross-environment by necessity: Graphite runs in the `heterograph` conda env;
Alkaid lives in its own venv (`~/.venvs/alkaid`, Python 3.13, no heterograph).
So the oracle shells out to the alkaid venv (as `bench/.../run_official.py`
already does for the CLI) and exchanges kernels/costs as JSON. Results are
cached by (weights, input-QInterval); across a fold-factor sweep the per-lane
kernel never changes (folding changes P and T, not the weight matrix), so only
the first evaluation pays the solver cost.

Honesty about weights: Graphite's IR carries shapes + quantisation but not
trained weight values, and a DA kernel's exact LUT count depends on the weight
bit-patterns. Callers may pass real weights (e.g. from the source .keras) via
``weights_by_node``; otherwise a deterministic **representative** kernel at the
right shape + precision is used. Either way the kernel is **gridded to its
fixed-point qint** before solving (`quantize_to_grid`) — this is the calibration
fix: `cmvm_solve` on continuous floats over-counts ~16x, and gridding lands
within ~15% of HGQ's learned per-element quantisation. Representative weights
still miss trained-weight-specific DA savings (they are random-dense, not
learned-sparse), so absolute LUTs are an over-estimate; passing real gridded
weights closes most of that gap. Learned per-element bit-widths (full HGQ `kq`)
are the remaining refinement.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from heterograph import HGraph

from optimisation.plan import FOLD_NS, fold_summary, validate_fold_annotation

DEFAULT_ALKAID_PYTHON = Path(os.environ.get("RINA_ALKAID_PYTHON", os.environ.get("ALKAID_PYTHON", sys.executable)))

# Worker run *inside the alkaid venv*: read {kernel, qintervals} on stdin,
# solve the CMVM, write {luts, latency} on stdout.
_WORKER = r"""
import sys, json, math
import numpy as np
from alkaid.cmvm import cmvm_solve
spec = json.load(sys.stdin)
kernel = np.array(spec["kernel"], dtype=np.float32)
qint = [tuple(q) for q in spec["qintervals"]] if spec.get("qintervals") else None
pipe = cmvm_solve(kernel, qintervals=qint)
# pipe.latency is a per-output tuple of path delays; reduce to an integer cycle
# proxy. pipe.cost is the total LUT area.
lat = pipe.latency
lat = max(lat) if hasattr(lat, "__iter__") else lat
json.dump({"luts": float(pipe.cost),
           "latency": max(1, int(math.ceil(float(lat))))}, sys.stdout)
"""


# ---------- quantisation helpers --------------------------------------------

QInterval = tuple[float, float, float]   # (min, max, step)


def qint_to_interval(qint: dict) -> QInterval:
    """Graphite QInt {signed,int_bits,frac_bits} -> Alkaid (min,max,step)."""
    step = 2.0 ** (-qint["frac_bits"])
    hi = 2.0 ** qint["int_bits"] - step
    lo = -(2.0 ** qint["int_bits"]) if qint["signed"] else 0.0
    return (lo, hi, step)


def quantize_to_grid(weights: np.ndarray, qint: dict) -> np.ndarray:
    """Round weights to their fixed-point qint grid and clamp to range.

    This is the calibration fix: `cmvm_solve` on *continuous* float weights
    over-counts LUTs ~16x, because the DA solver treats them as full-precision.
    Gridding to the weight qint (as HGQ does before Alkaid solves) lands within
    ~15% of HGQ's learned per-element quantisation — the gross error is the
    missing grid, not the (finer) learned bit-widths.
    """
    step = 2.0 ** (-qint["frac_bits"])
    lo = -(2.0 ** qint["int_bits"]) if qint["signed"] else 0.0
    hi = 2.0 ** qint["int_bits"] - step
    w = np.round(np.asarray(weights, dtype=np.float32) / step) * step
    return np.clip(w, lo, hi).astype(np.float32)


def representative_kernel(shape: list[int], qint: dict) -> np.ndarray:
    """Deterministic weight matrix on the qint grid — same shape+precision as
    the real kernel, used when trained weights aren't supplied."""
    lo, hi, step = qint_to_interval(qint)
    k, n = int(shape[0]), int(shape[1])
    rng = np.random.default_rng(1000 * k + n)
    levels_lo, levels_hi = int(round(lo / step)), int(round(hi / step))
    ints = rng.integers(levels_lo, levels_hi + 1, size=(k, n))
    return (ints.astype(np.float32) * step)


# ---------- cost records ----------------------------------------------------

@dataclass(frozen=True)
class CostRecord:
    """Real Alkaid cost for one CMVM kernel — LUT area, latency cycles, II."""
    luts: float
    latency: int
    ii: int = 1


# ---------- the oracle ------------------------------------------------------

class AlkaidCostModel:
    """Costs CMVM kernels via Alkaid's `cmvm_solve` in the alkaid venv."""

    def __init__(self, alkaid_python: Path | str = DEFAULT_ALKAID_PYTHON,
                 timeout: int = 300):
        """Bind the alkaid-venv python + subprocess timeout; start an empty cache."""
        self.alkaid_python = Path(alkaid_python)
        self.timeout = timeout
        self._cache: dict[str, CostRecord] = {}
        self._available: bool | None = None

    def available(self) -> bool:
        """True if the alkaid venv exists and imports."""
        if self._available is None:
            if not self.alkaid_python.exists():
                self._available = False
            else:
                r = subprocess.run([str(self.alkaid_python), "-c", "import alkaid"],
                                   capture_output=True, text=True)
                self._available = (r.returncode == 0)
        return self._available

    def cost_kernel(self, weights: np.ndarray,
                    qintervals: list[QInterval] | None = None) -> CostRecord:
        """Real (luts, latency) for one CMVM kernel. Cached by (weights, qint)."""
        weights = np.ascontiguousarray(weights, dtype=np.float32)
        key = hashlib.sha1(
            weights.tobytes() + repr(qintervals).encode()
        ).hexdigest()
        if key in self._cache:
            return self._cache[key]
        if not self.available():
            raise RuntimeError(
                f"alkaid venv not available at {self.alkaid_python}; "
                f"pass an explicit alkaid_python= or use the proxy cost model")
        spec = {"kernel": weights.tolist(), "qintervals": qintervals}
        r = subprocess.run([str(self.alkaid_python), "-c", _WORKER],
                           input=json.dumps(spec), capture_output=True,
                           text=True, timeout=self.timeout)
        if r.returncode != 0:
            raise RuntimeError(f"alkaid cmvm_solve failed:\n{r.stderr.strip()}")
        out = json.loads(r.stdout)
        rec = CostRecord(luts=out["luts"], latency=out["latency"], ii=1)
        self._cache[key] = rec
        return rec


# ---------- graph annotation pass -------------------------------------------

def _fold(g: HGraph, v: int) -> dict:
    """Merged op + fold view on the fold-annotated Op-IR graph (read-only —
    writes go through the live fold slice, see annotate_alkaid_cost)."""
    return {**g.pmap[v], **g.pmap[v].get(FOLD_NS, {})}


def _matmul_kernel(g: HGraph, v: int, weights_by_node: dict | None):
    """Return (kernel ndarray, input QIntervals) for a MatMul vertex, or None.

    Kernel = the per-lane weight matrix (shape [K, N]); input QInterval comes
    from the activation predecessor, replicated per contraction input.
    """
    weight_v = act_v = None
    for u in g.in_vx(v):
        us = _fold(g, u)
        if us.get("_type") == "Const" and us.get("role") == "weight":
            weight_v = u
        else:
            act_v = u
    if weight_v is None:
        return None
    wshape = _fold(g, weight_v).get("shape")
    if not wshape or len(wshape) != 2:
        return None
    weight_qint = _fold(g, weight_v)["qint"]
    if weights_by_node and v in weights_by_node:
        kernel = np.asarray(weights_by_node[v], dtype=np.float32)
    else:
        kernel = representative_kernel(wshape, weight_qint)
    # Calibration fix: grid weights to their fixed-point qint before solving,
    # so continuous trained floats don't over-count LUTs ~16x.
    kernel = quantize_to_grid(kernel, weight_qint)
    act_qint = _fold(g, act_v).get("qint") if act_v is not None else weight_qint
    qi = qint_to_interval(act_qint)
    return kernel, [qi] * int(wshape[0])


def annotate_alkaid_cost(g_fold: HGraph, model: AlkaidCostModel,
                         weights_by_node: dict | None = None) -> HGraph:
    """Stamp real per-lane-kernel (luts, latency) onto MatMul vertices in place.

    Non-CMVM ops keep their scheduler-side proxy latency (they are cheap
    relative to the CMVM kernels that dominate DA area). Re-validates the graph.
    """
    for v in g_fold.vertices:
        if _fold(g_fold, v).get("_type") != "MatMul":
            continue
        spec = _matmul_kernel(g_fold, v, weights_by_node)
        if spec is None:
            continue
        kernel, qintervals = spec
        rec = model.cost_kernel(kernel, qintervals)
        # write through the LIVE fold slice (the merged _fold view is a copy)
        slc = g_fold.pmap[v].get(FOLD_NS)
        if slc is None:
            raise RuntimeError(f"vertex {v}: no fold annotation — run "
                               "optimisation.plan.annotate_folds first")
        slc["alkaid_luts"] = rec.luts
        slc["alkaid_latency"] = rec.latency
    issues = validate_fold_annotation(g_fold)
    if issues:
        raise RuntimeError(f"cost annotation broke the fold policy:\n{issues}")
    return g_fold


# ---------- scheduler cost function -----------------------------------------

def alkaid_cost_fn(op_slice: dict) -> tuple[int, int]:
    """Scheduler cost model: real MatMul latency where annotated, else proxy."""
    from optimisation.scheduler import default_cost
    if op_slice.get("_type") == "MatMul" and op_slice.get("alkaid_latency") is not None:
        return int(op_slice["alkaid_latency"]), 1
    return default_cost(op_slice)


def real_area_luts(g_fold: HGraph) -> float:
    """Total physical LUTs: lanes_P copies of each annotated CMVM kernel."""
    total = 0.0
    for v in g_fold.vertices:
        fs = _fold(g_fold, v)
        luts = fs.get("alkaid_luts")
        if luts is not None:
            total += fs.get("lanes_P", 1) * luts
    return total


# ---------- real-cost design-space exploration ------------------------------
# Reuses the Stage-3 DSE machinery (DesignPoint / Pareto frontier), but area is
# real LUTs and latency is the real-cost schedule.

def alkaid_design_point(g_op: HGraph, *, factor: int, model: AlkaidCostModel,
                        weights_by_node: dict | None = None):
    """One real-cost DSE point at fold `factor` — real LUTs + real-cost schedule."""
    from optimisation.dse import DesignPoint
    from optimisation.plan import annotate_folds
    from optimisation.scheduler import schedule

    g_fold = annotate_folds(g_op, factor=factor)
    annotate_alkaid_cost(g_fold, model, weights_by_node)
    sched = schedule(g_fold, cost=alkaid_cost_fn).metrics()
    summary = fold_summary(g_fold)
    return DesignPoint(
        factor=factor,
        area=round(real_area_luts(g_fold)),   # real LUTs, not kernel count
        latency=sched["schedule_length"],
        ii=sched["initiation_interval_proxy"],
        throughput=sched["throughput_proxy"],
        num_groups=summary["num_groups"],
    )


def alkaid_explore(g_op: HGraph, *, factors=None,
                   model: AlkaidCostModel | None = None,
                   weights_by_node: dict | None = None) -> dict:
    """Real-cost DSE: every point (real LUTs, real latency) + Pareto frontier."""
    from optimisation.dse import _max_parallelism, pareto_frontier

    model = model or AlkaidCostModel()
    if factors is None:
        factors = range(1, _max_parallelism(g_op) + 1)
    points = []
    seen: set[tuple[int, int, int]] = set()
    for factor in factors:
        p = alkaid_design_point(g_op, factor=factor, model=model,
                                weights_by_node=weights_by_node)
        key = (p.area, p.latency, p.ii)
        if key in seen:
            continue
        seen.add(key)
        points.append(p)
    points.sort(key=lambda p: (p.area, p.latency))
    return {"points": points, "frontier": pareto_frontier(points)}
