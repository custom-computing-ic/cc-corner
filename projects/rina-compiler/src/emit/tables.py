"""
Graphite-side lookup-table content math (numpy only, both envs).

THE sync contract: TABLE_FNS here mirrors emit/alkaid_worker.py::TABLE_FNS
(the worker runs in the alkaid venv and cannot import this module through the
bridge payload, so the function bodies exist twice — keep them identical).
evaluate_arch keeps scalar-float variants of the legacy 'exp'/'inv' pair with
its own guards; it is documented as not oracle-grade for Lookup paths.

Why graphite needs the contents at LOWERING time: the Lookup's Arch-IR
interval must be the table CONTENT envelope, not the declared oq box.
Alkaid's `to_spec` infers the ROM word width from the actual values while the
RTL port reads the op's declared width — a declared box wider than the values
(tanh in [-1,1] declared s2f5) makes the memfile 7 bits against an 8-bit
port, and every negative entry silently loses its sign bit (baseline emit;
the optimize() retrace papers over it, but wrap-prone kernels must emit
baseline). Stamping the true envelope makes declared == inferred by
construction, and tightens every downstream interval (a softmax denominator
bound becomes L·max(exp) instead of L·boxmax — recon measured a 4x-inflated
reciprocal ROM from the old full-box stamp).
"""
from __future__ import annotations

import numpy as np

TABLE_FNS = {
    "exp": lambda x, **_: np.minimum(np.exp(-x), 1.0 - 2.0**-10),
    "inv": lambda x, **_: 1.0 / np.maximum(
        x, np.min(x[x > 0]) if (x > 0).any() else 1.0),
    "sigmoid": lambda x, **_: 1.0 / (1.0 + np.exp(-x)),
    "tanh": lambda x, **_: np.tanh(x),
    "exp_neg": lambda x, scaler=1.0, **_: np.exp(-x * scaler),
    "inv_eps": lambda x, eps=1e-7, **_: 1.0 / (x + eps),
}


def _grid_values(values: np.ndarray, box: tuple, round_mode: str,
                 overflow_mode: str) -> np.ndarray:
    """Quantize table content to the oq grid — the same rule the worker's
    build_table applies (np.round+np.clip == RND_CONV+SAT; anything else via
    the `quantizers` package when available, else an exact local fallback for
    the two modes HGQ tables actually use)."""
    lo, hi, step = box
    if (round_mode, overflow_mode) == ("RND_CONV", "SAT"):
        return np.clip(np.round(values / step) * step, lo, hi)
    # RND = floor(x/step + 0.5)*step (half-up); SAT_SYM clips to +/-(2^i - step)
    if round_mode == "RND":
        v = np.floor(values / step + 0.5) * step
    elif round_mode == "RND_CONV":
        v = np.round(values / step) * step
    else:
        raise ValueError(f"table round mode {round_mode!r} not supported")
    if overflow_mode == "SAT":
        return np.clip(v, lo, hi)
    if overflow_mode == "SAT_SYM":
        return np.clip(v, -hi if lo < 0 else lo, hi)
    raise ValueError(f"table overflow mode {overflow_mode!r} not supported")


def content_interval(table: str, domain: tuple, declared_box: tuple,
                     round_mode: str = "RND_CONV", overflow_mode: str = "SAT",
                     fn_params: dict | None = None) -> tuple:
    """Exact (lo, hi, step) of the table CONTENT for a producer `domain`
    (lo, hi, step) and the oq's declared box — what the emitted ROM actually
    holds, hence what the Lookup's Arch interval must declare."""
    dlo, dhi, dstep = domain
    n = int(round((dhi - dlo) / dstep)) + 1
    xs = dlo + dstep * np.arange(n)
    vals = np.asarray(TABLE_FNS[table](xs, **(fn_params or {})),
                      dtype=np.float64)
    vals = _grid_values(vals, declared_box, round_mode, overflow_mode)
    return (float(vals.min()), float(vals.max()), declared_box[2])
