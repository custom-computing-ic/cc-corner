"""
Workarounds for known Alkaid bugs, applied through Alkaid's OWN handler
registry — no Alkaid file is modified. Import and call from any script that
runs under the alkaid venv and TRACES a model (trace_model / trace); plain
keras predict is unaffected.

Known issues (alkaid 0.7.1), each with an upstream report drafted in
docs/alkaid-upstream-issues.md:

1. ReplayReLU rank-4 broadcast (worked around HERE). When negative_slope != 0,
   alkaid/converter/builtin/keras/layers/activation.py::ReplayReLU.call mixes
   `inputs.ravel()` (rank 1), `inputs[None]` (rank+1) and `inputs` (rank n) in
   one np.where — the three only co-broadcast at rank <= 2, so LeakyReLU /
   PReLU / ReLU(negative_slope!=0) raise on conv-shaped tensors. Plain ReLU
   (slope 0) is unaffected.

2. optimize() mis-wraps overflowing Quantizes (NOT worked around here — the
   folded emitter quarantines affected kernels instead; see
   optimisation/network_op.py::_wrap_prone_quantizes). Recorded for
   completeness: baseline CombLogic wraps a quantizer overflow centred (HGQ
   semantics, e.g. 4.97 -> -3.03 on a signed i2 grid); after
   alkaid.trace.passes.optimize the same spec wraps positive (4.97 -> 0.97).
"""


def apply_replay_relu_fix() -> tuple[str, str]:
    """Re-register corrected handlers for the leaky-slope ReLU family.

    Registration is last-wins in Alkaid's registry (HandlerRegMeta), so simply
    defining the class after importing Alkaid's own activation module replaces
    the buggy handler. Returns (before, after) handler class names for
    LeakyReLU so callers can record that the fix landed.
    """
    import keras
    import numpy as np
    # importing the module is what puts alkaid's own (buggy) handlers in the
    # registry; we must land AFTER it.
    import alkaid.converter.builtin.keras.layers.activation  # noqa: F401
    from alkaid.converter.builtin.keras.layers._base import (
        ReplayOperationBase, _registry)

    before = _registry[keras.layers.LeakyReLU].__name__

    class _FixedReplayLeakyReLU(ReplayOperationBase):
        """LeakyReLU on an FVArray of ANY rank: x < 0 ? slope*x : x."""

        handles = (keras.layers.LeakyReLU,)

        def call(self, inputs):
            neg = float(self.op.negative_slope)
            return np.where(inputs < 0, inputs * neg, inputs)

    class _FixedReplayReLU(ReplayOperationBase):
        """ReLU with threshold / max_value / negative_slope, rank-agnostic.

        y = x >= threshold ? min(x, max_value) : slope * (x - threshold)
        (keras semantics; slope 0 reduces to the ordinary clipped ReLU).
        """

        handles = (keras.layers.ReLU,)

        def call(self, inputs):
            th = float(getattr(self.op, "threshold", 0.0) or 0.0)
            neg = float(getattr(self.op, "negative_slope", 0.0) or 0.0)
            mx = getattr(self.op, "max_value", None)
            pos = np.minimum(inputs, float(mx)) if mx is not None else inputs
            return np.where(inputs >= th, pos, (inputs - th) * neg)

    class _FixedReplayPReLU(ReplayOperationBase):
        """PReLU: per-channel learned slopes, broadcast over leading axes."""

        handles = (keras.layers.PReLU,)

        def call(self, inputs):
            alpha = np.asarray(self.op.alpha)
            return np.where(inputs < 0, inputs * alpha, inputs)

    return before, _registry[keras.layers.LeakyReLU].__name__
