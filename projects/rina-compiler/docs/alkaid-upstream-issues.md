# Alkaid upstream issue drafts

Three bugs found in **alkaid 0.7.1 / hgq2 0.1.9** while bringing up graphite's
CNN and LUT-activation paths (2026-08-04). All are reproducible without
graphite. Drafts below are ready to file; graphite-side workarounds are noted
so nothing here is blocking. (A fourth defect, `QAffinedUnaryFunctionLUT`'s
float32/float64 mixed-dtype crash in `_QFunctionLUT`'s table build, is noted
at the end — graphite simply excludes that layer.)

---

## 1. `ReplayReLU` mis-broadcasts on rank ≥ 3 input when `negative_slope != 0`

**Where:** `alkaid/converter/builtin/keras/layers/activation.py::ReplayReLU.call`

**Symptom:** tracing any model containing `keras.layers.LeakyReLU`,
`keras.layers.PReLU`, or `keras.layers.ReLU(negative_slope=...)` applied to a
conv-shaped tensor raises `ValueError: shape mismatch` inside `np.where`.
Dense-shaped (rank ≤ 2) activations trace fine, which is presumably why this
was not caught. Plain `ReLU` (slope 0) short-circuits to `alkaid.trace.ops.relu`
and is unaffected.

**Cause:** the three operands of the `np.where` carry different ranks —

```python
z_cond   = inputs.ravel()                 # rank 1   (N,)
neg_part = (inputs[None] - th) * neg      # rank n+1 (1, *shape)
pos_part = inputs                         # rank n   (*shape)
return np.where(z_cond < 0, neg_part, pos_part)
```

These only co-broadcast when `inputs` is rank ≤ 2. For a `(1, 8, 8, 4)` conv
activation: `(256,)` vs `(1, 1, 8, 8, 4)` vs `(1, 8, 8, 4)` → no common shape.

**Minimal reproducer** (alkaid venv):

```python
import keras, numpy as np
from hgq.layers import QDense
from alkaid.converter import trace_model

x = keras.Input((2, 2, 2))
y = keras.layers.LeakyReLU(negative_slope=0.25)(x)
m = keras.Model(x, y)
m(np.zeros((1, 2, 2, 2), np.float32))          # primes fine
trace_model(m, ...)                            # raises ValueError: shape mismatch
# the same model with Input((4,)) traces fine
```

**Suggested fix:** drop the `ravel()`/`[None]` and keep everything at the
input's own rank:

```python
return np.where(inputs >= th,
                np.minimum(inputs, max_value) if max_value is not None else inputs,
                (inputs - th) * neg)
```

**Graphite-side workaround:** `bench/alkaid_fixes.py::apply_replay_relu_fix`
re-registers corrected handlers via Alkaid's own registry (last-wins); no
alkaid file is modified.

---

## 2. `optimize()` changes Quantize overflow semantics (centred wrap → positive mod)

**Where:** the `alkaid.trace.passes.optimize` pipeline (affine retrace /
quantizer canonicalisation stage).

**Symptom:** for a spec containing a Quantize whose INPUT interval exceeds its
declared range (so the quantizer overflows at runtime — the HGQ `WRAP` case),
the optimized CombLogic disagrees with the baseline CombLogic of the *same
spec* on the *same input*. This is entirely internal to Alkaid: both values
come from Alkaid's own interpreters.

Measured (graphite CNN conv kernel, one output channel with declared
`k=1, i=2, f=5`, post-ReLU input reaching ≈4.97):

| | value |
|---|---|
| baseline CombLogic (and emitted RTL) | **−3.03125** — centred wrap `((x + 2^i) mod 2^{i+1}) − 2^i`, matches HGQ/Keras exactly |
| after `optimize()` | **+0.96875** — positive wrap `x mod 2^i` |

The retraced output qint is reported as `[0, 2^i)` *unsigned* — i.e. the pass
sees the quantizer's input is provably non-negative (post-ReLU) and narrows
the signed declared format to unsigned, which silently moves the wrap base
point. For inputs in `[2^i, 2^{i+1})`, HGQ/baseline give `x − 2^{i+1}`
(negative); optimized gives `x − 2^i` (positive).

Every layer-bisected mismatch in graphite's trained-CNN oracle decoded as
`wrong == correct mod 2^i` exactly (five distinct windows checked tap by tap),
and quarantining exactly the wrap-capable kernels turns the full 256-sample
gate from 205/256 to 256/256 — the residual failures are fully accounted for
by this one semantics change.

**Why it matters:** HGQ's `overflow_mode='WRAP'` is the *default*, so a learned
activation quantizer narrower than its producer's range wraps **by design in
the trained function**. A pass that changes the wrap semantics changes the
function.

**Minimal reproducer sketch** (alkaid venv): build any CombLogic whose chain is
`relu → quantize(k=1, i=2, f=5)` with an input interval reaching ≥ 4; evaluate
baseline vs `optimize(comb)` at `x = 4.96875`. Expect −3.03125 vs +0.96875.

**Graphite-side workaround:**
`optimisation/network_op.py::_wrap_prone_quantizes` detects (exactly, from the
tracked per-scalar intervals) any kernel containing an overflow-capable
Quantize and falls back to the baseline (multiplier) emit for that kernel
only; the rest of the design keeps DA. With the workaround, DA designs are
256/256 bit-exact to Keras on both trained CNN benches.

**Sharper upstream framing:** either `optimize()` should preserve wrap
semantics for out-of-range inputs, or Quantize overflow should be documented
as UB — in which case the tracer should *reject* specs whose tracked input
interval exceeds a quantizer's range rather than silently mis-computing.

---

## 3. `_QSoftmax` replay mis-applies batch-inclusive axes after a rank-dropping op

**Where:** `hgq/_alkaid_keras_plugin/activation.py::_QSoftmax.call`

**Symptom:** tracing a model whose `QSoftmax` sits downstream of a Flatten (or
any op after which the traced FVArray no longer carries the batch axis) raises
`IndexError`. `QSoftmax.build()` normalises `self.axes` to non-negative
**batch-inclusive** indices, and the replay applies them directly to the
traced array — but alkaid's Flatten replay is `inputs.ravel()`, which folds
away the size-1 batch axis ((1,3,3,4) → (36,)), so a rank-2 keras tensor
reaches the handler as rank-1 and `axes=(1,)` indexes out of range.

**Reproducer:** `QConv2D → Flatten → QDense(10) → QSoftmax()`, trace_model →
IndexError. The same model without the Flatten traces fine.

**Suggested fix:** in `_QSoftmax.call`, compare the traced rank against the
keras input's batch-inclusive rank and shift the axes down by one when the
batch axis is absent (and assert none becomes negative).

**Graphite-side workaround:** `bench/lut_digits/trace_check.py::
_install_qsoftmax_rank_fix` re-registers a rank-aware handler through
Alkaid's own registry; no alkaid/hgq file modified.

---

## 4 (minor). `QAffinedUnaryFunctionLUT` untraceable: float32 weights vs float64 table grid

`_QFunctionLUT.call`'s deferred activation does `ky * op.scale + op.bias` on
the float64 grid `make_table` produces; TF raises
`InvalidArgumentError: expected to be a double tensor but is a float tensor`.
One-line fix: cast `op.scale`/`op.bias` (or the grid) explicitly. Until then
the class is untraceable; graphite rejects it at import.

## 5. Pipelined RTL codegen mis-computes deep kernels (transform correct, stages wrong)

**Version:** alkaid 0.7.1, `RTLModel(latency_cutoff=N)` Verilog flavor.

**Symptom.** For some kernels the emitted pipelined RTL computes different
values than the combinational emit of the same `CombLogic` — in STEADY STATE
(constant input held, pipe fully flushed), so it is not a timing/latency
misread. Measured on the JEDI-linear fused emb0+emb1 chain (22 stages at
cutoff 5, 39-bit input): 22/64 outputs differ from the comb reference on
random grid inputs; the emb3 chain (21 stages) is also affected. Shallow
kernels are fine (2-stage emb0-only chain and three CNN kernels at 4/2/5
stages are bit-exact).

**Key isolation.** `RTLModel._pipe` — the `Pipeline` of cascaded per-stage
`CombLogic`s that codegen consumes — evaluates CORRECTLY in python:
`pipe(x) == comb(x)` exactly on the same samples that the emitted RTL gets
wrong. So the pipeline *transform* preserves values; the divergence is
introduced by the per-stage Verilog *codegen* (stage module emission or the
inter-stage interface). Depth correlates (deep kernels fail, shallow pass),
suggesting the trigger is some op class landing on/near a stage boundary —
not yet pinned to the op.

**Repro (graphite side).**
- `python -m evaluation.fold_network_keras 16 graph_p8x3f pipe` — with the
  worker's RTL A/B quarantine disabled, the assembly is fold-invariant but
  0/16 vs Keras; the per-kernel A/B (`emit/alkaid_worker.py::_rtl_ab_check`)
  reports the mis-computing kernels.
- Standalone: emit the fused chain with `latency_cutoff=5`, drive
  `{name}_wrapper` with a constant random input for `stages+3` cycles,
  compare `model_out` slots against `comb(x)` — differs; the same procedure
  on the 2-stage kernel matches.

**Workaround in graphite** (no Alkaid file modified): the emit worker A/Bs
every pipelined kernel twice — `pipe(x)` vs `comb(x)` in python (catches
transform-level divergence), then the emitted wrapper RTL under Verilator vs
the comb reference (catches this bug) — and falls back to the combinational
emit for any kernel that fails either check, so assemblies are never
silently wrong (they lose pipelining on affected kernels only).

**ROOT CAUSE (pinned).** The pipelined TOP module sizes some inter-stage
wires inconsistently with the stage modules it emits alongside them —
independent elaboration through yosys flags it directly:

```
Warning: Resizing cell port pass2c0.stage0.model_out from 5995 bits to 6341 bits.
Warning: Resizing cell port pass2c0.stage20.model_out from 868 bits to 1618 bits.
Warning: Resizing cell port pass2c2.stage18.model_out from 1970 bits to 2066 bits.
```

i.e. the top declares `wire [5994:0] stage0_out` while its own
`module pass2c0_stage0` declares `output [6340:0] model_out` — the upper
346 bits of the stage-0 boundary (750 bits at stage 20) are silently
truncated by implicit port-width resolution, which is exactly why the RTL
mis-computes while the python `Pipeline` cascade (same stage split, no
wiring) is value-exact. Most stages match; only some are mis-sized — two
different width computations for the same boundary. Depth only correlates
because more boundaries mean more chances to hit a mis-sized one. Verilator
under `-Wno-fatal` truncates silently; yosys warns.

**Fix suggestion:** derive the top's inter-stage wire widths from the port
declarations of the emitted stage modules (single source of truth), or
assert equality at emit time.
