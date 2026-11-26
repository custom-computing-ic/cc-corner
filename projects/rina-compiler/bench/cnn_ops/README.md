# bench/cnn_ops — the SECOND CNN oracle: same-padding, avgpool, LeakyReLU

A second deliberately tiny **trained HGQ2 conv net**, built to be the reference
("oracle") model for the three ops now being added to Graphite's CNN import
path:

| new op | where | why this shape |
|--------|-------|----------------|
| **Conv2D `padding='same'`** | `conv1` | forces Graphite's im2col to reproduce Keras' *asymmetric* zero-pad split |
| **AveragePooling2D** | `pool` | 2×2 ⇒ divisor **4 = 2²**, so the mean is an exact right shift, which is how Graphite expresses it |
| **LeakyReLU** | `act1` | slope **0.25 = 2⁻²**, again a power of two, so the negative branch is an exact shift |

`bench/cnn_digits` is the first oracle (conv `valid` / maxpool / flatten /
dense). This one is deliberately its sibling — **same dataset, same 80/20
split indices used verbatim, same seeds (42), same quantizer-granularity
discipline** — so the two accuracies are directly comparable and the only new
variables are the three ops. Its job is not accuracy: it is to be a *real*
trained fixed-point CNN whose exact bit-level function Graphite must reproduce.

## Model

sklearn `load_digits` — 1797 8×8 grayscale digit images, pixels 0..16 scaled to
`[0, 1]`, 10 classes. **The dataset is reused, not re-dumped**:
`bench/cnn_digits/data/digits.npz`, keys `x`, `y`, `idx_train`, `idx_test`.
There is no `data/` or `scripts/` directory here on purpose.

| # | layer | type | output |
|---|-------|------|--------|
| 0 | `digit` | `InputLayer` | (8, 8, 1) |
| 1 | `conv1` | `QConv2D(4, 3×3, stride 1, **same**, activation=None, bias)` | (8, 8, 4) |
| 2 | `act1`  | `keras.layers.LeakyReLU(negative_slope=0.25)` | (8, 8, 4) |
| 3 | `pool`  | `QAveragePooling2D(2×2, stride 2, valid)` | (4, 4, 4) |
| 4 | `conv2` | `QConv2D(8, 3×3, stride 1, valid, relu, bias)` | (2, 2, 8) |
| 5 | `flat`  | `keras.layers.Flatten` | (32,) |
| 6 | `head`  | `QDense(10, bias)` | (10,) logits |

2898 total params (2049 trainable). Adam 1e-3,
`SparseCategoricalCrossentropy(from_logits=True)`, batch 64, 100 epochs,
`EarlyStopping(val_accuracy, patience=25, restore_best_weights=True)` —
patience never fired, best epoch **86** was restored at epoch 100.
HGQ2's EBOPs pressure is on (`global_config` `enable_ebops=True`,
`beta0=1e-5`), ramped by
`BetaScheduler(PieceWiseSchedule([(0, 0, linear), (10, 1e-6, log),
(45, 2e-5, constant)]))` so the net learns the task first and then trades bits
away — that is what makes the learned bitwidths genuinely heterogeneous.

| metric | value |
|--------|-------|
| train accuracy | **0.9576** |
| test accuracy | **0.9167** (target was ≥ 0.88) |
| epochs run | 100 (best epoch 86 restored) |
| EBOPs at the saved checkpoint | 115947 |
| Alkaid predicted LUTs / latency | 37228.7 / (33.01, 34.54) |

For reference, `bench/cnn_digits` on the identical split reaches test 0.9417 /
train 0.9513 at 24661 LUTs.

### Which LeakyReLU class

**`keras.layers.LeakyReLU(negative_slope=0.25)`** — a plain Keras layer.
hgq 0.1.9 ships **no Q-LeakyReLU**: `hgq.layers` offers only
`QUnaryFunctionLUT` / `QAffinedUnaryFunctionLUT`, which would turn the
activation into a *table lookup* — a different op from the shift-and-select
Graphite is adding. Plain Keras layers mix fine with HGQ ones (`cnn_digits`
already uses plain `Flatten`). Consequence: `act1` takes **no `iq_conf`** and
carries **no quantizer**, so the rounding on `conv1`'s output is imposed by the
next quantised consumer, `pool` — see the table below.

`hgq.layers.QAveragePooling2D` **does** exist and is used (`QAvgPool2D` is an
alias for the same class; the real `__name__` is `QAveragePooling2D`).

## Quantizer granularity — the load-bearing design choice

Graphite folds this net over lanes, which requires the **activation**
quantizers crossing each layer boundary to be **lane-uniform** (spatially
uniform, per channel). HGQ2 quantizes layer **inputs** and `oq` is disabled by
default (`global_config['enable_oq'] == False`), so the constraint goes on each
**consumer's** `iq_conf`, not on the producer:

| layer | `iq_conf` | granularity | raw kif shape | dumped `__iqkif0` | broadcastable from |
|-------|-----------|-------------|---------------|-------------------|--------------------|
| `conv1` | default | per element | (1, 8, 8, 1) | (3, 8, 8, 1) | (1, 8, 8, 1) |
| `act1`  | — (plain keras `LeakyReLU`, no quantizer) | — | — | absent | — |
| `pool`  | `QuantizerConfig('kif', 'datalane', heterogeneous_axis=(3,))` | per channel | (1, 1, 1, 4) | (3, 8, 8, 4) | (1, 1, 1, 4) |
| `conv2` | `QuantizerConfig('kif', 'datalane', heterogeneous_axis=(3,))` | per channel | (1, 1, 1, 4) | (3, 4, 4, 4) | (1, 1, 1, 4) |
| `flat`  | — (`Flatten` has no quantizer) | — | — | absent | — |
| `head`  | `QuantizerConfig('kif', 'datalane', heterogeneous_axis=())` | per **tensor** | (1, 1) | (3, 32) | (1, 1) |

- `conv1`'s input quantizer stays per-element by convention — the input grid is
  host-side.
- `act1` cannot take `iq_conf`. **`pool`'s per-channel iq is therefore the
  quantizer that keeps `conv1`'s (8, 8, 4) output lane-uniform.** Verified in
  check (b): the dumped `pool__iqkif0` is (3, 8, 8, 4) but constant over H and
  W, i.e. broadcastable from (1, 1, 1, 4).
- `head` **must** be per-tensor. The HGQ default (`homogeneous_axis=(0,)`, i.e.
  per-element over everything but batch) would give a per-element kif over the
  flattened 32 values — a spatially non-uniform requantisation of `conv2`'s
  output that silently destroys `conv2`'s foldability.
- Kernel/bias quantizer configs are left at their defaults. Per-element
  **weight** quantizers are fine: weights are baked constants.

Learned widths at the saved checkpoint (heterogeneous, as intended):

| layer | k | i range | f range |
|-------|---|---------|---------|
| `conv1` | 1 | −5 … 1 | 4 … 5 |
| `pool`  | 1 | 2 … 3 | 4 |
| `conv2` | 1 | 2 … 3 | 4 |
| `head`  | 1 | 4 | 4 |

`conv1`'s `i = −5` elements are border pixels the regularizer pruned to
(near-)zero width — exactly the heterogeneity the dump has to carry.

## Extraction dump contract — cnn_digits' format, EXTENDED

`graph/graph.json`:
`{"model": "cnn_ops.keras", "input_shape": [8, 8, 1], "nodes": [...]}`.
Each node carries `name`, `class`, `inbound`, `out_shape` (batch axis dropped),
`op`, plus:

- **conv** — `in` = `kh*kw*Cin` (the **window volume**: 9 for `conv1`,
  36 for `conv2`), `out` = `Cout`, `kernel_size`, `strides`,
  `padding` (**now `"valid"` or `"same"`**), `in_spatial` = this layer's
  *input* `[H, W, Cin]`, `relu`
- **avgpool** *(new)* — `pool_size` `[ph, pw]`, `strides`, `padding`
  (`"valid"` only), `in_spatial` `[H, W, C]`, and **`count` = `ph*pw`**, the
  exact divisor Keras/Alkaid use
- **leakyrelu** *(new)* — `alpha`, the negative slope. No `iq_kif` key
- **maxpool** — `pool_size`, `strides`, `padding`, `in_spatial` (unchanged;
  kept in the extractor for format parity, unused by this model)
- **flatten** — nothing
- **dense** — `in`, `out`, `relu`
- every layer with a learned input quantizer — `iq_kif` `[k, i, f]` elementwise
  maxima (`act1` and `flat` have none, so the key is absent there)

Why `avgpool` refuses `'same'`: with `'same'` Keras counts only the **in-bounds**
taps, so the divisor is per-window rather than a single constant, and `count`
would be a lie. The extractor raises rather than emit it.

`graph/kernels.npz`:

| key | shape | note |
|-----|-------|------|
| `conv1` | (9, 4) | conv kernel **pre-flattened** to (K, N) = (kh·kw·Cin, Cout) |
| `conv1__bias` | (4,) | quantised `qbias` |
| `conv1__iqkif0` | (3, 8, 8, 1) int32 | per-element (k, i, f) on axis 0 |
| `pool__iqkif0` | (3, 8, 8, 4) int32 | constant over H, W |
| `conv2` | (36, 8) | |
| `conv2__bias` | (8,) | |
| `conv2__iqkif0` | (3, 4, 4, 4) int32 | constant over H, W |
| `head` | (32, 10) | dense kernel as-is |
| `head__bias` | (10,) | |
| `head__iqkif0` | (3, 32) int32 | constant over all 32 |

Kernels are the **quantised** `l.qkernel` / `l.qbias` as float32. `act1` and
`flat` contribute nothing.

### Conv window order (the part a consumer can silently get wrong)

Keras stores the conv kernel as `(kh, kw, Cin, Cout)`. The extractor does a
plain `np.reshape` to `(kh*kw*Cin, Cout)` — **no transpose** — a row-major
flatten of the first three axes:

```
row = (ki * kw + kj) * Cin + c        # kernel position OUTERMOST, channel INNERMOST
```

Any im2col on the consumer side must build its window vector in exactly that
order, and for `'same'` it must apply the asymmetric pad split **before**
extracting windows. Pre-flattening is what lets
`ir/graph_import.py::dense_qint` treat a conv as a dense layer with fan-in
`nd["in"] = kh*kw*Cin`.

## Validation — `out/trace_check.json`

Inputs are drawn so every pixel sits on its **own** learned input quant grid
within its own range, making `conv1`'s input quantizer a no-op and removing it
as a confound — the rule from `preservation/harness.py::idempotent_samples`,
generalised to arbitrary input rank. 32 grid samples (seed 314) plus a 32-image
real-test-digit control.

| check | what | result |
|-------|------|--------|
| **(a)** | Alkaid `trace_model` + `trace` → `CombLogic` python interpreter vs `model.predict` | max abs err **0.0** on grid inputs, **0.0** on test digits |
| **(b)** | kif granularity: `pool`/`conv2` broadcastable from (1,1,1,4), `head` per-tensor, `act1` + `flat` carry no quantizer | **pass** |
| **(c)** | independent numpy replay of `graph.json` + `kernels.npz` vs `model.predict` | max abs err **0.0** on grid inputs, **0.0** on test digits |

**(c) needs no rounding-mode caveat.** HGQ's inference-time datalane quantizer
is reproduced bit-for-bit by

```
i  <- max(i, -f)                                    # FixedPointQuantizer.__call__
xq <- floor(x * 2^f + 0.5) / 2^f                    # RND: round-half-toward-+inf
xq <- (xq + k·2^(i+k-1)) mod 2^(i+k) - k·2^(i+k-1)  # WRAP
xq <- 0 where k + i + f <= 0                        # inference guard, fully pruned elements
```

and the two new scalings are **exact**: the avgpool divisor is 4 = 2² and the
LeakyReLU slope is 0.25 = 2⁻². Weights need no re-quantisation because
`qkernel`/`qbias` are already on their grid. There is **no** divergence to
report: agreement is exact, not approximate.

### (d) Measured op semantics — the three facts Graphite's lowering depends on

Each was determined **empirically** (searched / compared numerically against
the real Keras layer), not read off the formula. Full data in
`out/trace_check.json` keys `d1_same_padding_offsets`, `d2_avgpool_divisor`,
`d3_leakyrelu_semantics`.

**d1 — `conv1`'s `'same'` pad offsets.** Method: quantise the grid inputs with
`conv1__iqkif0`, then for **every** candidate split of the observed
`pad_total` run a numpy conv and keep the ones that match Keras' `conv1` output
with max abs err exactly 0.0.

| axis | in | k | stride | out | pad_total | **measured (before, after)** |
|------|----|---|--------|-----|-----------|------------------------------|
| H | 8 | 3 | 1 | 8 | 2 | **(1, 1)** |
| W | 8 | 3 | 1 | 8 | 2 | **(1, 1)** |

Unique match out of 9 candidates. `pad_total` is **even** here, so `conv1`
alone cannot reveal the *direction* of an odd split. Three supplementary probes
with `pad_total = 1` (integer kernels and integer inputs, so Keras' float
accumulation is exact and the `== 0.0` test really tests the split) each give a
unique match:

| probe | out | pad_total | measured (before, after) |
|-------|-----|-----------|--------------------------|
| `Conv2D k=2 stride=1 in=8 same` | 8 | 1 | (0, 1) |
| `Conv2D k=3 stride=2 in=8 same` | 4 | 1 | (0, 1) |
| `Conv2D k=2 stride=2 in=7 same` | 4 | 1 | (0, 1) |

⇒ **measured split rule: `out = ceil(in/stride)`,
`pad_total = max(0, (out-1)*stride + k - in)`,
`pad_before = pad_total // 2`, `pad_after = pad_total - pad_before` — the extra
tap goes AFTER.**

**d2 — does AveragePooling2D `'valid'` divide by exactly `ph*pw`?** **Yes.**
Method: take the pool's own quantised input (`act1` output through
`pool__iqkif0`), hand-sum each 2×2 window, and sweep candidate divisors against
Keras' `pool` output.

| divisor | 1 | 2 | 3 | **4** | 5 | 8 | 9 | 16 |
|---------|---|---|---|-------|---|---|---|----|
| max abs err | 12.89 | 4.30 | 1.43 | **0.0** | 0.859 | 2.15 | 2.39 | 3.22 |

4 = `ph*pw` is the **only** exact divisor. One hand-computed window, verbatim:
taps `[0.0, 0.4375, 0.0, -0.3125]`, sum `0.125`, `sum/4 = 0.03125`, Keras
`pool` output `0.03125` — equal. 4 is a power of two, so Graphite's
power-of-two-scale expression of the mean is exact.

**d3 — is the LeakyReLU exactly `x > 0 ? x : alpha*x` at alpha = 0.25,
including at x = 0?** **Yes.** Method: a standalone
`LeakyReLU(negative_slope=0.25)` on a hand-built probe containing `±4`, `±1.5`,
`±0.25`, `±2⁻¹⁰`, `+0.0` **and** `−0.0`; plus the in-model `act1` output vs the
formula applied to `conv1`'s output (3579 negative and 11 exactly-zero taps
across the 32 grid samples, so both branches and the boundary are genuinely
exercised).

| formula | max abs err vs Keras (probe) | in-model |
|---------|------------------------------|----------|
| `np.where(x > 0, x, 0.25*x)` | **0.0** | **0.0** |
| `np.where(x >= 0, x, 0.25*x)` | **0.0** | — |

Both `>` and `>=` match bit-exactly: at `x = 0` the branches agree in value
because `alpha * 0 == 0`. The **only** trace of which branch Keras takes is the
IEEE sign of zero — Keras returns `-0.0` for the `x = -0.0` input, i.e. it does
take the `alpha*x` branch at negative zero — and signed zero does not exist in
fixed point. So **Graphite may implement either comparison**; the choice is
unobservable.

### Alkaid bug found: LeakyReLU replay is broken for rank > 2

`alkaid/converter/builtin/keras/layers/activation.py::ReplayReLU.call`
(alkaid 0.7.1) raises on this model:

```
ValueError: shape mismatch ... Mismatch is between arg 0 with shape (256,)
            and arg 1 with shape (1, 1, 8, 8, 4)
```

In the `threshold == 0 and negative_slope != 0` branch it builds
`z_cond = inputs.ravel()` (rank 1) and `neg_part = (inputs[None] - th) * neg`
(a spurious leading axis), then `np.where`s them against `pos_part = inputs`.
The three shapes only co-broadcast when `inputs` is rank ≤ 2. Measured: a
rank-2 probe (`QDense → LeakyReLU(0.25) → QDense`) traces and matches Keras
with max abs err 0.0; the rank-4 model raises. The bug hits
`keras.layers.LeakyReLU`, `ReLU(negative_slope != 0)` and `PReLU` equally;
plain `ReLU` is unaffected (it short-circuits to `alkaid.trace.ops.relu`).

`trace_check.py` works around it **without modifying any alkaid file**: Alkaid's
handler registry (`HandlerRegMeta` → `_registry`) is keyed on the exact layer
class and last registration wins, so the script registers
`_FixedReplayLeakyReLU` — the same expression without the `ravel()`/`[None]`:
`np.where(inputs < 0, inputs * negative_slope, inputs)`. With that, check (a)
is exactly 0.0. **This should be reported upstream to Alkaid.**

## Regeneration

One interpreter only — the dataset is inherited from `cnn_digits`, so no
sklearn is needed here and **nothing touches the network**.

```bash
cd /Users/Aru/Desktop/graphite

# 1. train -> models/cnn_ops.keras   (alkaid venv: hgq 0.1.9, keras 3.14.1, tf 2.21 CPU, alkaid 0.7.1)
~/.venvs/alkaid/bin/python bench/cnn_ops/train_cnn_ops.py

# 2. extract -> graph/graph.json + graph/kernels.npz   (alkaid venv)
~/.venvs/alkaid/bin/python bench/cnn_ops/extract_graph.py \
    bench/cnn_ops/models/cnn_ops.keras bench/cnn_ops/graph

# 3. validate (a)(b)(c) + measure (d) -> out/trace_check.json   (alkaid venv)
~/.venvs/alkaid/bin/python bench/cnn_ops/trace_check.py
```

If `bench/cnn_digits/data/digits.npz` is ever missing, regenerate it there (the
anaconda base python, which has sklearn):
`/Users/Aru/anaconda3/bin/python3 bench/cnn_digits/scripts/dump_digits.py`.

Graphite-side smoke check (the **heterograph** conda env, since
`ir/graph_import.py` imports `heterograph` and cannot load a `.keras`):

```bash
/Users/Aru/anaconda3/envs/heterograph/bin/python -c "
from ir.graph_import import load_graph, build_nn_ir_from_graph
spec, kern = load_graph('bench/cnn_ops/graph')
for prof in ('proxy', 'learned'):
    g, _ = build_nn_ir_from_graph(spec, kern, qint_profile=prof)
    print(prof, len(list(g.vertices)), 'vertices')"
```

Both profiles already build a 9-vertex NN-IR from this dump:
`Input → Conv2D(same) → LeakyReLU → AvgPool2D → Conv2D → ReLU → Flatten →
Dense → Output`.

> ⚠️ **Observation for the importer, not a defect of this bench.** In the
> `learned` profile the `LeakyReLU` vertex gets `qint = (signed, int 8, frac 8)`
> — the `own_iq` fallback in `ir/graph_import.py`, because `act1` has no
> `iq_kif` (plain Keras layer, no quantizer). Its producer `conv1` declares
> `int 8, frac 17`, so the vertex as sized narrows the accumulator by 9
> fractional bits while `alpha = 2⁻²` wants 2 more. The exact output format of
> a format-preserving LeakyReLU whose producer is a wide accumulator is the
> producer's format shifted by `log2(alpha)`; the (1, 8, 8) default is a guess.
> Worth deciding deliberately when the LeakyReLU lowering lands.

## Files

```
train_cnn_ops.py         training                [ALKAID VENV]
extract_graph.py         extraction              [ALKAID VENV]
trace_check.py           validation (a)(b)(c) + measured semantics (d)  [ALKAID VENV]
models/cnn_ops.keras     trained checkpoint, quantisers primed
graph/graph.json         topology + iq_kif maxima + new-op fields
graph/kernels.npz        quantised kernels/biases + per-element edge quantizers
out/train_result.json    accuracies, epochs, EBOPs
out/trace_check.json     validation results + the three measured facts
```

No `data/`, no `scripts/` — the dataset lives in `bench/cnn_digits/data/`.

> Quantisers are primed with a forward pass on a real training batch
> immediately before `model.save` — an unprimed HGQ2 model has unbuilt bitwidth
> weights and extraction then reads garbage widths.
