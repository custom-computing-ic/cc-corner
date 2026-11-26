# bench/lut_digits — the THIRD oracle: LUT activations (tanh, sigmoid, softmax)

A third deliberately tiny **trained HGQ2 net**, built to be the reference
("oracle") model for the three **table-lookup ops** now being added to
Graphite's import path:

| new op | where | what Graphite must reproduce |
|--------|-------|------------------------------|
| **`lut` (tanh)** | `act1` | rank-4 elementwise table: `y = oq(tanh(iq(x)))`, per-channel iq ⇒ one table per distinct input format |
| **`lut` (sigmoid)** | `act2` | rank-2 elementwise table, per-tensor iq ⇒ a single table |
| **`softmax`** | `sm` | HGQ's stable quantized softmax: two internal tables (exp, inv) + an exact sum that may WRAP |

`bench/cnn_digits` (conv `valid` / maxpool / flatten / dense) and
`bench/cnn_ops` (same-pad / avgpool / leakyrelu) are the first two oracles.
This one is deliberately their sibling — **same dataset, same 80/20 split
indices used verbatim, same seeds (42), same quantizer-granularity
discipline** — so the accuracies are directly comparable and the only new
variables are the three table ops. Its job is not accuracy: it is to be a
*real* trained fixed-point net whose exact bit-level function Graphite must
reproduce.

## Model

sklearn `load_digits` — 1797 8×8 grayscale digit images, pixels 0..16 scaled
to `[0, 1]`, 10 classes. **The dataset is reused, not re-dumped**:
`bench/cnn_digits/data/digits.npz`, keys `x`, `y`, `idx_train`, `idx_test`.
There is no `data/` or `scripts/` directory here on purpose.

| # | layer | type | output |
|---|-------|------|--------|
| 0 | `digit` | `InputLayer` | (8, 8, 1) |
| 1 | `conv1` | `QConv2D(4, 3×3, stride 1, valid, activation=None, bias)` | (6, 6, 4) |
| 2 | `act1`  | `QUnaryFunctionLUT('tanh', iq per channel, allow_heterogeneous_table=False)` | (6, 6, 4) |
| 3 | `pool`  | `QMaxPool2D(2×2, stride 2, valid)` | (3, 3, 4) |
| 4 | `flat`  | `keras.layers.Flatten` | (36,) |
| 5 | `fc`    | `QDense(8, bias)` | (8,) |
| 6 | `act2`  | `QUnaryFunctionLUT('sigmoid', iq per tensor, allow_heterogeneous_table=False)` | (8,) |
| 7 | `head`  | `QDense(10, bias)` | (10,) |
| 8 | `sm`    | `QSoftmax()` — **all defaults**: stable=True, allow_heterogeneous_table=False, input_scaler=1.0, enable_iq=False, axis=-1 | (10,) |

1976 total params. **Training route A** (the primary route): the model was
trained **with the QSoftmax included**, Adam 1e-3,
`SparseCategoricalCrossentropy(from_logits=False)` — the model ends in
softmax. HGQ's quantized softmax rows do NOT sum to 1 (that is faithful
fixed-point behaviour, not a bug); keras clips predictions inside the loss so
log(0) cannot blow up, and the accuracy target was met, so the fallback route
B (train a logits-head twin, then append + calibrate the QSoftmax) was **not
needed**. Batch 64, 100 epochs,
`EarlyStopping(val_accuracy, patience=25, restore_best_weights=True)` —
patience never fired, best epoch **99** restored at epoch 100. HGQ2's EBOPs
pressure is on (`beta0=1e-5`), ramped by `BetaScheduler(PieceWiseSchedule(
[(0, 0, linear), (10, 1e-6, log), (45, 2e-5, constant)]))`.

| metric | value |
|--------|-------|
| training route | **A — softmax-trained** (from_logits=False; no fallback) |
| train accuracy | **0.8866** |
| test accuracy | **0.8778** (target was ≥ 0.85) |
| epochs run | 100 (best epoch 99 restored) |
| EBOPs at the saved checkpoint | 35566 |
| Alkaid predicted LUTs / latency | 17792.2 / (56.07, 56.07) |
| lookup tables in the compiled comb | 10 |

For reference on the identical split: `cnn_digits` 0.9417, `cnn_ops` 0.9167.
The drop is expected — the 8-unit sigmoid bottleneck and the quantized softmax
head are architecturally harsher than the two-conv siblings, and this bench
exists to exercise the table ops, not to win accuracy.

### Why `allow_heterogeneous_table=False` on both LUT layers

The HGQ default (True) lets the output-table quantizer be **per element** — a
different table per tensor position. Graphite cannot express that. With False
the oq is forced per-tensor: **one (k, i, f) triple**, so a layer needs only
one table per distinct *input* format (per-channel iq ⇒ ≤ 4 tables for
`act1`). QSoftmax's own default is already False. Verified in check (b), and
the per-tensor-ness of all six table-side quantizers is asserted at extraction
time — the extractor refuses to dump a heterogeneous table.

## Quantizer granularity — the load-bearing design choice

Same rule as the siblings: Graphite folds over lanes, so the **activation**
quantizers crossing each layer boundary must be lane-uniform. HGQ2 quantizes
layer INPUTS, so the constraint goes on each **consumer's** `iq_conf`:

| layer | `iq_conf` | granularity | raw kif shape | dumped `__iqkif0` | broadcastable from |
|-------|-----------|-------------|---------------|-------------------|--------------------|
| `conv1` | default | per element | (1, 8, 8, 1) | (3, 8, 8, 1) | (1, 8, 8, 1) |
| `act1`  | `heterogeneous_axis=(3,)` | per channel | (1, 1, 1, 4) | (3, 6, 6, 4) | (1, 1, 1, 4) |
| `pool`  | `heterogeneous_axis=(3,)` | per channel | (1, 1, 1, 4) | (3, 6, 6, 4) | (1, 1, 1, 4) |
| `flat`  | — (`Flatten` has no quantizer) | — | — | absent | — |
| `fc`    | `heterogeneous_axis=()` | per **tensor** | (1, 1) | (3, 36) | (1, 1) |
| `act2`  | `heterogeneous_axis=()` | per **tensor** | (1, 1) | (3, 8) | (1, 1) |
| `head`  | `heterogeneous_axis=()` | per **tensor** | (1, 1) | (3, 8) | (1, 1) |
| `sm`    | — (QSoftmax default `enable_iq=False`) | — | — | absent | — |

Learned widths at the saved checkpoint:

| quantizer | k | i | f | modes |
|-----------|---|---|---|-------|
| `conv1` iq | 1 | −5 … 1 | 3 … 5 | RND/WRAP |
| `act1` iq | 1 | 2 … 3 | 5 … 6 | RND/WRAP |
| `act1` **oq** | 1 | 2 | 5 | RND/**SAT_SYM** |
| `pool` iq | 1 | 1 | 4 | RND/WRAP |
| `fc` iq | 1 | 1 | 3 | RND/WRAP |
| `act2` iq | 1 | 4 | 5 | RND/WRAP |
| `act2` **oq** | 1 | 2 | 6 | RND/**SAT_SYM** |
| `head` iq | 1 | 1 | 3 | RND/WRAP |
| `sm` exp_table iq | 1 | 3 | 5 | RND/WRAP |
| `sm` exp_table oq | **0** | 1 | 6 | **RND_CONV/SAT** |
| `sm` inv_table iq | 1 | 3 | 4 | RND/WRAP |
| `sm` inv_table oq | **0** | 2 | 3 | **RND_CONV/SAT** |

All modes are **dumped, not assumed** (`iq_round`/`iq_overflow`/`oq_round`/
`oq_overflow` per node). The softmax table oqs are RND_CONV/SAT with k=0 by
HGQ construction (hls4ml-compatible table format); the LUT oqs are the HGQ
'table' default RND/SAT_SYM.

## Extraction dump contract — cnn_ops' format, EXTENDED

`graph/graph.json`:
`{"model": "lut_digits.keras", "input_shape": [8, 8, 1], "nodes": [...]}`.
Existing op strings unchanged (`input`/`conv`/`maxpool`/`flatten`/`dense`,
each quantized consumer with its `iq_kif` maxima + `__iqkif0` array). New ops:

- **lut** — `fn` (`"tanh"`/`"sigmoid"`), the usual `iq_kif` + `<name>__iqkif0`
  (its iq IS the consumer-edge quantizer, same as every other layer), plus
  `iq_round`, `iq_overflow`, `oq_kif` `[k, i, f]` (a **single per-tensor
  triple**, asserted), `oq_round`, `oq_overflow`. The extractor STOPS if
  enable_iq/enable_oq are not both True or if any quantizer carries a
  scaler/affine (all asserted None here — Graphite doesn't support them).
- **softmax** — NO `iq_kif` (enable_iq False). `axes` (**batch-INCLUSIVE**
  indices exactly as `QSoftmax.build` normalised them — `[1]` for the
  (batch, 10) input; dumped as-is, do not re-normalise against the batchless
  shape), `stable` (asserted True), `input_scaler` (dumped; asserted 1.0 for
  v1), `epsilon` = `keras.src.backend.epsilon()` = 1e-07, and the four
  sub-quantizers `exp_iq_*`, `exp_oq_*`, `inv_iq_*`, `inv_oq_*` (kif single
  triples + round/overflow modes each).

`graph/kernels.npz` (same conventions as cnn_ops; conv kernels pre-flattened
`(kh·kw·Cin, Cout)`, window order `(ki·kw + kj)·Cin + c`):

| key | shape | note |
|-----|-------|------|
| `conv1` / `conv1__bias` | (9, 4) / (4,) | quantised `qkernel`/`qbias` |
| `conv1__iqkif0` | (3, 8, 8, 1) int32 | per-element (k, i, f) on axis 0 |
| `act1__iqkif0` | (3, 6, 6, 4) int32 | constant over H, W (per channel) |
| `pool__iqkif0` | (3, 6, 6, 4) int32 | constant over H, W |
| `fc` / `fc__bias` | (36, 8) / (8,) | |
| `fc__iqkif0` | (3, 36) int32 | constant (per tensor) |
| `act2__iqkif0` | (3, 8) int32 | constant (per tensor) |
| `head` / `head__bias` | (8, 10) / (10,) | |
| `head__iqkif0` | (3, 8) int32 | constant (per tensor) |

`sm` contributes **no** npz entry — it has no iq, and its whole
quantisation behaviour is the 12 scalars in its graph.json node.

### The softmax dataflow the dump encodes (stable mode)

```
t   = max(x, axes, keepdims) - x          # exact, on the producer's raw values
t_q = Q(t;  exp_iq kif, RND/WRAP)
e   = Q(exp(-t_q * input_scaler); exp_oq kif, RND_CONV/SAT)     # exp table
s   = sum(e, axes, keepdims)              # exact sum
s_q = Q(s;  inv_iq kif, RND/WRAP)         # WRAP: the sum may genuinely wrap
d   = Q(1 / (s_q + epsilon); inv_oq kif, RND_CONV/SAT)          # inv table
y   = e * d                               # NO further quantization
```

## Validation — `out/trace_check.json`

Inputs: 32 quantizer-grid samples (seed 314; every pixel on its own learned
input grid, making `conv1`'s iq a no-op) plus 16 real test digits as a
control.

| check | what | result |
|-------|------|--------|
| **(a)** | Alkaid `trace_model` + `trace` → `CombLogic` python interpreter vs `model.predict` | max abs err **0.0** on grid inputs, **0.0** on test digits |
| **(b)** | kif granularity: `act1` bcast from (1,1,1,4); `act2`/`fc`/`head` per-tensor; both lut oq single triples; softmax's four sub-kif single triples; dump == live model | **pass** |
| **(c)** | independent numpy replay of `graph.json` + `kernels.npz` vs `model.predict` | max abs err **0.0** on grid inputs, **0.0** on test digits |
| **(d)** | TABLE IDENTITY: rebuild every LookupTable Alkaid builds, from dumped scalars only, diff `float_table` entry-for-entry | **10/10 tables, max diff 0.0 each; all 10 comb tables matched** |

**(c) needs no rounding-mode caveat.** Every quantizer is replayed through
`quantizers.fixed_point.fixed_point_ops_np.get_fixed_quantizer_np` (the
`quantizers` package's own numpy reference, NOT hand-rolled) with the DUMPED
round/overflow modes plus HGQ's inference guard (`k+i+f<=0 → 0`). Note the
float-precision asymmetry that did NOT bite: keras evaluates tanh/sigmoid/exp
in float32, the replay in float64 — every table entry still rounded to the
same grid point, so agreement is exact, not approximate.

### (d) Table identity — the contract Graphite will rely on

For every LookupTable Alkaid builds (captured by instrumenting `make_table` +
the hgq plugin's `mirror_quantizer`; pure recording, nothing modified), the
table was REBUILT independently from the dumped scalars and diffed
entry-for-entry:

- **domain** = the post-iq exact interval of the producer variable, via
  Alkaid's quantize interval arithmetic (ported from `FVariable.quantize` /
  `_wrap`): for RND+WRAP with `f < f_old`, `v' = v + 2^(-f-1)`, `step = 2^-f`,
  `lo = floor(v'.low/step)·step`, `hi = floor(v'.high/step)·step`; if either
  bound leaves `[-k·2^i, 2^i - step]`, snap BOTH to that full range;
  `n = round((hi-lo)/step) + 1`; `grid = linspace(lo, hi, n)`.
- **values** = `get_fixed_quantizer_np(oq_round, oq_overflow)(fn(grid), k, i, f)`
  with `fn` ∈ {tanh, sigmoid, exp(-x·input_scaler), 1/(x+epsilon)}.

| table | domain (lo, hi, step) | n | max diff |
|-------|----------------------|---|----------|
| `act1[0]` (tanh) | −4, 3.96875, 2⁻⁵ | 256 | **0.0** |
| `act1[1]` (tanh) | −8, 7.96875, 2⁻⁵ | 512 | **0.0** |
| `act1[2]` (tanh) | −4, 3.984375, 2⁻⁶ | 512 | **0.0** |
| `act2[0]` (sigmoid) | −16, 15.96875, 2⁻⁵ | 1024 | **0.0** |
| `sm_exp[0]` | −8, 7.96875, 2⁻⁵ | 512 | **0.0** |
| `sm_exp[1]` | −5.40625, 6.9375, 2⁻⁵ | 396 | **0.0** |
| `sm_exp[2]` | −6.125, 6.65625, 2⁻⁵ | 410 | **0.0** |
| `sm_exp[3]` | −6.53125, 7.625, 2⁻⁵ | 454 | **0.0** |
| `sm_exp[4]` | −6.40625, 7.9375, 2⁻⁵ | 460 | **0.0** |
| `sm_inv[0]` | −8, 7.9375, 2⁻⁴ | 256 | **0.0** |

Two structurally different domain kinds are exercised: the act1/act2/inv
domains **snapped to the full iq range** (the producer interval exceeded it),
while four of the five exp-table domains kept their **rounded producer
bounds** (narrower than the range) — both branches of the interval arithmetic
are confirmed against Alkaid's own `make_table` inputs, domains AND values.
144 act1 elements dedup to 3 tables (4 channels, two sharing a format), 8
act2 elements to 1, 10 exp elements to 5, 1 inv element to 1 — 10 tables
total, and all 10 survive into the compiled comb (none were constant or
2-entry, which Alkaid folds away).

### hgq-plugin bug found: QSoftmax replay breaks after a Flatten

`hgq/_alkaid_keras_plugin/activation.py::_QSoftmax.call` (hgq 0.1.9 /
alkaid 0.7.1) raises on this model:

```
IndexError: tuple index out of range        # np.amax(inputs, axis=op.axes)
```

`QSoftmax.build` normalises `axes` to BATCH-INCLUSIVE indices ((1,) here) and
the plugin applies them directly, assuming — its own comment says so — that
Alkaid preserves the batch dim as size 1. Alkaid does, **until the first
Flatten**: alkaid's `ReplayReshape` implements Flatten as `inputs.ravel()`,
which folds the leading size-1 batch axis into the flattened vector
((1, 3, 3, 4) → (36,), not (1, 36)). Measured per-layer traced shapes:
conv1 (1,6,6,4) → act1 (1,6,6,4) → pool (1,3,3,4) → **flat (36,)** →
fc (8,) → act2 (8,) → head (10,) → sm raises, since axes=(1,) is out of range
on a rank-1 array. A QSoftmax not preceded by Flatten works as shipped; the
elementwise `_QFunctionLUT` handler is rank-agnostic and unaffected.

`trace_check.py` works around it **without modifying any alkaid/hgq file**:
`_install_qsoftmax_rank_fix()` re-registers a corrected handler (last
registration wins in Alkaid's `HandlerRegMeta` registry) that shifts the axes
down by one exactly when the traced array's rank shows the batch axis is
gone. With that, check (a) is exactly 0.0. **This should be reported upstream
alongside the LeakyReLU rank bug found in `bench/cnn_ops`.**

## Regeneration

One interpreter only — the dataset is inherited from `cnn_digits`, so no
sklearn is needed here.

```bash
cd /Users/Aru/Desktop/graphite

# 1. train -> models/lut_digits.keras   (alkaid venv: hgq 0.1.9, keras 3.14.1, tf 2.21 CPU, alkaid 0.7.1)
~/.venvs/alkaid/bin/python bench/lut_digits/train_lut.py

# 2. extract -> graph/graph.json + graph/kernels.npz   (alkaid venv)
~/.venvs/alkaid/bin/python bench/lut_digits/extract_graph.py \
    bench/lut_digits/models/lut_digits.keras bench/lut_digits/graph

# 3. validate (a)(b)(c)(d) -> out/trace_check.json   (alkaid venv)
~/.venvs/alkaid/bin/python bench/lut_digits/trace_check.py
```

If `bench/cnn_digits/data/digits.npz` is ever missing, regenerate it there
(the anaconda base python, which has sklearn):
`/Users/Aru/anaconda3/bin/python3 bench/cnn_digits/scripts/dump_digits.py`.

## Files

```
train_lut.py             training (route A/B logic)              [ALKAID VENV]
extract_graph.py         extraction (lut + softmax contract)     [ALKAID VENV]
trace_check.py           validation (a)(b)(c) + table identity (d)  [ALKAID VENV]
models/lut_digits.keras  trained checkpoint, quantisers primed
graph/graph.json         topology + iq_kif + lut/softmax scalars
graph/kernels.npz        quantised kernels/biases + per-element edge quantizers
out/train_result.json    accuracies, route, epochs, EBOPs, table kifs
out/trace_check.json     validation results + per-table identity data
```

No `data/`, no `scripts/` — the dataset lives in `bench/cnn_digits/data/`.

> Quantisers are primed with a forward pass on a real training batch
> immediately before `model.save` — an unprimed HGQ2 model has unbuilt
> bitwidth weights and extraction then reads garbage widths.
