# bench/cnn_digits — the CNN oracle model for Graphite's conv import path

A deliberately tiny **trained HGQ2 conv net** that serves as the reference
("oracle") model for Graphite's CNN support: `conv`, `maxpool`, `flatten`.
Its job is not accuracy — it is to be a *real* trained fixed-point CNN whose
exact bit-level function Graphite must reproduce, in the same
extraction-dump form as `bench/jedi_linear_official`.

## Model

sklearn `load_digits` — 1797 8×8 grayscale digit images, pixels 0..16 scaled
to `[0, 1]` (`x / 16`), 10 classes. Seeded stratified 80/20 split (seed 42).

| # | layer | type | output |
|---|-------|------|--------|
| 0 | `digit` | `InputLayer` | (8, 8, 1) |
| 1 | `conv1` | `QConv2D(4, 3×3, stride 1, valid, relu, bias)` | (6, 6, 4) |
| 2 | `pool`  | `QMaxPool2D(2×2, stride 2, valid)` | (3, 3, 4) |
| 3 | `conv2` | `QConv2D(8, 2×2, stride 1, valid, relu, bias)` | (2, 2, 8) |
| 4 | `flat`  | `keras.layers.Flatten` | (32,) |
| 5 | `head`  | `QDense(10, bias)` | (10,) logits |

2258 total params (1569 trainable). Adam 1e-3,
`SparseCategoricalCrossentropy(from_logits=True)`, batch 64, 100 epochs,
`EarlyStopping(val_accuracy, patience=25, restore_best_weights=True)` —
patience never fired, best epoch **85** was restored at epoch 100.
HGQ2's EBOPs pressure is on (`global_config` `enable_ebops=True`,
`beta0=1e-5`; every Q layer already does `add_loss(ebops * beta)`), ramped by
`BetaScheduler(PieceWiseSchedule([(0, 0, linear), (10, 1e-6, log),
(45, 2e-5, constant)]))` so the net learns the task first and then trades bits
away. That is what makes the learned bitwidths genuinely heterogeneous.

| metric | value |
|--------|-------|
| train accuracy | **0.9513** |
| test accuracy | **0.9417** (target was ≥ 0.90) |
| epochs run | 100 (best epoch 85 restored) |
| EBOPs at the saved checkpoint | 76316 |
| Alkaid predicted LUTs / latency | 24661.2 / (32.26, 34.24) |

## Quantizer granularity — the load-bearing design choice

Graphite folds this net over lanes, which requires the **activation**
quantizers crossing each layer boundary to be **lane-uniform**. HGQ2
quantizes layer **inputs** and `oq` is disabled by default
(`global_config['enable_oq'] == False`), so the constraint goes on each
**consumer's** `iq_conf`, not on the producer:

| layer | `iq_conf` | granularity | raw kif shape | dumped `__iqkif0` | broadcastable from |
|-------|-----------|-------------|---------------|-------------------|--------------------|
| `conv1` | default | per element | (1, 8, 8, 1) | (3, 8, 8, 1) | (1, 8, 8, 1) |
| `pool`  | `QuantizerConfig('kif', 'datalane', heterogeneous_axis=(3,))` | per channel | (1, 1, 1, 4) | (3, 6, 6, 4) | (1, 1, 1, 4) |
| `conv2` | `QuantizerConfig('kif', 'datalane', heterogeneous_axis=(3,))` | per channel | (1, 1, 1, 4) | (3, 3, 3, 4) | (1, 1, 1, 4) |
| `flat`  | — (Flatten has no quantizer) | — | — | absent | — |
| `head`  | `QuantizerConfig('kif', 'datalane', heterogeneous_axis=())` | per **tensor** | (1, 1) | (3, 32) | (1, 1) |

- `conv1`'s input quantizer stays per-element by convention — the input grid
  is host-side.
- `head` **must** be per-tensor. The HGQ default (`homogeneous_axis=(0,)`,
  i.e. per-element over everything but batch) would give a per-element kif over
  the flattened 32 values, which is a spatially non-uniform requantisation of
  `conv2`'s output and silently destroys `conv2`'s foldability.
- Kernel/bias quantizer configs are left at their defaults. Per-element
  **weight** quantizers are fine: weights are baked constants.

Learned widths at the saved checkpoint (heterogeneous, as intended):

| layer | k | i range | f range |
|-------|---|---------|---------|
| `conv1` | 1 | −5 … 1 | 4 … 5 |
| `pool`  | 1 | 2 … 3 | 5 |
| `conv2` | 1 | 2 … 3 | 4 |
| `head`  | 1 | 4 | 4 |

`conv1`'s `i = −5` elements are border pixels the regularizer pruned to
(near-)zero width — exactly the heterogeneity the dump has to carry.

## Extraction dump contract

`graph/graph.json`:
`{"model": "cnn_digits.keras", "input_shape": [8, 8, 1], "nodes": [...]}`.
Each node carries `name`, `class`, `inbound`, `out_shape` (batch axis dropped),
`op`, plus:

- **conv** — `in` = `kh*kw*Cin` (the **window volume**: 9 for `conv1`,
  16 for `conv2`), `out` = `Cout`, `kernel_size`, `strides`, `padding`,
  `in_spatial` = this layer's *input* `[H, W, Cin]`, `relu`
- **maxpool** — `pool_size`, `strides`, `padding`, `in_spatial`
- **flatten** — nothing
- **dense** — `in`, `out`, `relu`
- every layer with a learned input quantizer — `iq_kif` `[k, i, f]`
  elementwise maxima (Flatten has none, so the key is absent there)

`graph/kernels.npz`:

| key | shape | note |
|-----|-------|------|
| `conv1` | (9, 4) | conv kernel **pre-flattened** to (K, N) = (kh·kw·Cin, Cout) |
| `conv1__bias` | (4,) | quantised `qbias` |
| `conv1__iqkif0` | (3, 8, 8, 1) int32 | per-element (k, i, f) on axis 0 |
| `pool__iqkif0` | (3, 6, 6, 4) int32 | |
| `conv2` | (16, 8) | |
| `conv2__bias` | (8,) | |
| `conv2__iqkif0` | (3, 3, 3, 4) int32 | |
| `head` | (32, 10) | dense kernel as-is |
| `head__bias` | (10,) | |
| `head__iqkif0` | (3, 32) int32 | |

Kernels are the **quantised** `l.qkernel` / `l.qbias` as float32.

### Conv window order (the part a consumer can silently get wrong)

Keras stores the conv kernel as `(kh, kw, Cin, Cout)`. The extractor does a
plain `np.reshape` to `(kh*kw*Cin, Cout)` — **no transpose** — which is a
row-major flatten of the first three axes:

```
row = (ki * kw + kj) * Cin + c        # kernel position OUTERMOST, channel INNERMOST
```

Any im2col on the consumer side must build its window vector in exactly that
order. Pre-flattening is what lets `ir/graph_import.py::dense_qint` treat a
conv as a dense layer with fan-in `nd["in"] = kh*kw*Cin`.

### Why class-name dispatch, not `isinstance`

`hgq`'s `QConv2D` does **not** subclass `keras.layers.Conv2D` — its MRO goes
`QConv2D → QBaseConv → QLayerBaseSingleInput → QLayerBase → BaseConv`, so
`isinstance(l, keras.layers.Conv2D)` is `False` for every HGQ conv layer.
Alkaid sidesteps this with a plugin registry keyed on the hgq classes
themselves (`hgq/_alkaid_keras_plugin/core.py` registers
`handles = (QConv1D, QConv2D, QConv3D)`, consumed by the `HandlerRegMeta`
metaclass in `alkaid/converter/builtin/keras/layers/_base.py`).
`extract_graph.py` therefore classifies on `type(l).__name__`, the same way
`bench/jedi_linear_official/extract_graph.py` handles `QEinsumDense`.

Two related traps: `hgq.layers.QMaxPool2D` is an **alias** whose real class
name is `QMaxPooling2D` (the extractor accepts both spellings), and
`QMaxPool2D` *does* subclass `keras.layers.MaxPooling2D` — so the
`isinstance` failure is conv-specific, not uniform across HGQ.

## Validation — `out/trace_check.json`

All three checks pass. Inputs are drawn so every pixel sits on its **own**
learned input quant grid within its own range, making `conv1`'s input
quantizer a no-op and removing it as a confound — the rule from
`preservation/harness.py::idempotent_samples`, generalised here to arbitrary
input rank. 32 grid samples (seed 314) plus a 32-image real-test-digit
control.

| check | what | result |
|-------|------|--------|
| **(a)** | Alkaid `trace_model` + `trace` → `CombLogic` python interpreter vs `model.predict` | max abs err **0.0** on grid inputs, **0.0** on test digits |
| **(b)** | kif granularity: `pool`/`conv2` broadcastable from (1,1,1,4), `head` per-tensor, `flat` has no quantizer | **pass** |
| **(c)** | independent numpy replay of `graph.json` + `kernels.npz` vs `model.predict` | max abs err **0.0** on grid inputs, **0.0** on test digits |

**(c) needs no rounding-mode caveat.** HGQ's inference-time datalane
quantizer is reproduced bit-for-bit by

```
i  <- max(i, -f)                                    # FixedPointQuantizer.__call__
xq <- floor(x * 2^f + 0.5) / 2^f                    # RND: round-half-toward-+inf
xq <- (xq + k·2^(i+k-1)) mod 2^(i+k) - k·2^(i+k-1)  # WRAP
xq <- 0 where k + i + f <= 0                        # inference guard, fully pruned elements
```

(`round_mode='RND'`, `overflow_mode='WRAP'` are the `kif_datalane_default`
values in `hgq/quantizer/config.py`; the ops are in
`quantizers/fixed_point/_fixed_point_ops.py`, the `k+i+f<=0` guard in
`FixedPointQuantizerBase.call`.) Weights need no re-quantisation because
`qkernel`/`qbias` are already on their grid. There is **no** divergence to
report: agreement is exact, not approximate.

## Regeneration

Two interpreters, deliberately. The alkaid venv has no sklearn; the anaconda
base python has no hgq. **Nothing here touches the network** — `load_digits`
ships as a data file inside sklearn.

```bash
cd /Users/Aru/Desktop/graphite

# 1. dataset -> data/digits.npz    (anaconda base python: sklearn 1.2.2)
/Users/Aru/anaconda3/bin/python3 bench/cnn_digits/scripts/dump_digits.py

# 2. train -> models/cnn_digits.keras   (alkaid venv: hgq 0.1.9, keras 3.14.1, tf 2.21 CPU)
~/.venvs/alkaid/bin/python bench/cnn_digits/train_cnn.py

# 3. extract -> graph/graph.json + graph/kernels.npz   (alkaid venv)
~/.venvs/alkaid/bin/python bench/cnn_digits/extract_graph.py \
    bench/cnn_digits/models/cnn_digits.keras bench/cnn_digits/graph

# 4. validate -> out/trace_check.json   (alkaid venv)
~/.venvs/alkaid/bin/python bench/cnn_digits/trace_check.py
```

Optional graphite-side smoke check (the **heterograph** conda env, since
`ir/graph_import.py` imports `heterograph` and cannot load a `.keras`):

```bash
/Users/Aru/anaconda3/envs/heterograph/bin/python -c "
from ir.graph_import import load_graph, build_nn_ir_from_graph
spec, kern = load_graph('bench/cnn_digits/graph')
for prof in ('proxy', 'learned'):
    g, _ = build_nn_ir_from_graph(spec, kern, qint_profile=prof)
    print(prof, len(list(g.vertices)), 'vertices')"
```

Both profiles build a 9-vertex NN-IR:
`Input → Conv2D → ReLU → MaxPool2D → Conv2D → ReLU → Flatten → Dense → Output`.

## Files

```
data/digits.npz          x (1797,8,8,1) float32 in [0,1], y (1797,) int64,
                         idx_train (1437,), idx_test (360,)
scripts/dump_digits.py   dataset dump            [ANACONDA BASE PYTHON]
train_cnn.py             training                [ALKAID VENV]
extract_graph.py         extraction              [ALKAID VENV]
trace_check.py           validation (a)(b)(c)    [ALKAID VENV]
models/cnn_digits.keras  trained checkpoint, quantisers primed
graph/graph.json         topology + iq_kif maxima
graph/kernels.npz        quantised kernels/biases + per-element edge quantizers
out/train_result.json    accuracies, epochs, EBOPs
out/trace_check.json     validation results
```

> Quantisers are primed with a forward pass on a real training batch
> immediately before `model.save` — an unprimed HGQ2 model has unbuilt
> bitwidth weights and extraction then reads garbage widths.
