# Real-model verification outputs

Verification results for the trained **JEDI-linear p8×3f and p16×16f**
checkpoints and the **JSC transformer / Linformer** blocks, one stored output per
emit configuration. Each `<label>.log` is the full run transcript; each
`<label>.result.json` is the machine-readable verdict.

Regenerate any row from the repo root with its check (see the per-row command).

## JEDI-linear p8×3f (real trained weights)

| Config | Check | Env | Samples | Verdict |
|---|---|---|---|---|
| **no-fold** (unrolled RTL) | `verify_rtl` | alkaid | 4096 | RTL == Keras — exact **100%**, max\|err\| **0.0**, argmax **100%** |
| **no-fold** (comb, 3-way) | `verify_correctness` | alkaid | 8192 | Keras == Alkaid == Graphite — exact **100%**, max\|err\| **0.0** |
| **fold** (P8 spatial vs P2) | `verify_fold_network_keras` | heterograph | 256 | folded == Keras (exact **100%**) + fold-invariant (P8≡P2) |
| **fold + DA-opt** (multiplierless) | `verify_fold_network_da` | heterograph | 256 | DA-opt folded == Keras (exact **100%**) + fold-invariant incl. padded (P8≡P3) |
| **tiling** (neuron-tiled tail) | `verify_fold_neurons_tail` | heterograph | 32 | tiled tail == op-graph oracle, bit-exact + fold-invariant across Q={folded,mixed,wide} |

## JEDI-linear p16×16f (second real trained model; 26 hard-pruned input features)

| Config | Check | Env | Samples | Verdict |
|---|---|---|---|---|
| **fold** (P16 spatial vs P2) | `python -m evaluation fold_network_keras_p16` | heterograph | 256 | folded == Keras — exact **100%**, max\|err\| **0.0** + fold-invariant (P16≡P2). The spatial P=16 leg doubles as the no-fold-vs-Keras gate |
| **fold + DA-opt** | `python -m evaluation fold_network_da_p16` | heterograph | 256 | DA-opt folded == Keras (exact **100%**) + fold-invariant incl. padded (P16≡P3). Exercises DA over the hard-pruned input features (in_map survivor packing) |
| **tiling** (neuron-tiled tail) | `python -m evaluation fold_neurons_p16` | heterograph | 32 | tiled tail == op-graph oracle, bit-exact + fold-invariant across Q sets |

(Alkaid's own p16 comb was validated bit-exact against Keras by `run_official`
Part A — 655,360 samples, zero mismatches — so the alkaid-side 3-way row is not
repeated here.)

## Transformer / Linformer (JSC-scale, untrained seeded)

| Config | Check | Env | Samples | Verdict |
|---|---|---|---|---|
| **transformer** (f1 vs f4) | `python -m evaluation fold_transformer` | heterograph | 32 | fold-invariant: spatial(f1) ≡ folded(f4), bit-identical |
| **linformer** (f1 vs f4) | `python -m evaluation fold_linformer` | heterograph | 32 | fold-invariant: spatial(f1) ≡ folded(f4), bit-identical |
| **transformer + DA-opt** | `python -m evaluation fold_transformer_da` | heterograph | 32 | DA fold-invariant (f1≡f4) **and** DA ≡ multiplier baseline, bit-identical |
| **linformer + DA-opt** | `python -m evaluation fold_linformer_da` | heterograph | 32 | DA fold-invariant (f1≡f4) **and** DA ≡ multiplier baseline, bit-identical |

DA on the transformer (measured at f1): every **weight** multiplier is removed —
g0s0a 320→0, g0s0b 320→0, u2 40→0 (+shift-adders) — but the attention core's
**activation×activation** products (u0/u1: 2048 each, Q·Kᵀ and scores·V) are not
DA-able (no constant operand) and remain. Net 4,793 → 4,113 `multiplier`
instances. Unlike JEDI (all-weight MLP → 0 DSP), attention needs a different
lever for its runtime multiplies.

Note: the transformer has no trained checkpoint, so fold-invariance (the folding
transform preserves the computation exactly) is the achievable correctness gate;
the informational monolithic-unrolled comparison is *not* a gate on an untrained
model and is expected to differ.

## CNN (Conv2D / MaxPool2D / AvgPool2D / Flatten / LeakyReLU via the Gather window view)

| Config | Check | Env | Samples | Verdict |
|---|---|---|---|---|
| **synthetic CNN** (int weights, numpy oracle) | `python -m evaluation fold_cnn` | heterograph | 16 | bit-exact vs loop-nest reference AND fold-invariant, factors 2/4/16 |
| **synthetic ops variant** (same-pad + LeakyReLU + AvgPool) | `python -m evaluation fold_cnn_ops` | heterograph | 16 | bit-exact + fold-invariant, factors 2/4/36 |
| **cnn_digits** (trained, 94.2% acc) vs Keras | `python -m evaluation fold_cnn_keras` | heterograph | 256 | 256/256 bit-exact, max|err| 0.0, spatial + folded (f2/f4/f36), fold-invariant |
| **cnn_ops** (trained, 91.7% acc; Conv 'same' + LeakyReLU + AvgPool) vs Keras | `python -m evaluation fold_cnn_ops_keras` | heterograph | 256 | 256/256 bit-exact, max|err| 0.0, spatial + folded (f2/f4/f64), fold-invariant |
| **cnn_digits + DA-opt** | `python -m evaluation fold_cnn_keras_da` | heterograph | 256 | 256/256 bit-exact + fold-invariant (f4/f36); wrap-prone kernels auto-fall back to multiplier emit (see docs/alkaid-upstream-issues.md) |
| **cnn_ops + DA-opt** | `python -m evaluation fold_cnn_ops_keras_da` | heterograph | 256 | 256/256 bit-exact + fold-invariant (f4/f64) |

## LUT activations (sigmoid / tanh via QUnaryFunctionLUT, QSoftmax)

| Config | Check | Env | Samples | Verdict |
|---|---|---|---|---|
| **lut_digits** (trained, 87.8% acc; tanh + sigmoid LUTs + QSoftmax head) vs Keras | `python -m evaluation fold_lut_keras` | heterograph | 256 | 256/256 bit-exact, max\|err\| 0.0, spatial + folded (f2/f4/f36), fold-invariant |
| **lut_digits + DA-opt** | `python -m evaluation fold_lut_keras_da` | heterograph | 256 | 256/256 bit-exact + fold-invariant (f4); wrap-prone kernels auto-fall back |

Every lookup table is rebuilt bit-exactly from dumped scalars (the bench's
table-identity check: 10/10 tables, 0.0 diff) — no trained table state exists.
The softmax denominator quantizer genuinely WRAPS on this checkpoint; the
emitted RTL reproduces the wrap (it is part of the trained function).

These are the first Keras-anchored gates on the GENERAL (Op-IR-native) emitter
`emit_folded_opnet` — the transformer rows above can only gate fold-invariance.
The trained models' learned quantizers WRAP (HGQ's default overflow mode) where
they are narrower than their producers' ranges; that wrap is part of the trained
function and the emitted RTL reproduces it exactly.

_All configs: exit 0. Run in the `phase2-verification` worktree; result JSONs also
land in each bench `out/` tree._
