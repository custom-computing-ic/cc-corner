"""Train the CNN-ops oracle model: the SECOND tiny HGQ2 conv net over the same
sklearn `load_digits` 8x8 set, built specifically to exercise the three ops
being added to Graphite's CNN import path:

    * Conv2D with padding='same'
    * AveragePooling2D          (pool 2x2 -> divisor 4 = 2^2, a power of two)
    * LeakyReLU                 (negative_slope 0.25 = 2^-2, a power of two)

`bench/cnn_digits` is the first oracle (conv 'valid' / maxpool / flatten /
dense); this one is deliberately its sibling: same dataset, same split, same
seeds, same quantizer-granularity discipline, so the two accuracies are
directly comparable and the only new variables are the three ops.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/cnn_ops/train_cnn_ops.py

REUSES bench/cnn_digits/data/digits.npz (keys x, y, idx_train, idx_test) —
nothing is re-dumped and nothing is downloaded.
Saves bench/cnn_ops/models/cnn_ops.keras.

Architecture (exact):
    Input (8, 8, 1)
    QConv2D(4, 3x3, stride 1, SAME, no activation, bias)  -> (8, 8, 4)
    LeakyReLU(negative_slope=0.25)                        -> (8, 8, 4)
    QAveragePooling2D(2x2, stride 2, valid)               -> (4, 4, 4)
    QConv2D(8, 3x3, stride 1, valid, relu, bias)          -> (2, 2, 8)
    Flatten                                               -> (32,)
    QDense(10)                                            -> logits

WHY THE POWERS OF TWO. Graphite expresses the pooling average as a
power-of-two SCALE (a right shift), not a divider, and the LeakyReLU negative
branch as a shift too. 1/4 and 0.25 are therefore exact in fixed point and the
oracle stays bit-exact; a 3x3 pool (divisor 9) or alpha=0.3 would not be.

QUANTIZER GRANULARITY — the load-bearing part, same rule as cnn_digits.
Graphite folds this net over lanes, which requires the ACTIVATION quantizers
crossing each layer boundary to be lane-uniform. HGQ2 quantizes layer INPUTS
(`oq` is off by default), so the constraint lands on each CONSUMER's `iq_conf`:

    layer  iq granularity                        kif shape
    conv1  default (per element)                 (1, 8, 8, 1)
    act1   NONE — plain keras LeakyReLU has no quantizer
    pool   per channel, heterogeneous_axis=(3,)  (1, 1, 1, 4)
    conv2  per channel, heterogeneous_axis=(3,)  (1, 1, 1, 4)
    head   per TENSOR, heterogeneous_axis=()     (1, 1)

conv1's input quantizer stays per-element by convention (the input grid is
host-side). `act1` is a plain `keras.layers.LeakyReLU` — hgq 0.1.9 ships NO
Q-LeakyReLU (see `hgq.layers`: only `QUnaryFunctionLUT` /
`QAffinedUnaryFunctionLUT`, which would turn the activation into a table
lookup, a different op than the one Graphite is adding), so it takes no
`iq_conf`; the next quantized consumer (`pool`) is per-channel, which is what
keeps conv1's output lane-uniform. head MUST be per-tensor: the default would
give a per-element kif over the flattened 32 values, a spatially non-uniform
requantisation of conv2's output that destroys conv2's foldability.

Kernel/bias quantizer configs are left at their defaults — per-element weight
quantizers are fine because weights are baked constants.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# The dataset is SHARED with the first oracle — do not re-dump it.
DATA = HERE.parent / "cnn_digits" / "data" / "digits.npz"
MODELS = HERE / "models"
OUT = HERE / "out"

SEED = 42
BATCH = 64
EPOCHS = 100
TARGET_ACC = 0.88

ALPHA = 0.25            # LeakyReLU negative slope: 2^-2, exact in fixed point


def _seed_everything(seed: int = SEED) -> None:
    """Fix python / numpy / keras RNGs so the checkpoint is reproducible."""
    import keras

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_model():
    """The exact 6-layer HGQ2 conv net, with the lane-uniform iq granularities.

    Returns:
        an unbuilt-quantiser keras.Model (call it once to prime the quantisers).
    """
    import keras
    from hgq.layers import QAveragePooling2D, QConv2D, QDense
    from hgq.quantizer import QuantizerConfig

    def per_channel():
        """kif datalane quantizer heterogeneous ONLY over the channel axis."""
        return QuantizerConfig("kif", "datalane", heterogeneous_axis=(3,))

    def per_tensor():
        """kif datalane quantizer with a single (k, i, f) for the whole tensor."""
        return QuantizerConfig("kif", "datalane", heterogeneous_axis=())

    inp = keras.Input(shape=(8, 8, 1), name="digit")
    h = QConv2D(4, (3, 3), strides=(1, 1), padding="same", activation=None,
                use_bias=True, name="conv1")(inp)
    # plain keras LeakyReLU: hgq has no Q-LeakyReLU, so this layer carries no
    # quantizer of its own; `pool` (per channel) is the next quantized consumer.
    h = keras.layers.LeakyReLU(negative_slope=ALPHA, name="act1")(h)
    h = QAveragePooling2D((2, 2), strides=(2, 2), padding="valid", name="pool",
                          iq_conf=per_channel())(h)
    h = QConv2D(8, (3, 3), strides=(1, 1), padding="valid", activation="relu",
                use_bias=True, name="conv2", iq_conf=per_channel())(h)
    h = keras.layers.Flatten(name="flat")(h)
    logits = QDense(10, use_bias=True, name="head", iq_conf=per_tensor())(h)
    return keras.Model(inp, logits, name="cnn_ops")


def load_data():
    """(x_train, y_train, x_test, y_test) from cnn_digits' data/digits.npz.

    The SAME idx_train / idx_test arrays as bench/cnn_digits, used verbatim, so
    the two oracles' accuracies are comparable. The training set is shuffled
    with the fixed seed so keras' `validation_split` (which takes a contiguous
    tail) sees a class-balanced validation fold — identical to cnn_digits.
    """
    if not DATA.exists():
        raise SystemExit(
            f"missing {DATA}\nrun: /Users/Aru/anaconda3/bin/python3 "
            f"bench/cnn_digits/scripts/dump_digits.py")
    d = np.load(DATA)
    x, y, itr, ite = d["x"], d["y"], d["idx_train"], d["idx_test"]
    rng = np.random.default_rng(SEED)
    itr = itr[rng.permutation(len(itr))]
    return x[itr], y[itr], x[ite], y[ite]


def main() -> int:
    """Train, evaluate, prime the quantisers, and save the checkpoint."""
    _seed_everything()
    import keras
    from hgq.utils.sugar import BetaScheduler, FreeEBOPs, PieceWiseSchedule

    x_tr, y_tr, x_te, y_te = load_data()
    model = build_model()
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    # HGQ2's standard bitwidth-pressure idiom: every Q layer already adds
    # `ebops * beta` to the loss (global_config beta0=1e-5, enable_ebops=True);
    # BetaScheduler ramps beta so the net first learns the task, then trades
    # bits away -> genuinely heterogeneous learned bitwidths.
    beta_sched = BetaScheduler(PieceWiseSchedule([
        (0, 0.0, "linear"),
        (10, 1e-6, "log"),
        (45, 2e-5, "constant"),
    ]))
    callbacks = [
        beta_sched,
        FreeEBOPs(),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                      patience=25, restore_best_weights=True,
                                      verbose=1),
    ]

    hist = model.fit(x_tr, y_tr, batch_size=BATCH, epochs=EPOCHS,
                     validation_split=0.2, callbacks=callbacks, verbose=2)
    epochs_run = len(hist.history["loss"])

    # Prime the quantisers (bitwidth weights) with a forward pass on a real
    # training batch BEFORE saving — an unprimed model has unbuilt quantiser
    # state and extraction/tracing then sees garbage widths.
    model(x_tr[:BATCH], training=False)

    _, train_acc = model.evaluate(x_tr, y_tr, verbose=0)
    _, test_acc = model.evaluate(x_te, y_te, verbose=0)
    ebops = 0
    from hgq.layers import QLayerBase
    for l in model._flatten_layers():
        if isinstance(l, QLayerBase) and l.enable_ebops:
            ebops += int(keras.ops.convert_to_numpy(l._ebops))

    print(f"\nepochs_run  = {epochs_run}")
    print(f"train_acc   = {train_acc:.4f}")
    print(f"test_acc    = {test_acc:.4f}")
    print(f"EBOPs       = {ebops}")

    print("\nlearned iq kif shapes (the folding-critical granularities):")
    for l in model.layers:
        iq = getattr(l, "iq", None)
        if iq is None:
            print(f"  {l.name:8} {type(l).__name__:20} (no quantizer)")
            continue
        q = getattr(iq, "quantizer", iq)
        k, i, f = (np.asarray(t) for t in q.kif)
        print(f"  {l.name:8} {type(l).__name__:20} kif{k.shape}  "
              f"k={sorted(set(k.ravel().astype(int).tolist()))} "
              f"i=[{int(i.min())},{int(i.max())}] f=[{int(f.min())},{int(f.max())}]")

    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = MODELS / "cnn_ops.keras"
    model.save(path)
    print(f"\nsaved {path}")
    (OUT / "train_result.json").write_text(json.dumps({
        "epochs_run": epochs_run, "train_acc": float(train_acc),
        "test_acc": float(test_acc), "ebops": ebops, "seed": SEED,
        "batch": BATCH, "max_epochs": EPOCHS, "alpha": ALPHA,
        "leakyrelu_class": "keras.layers.LeakyReLU",
        "data": str(DATA),
    }, indent=2))

    if test_acc < TARGET_ACC:
        print(f"WARNING: test accuracy {test_acc:.4f} < target {TARGET_ACC}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
