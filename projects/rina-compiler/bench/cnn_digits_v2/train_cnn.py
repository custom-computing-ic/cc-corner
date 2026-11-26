"""
Train the CNN-digits oracle model: a deliberately tiny HGQ2 conv net on the
sklearn `load_digits` 8x8 set, used as the reference model for Graphite's CNN
import path (conv / maxpool / flatten).

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/cnn_digits/train_cnn.py

Requires bench/cnn_digits/data/digits.npz (see scripts/dump_digits.py, which
runs under the anaconda base python because the alkaid venv has no sklearn).
Saves bench/cnn_digits/models/cnn_digits.keras.

Architecture (exact):
    Input (8, 8, 1)
    QConv2D(4, 3x3, valid, relu)      -> (6, 6, 4)
    QMaxPool2D(2x2, stride 2, valid)  -> (3, 3, 4)
    QConv2D(8, 2x2, valid, relu)      -> (2, 2, 8)
    Flatten                           -> (32,)
    QDense(10)                        -> logits

QUANTIZER GRANULARITY — the load-bearing part. Graphite folds this net over
lanes, which requires the ACTIVATION quantizers crossing each layer boundary
to be lane-uniform. HGQ2 quantizes layer INPUTS (`oq` is off by default), so
the constraint lands on each CONSUMER's `iq_conf`:

    layer  iq granularity                        kif shape
    conv1  default (per element)                 (1, 8, 8, 1)
    pool   per channel, heterogeneous_axis=(3,)  (1, 1, 1, 4)
    conv2  per channel, heterogeneous_axis=(3,)  (1, 1, 1, 4)
    head   per TENSOR, heterogeneous_axis=()     (1, 1)

conv1's input quantizer stays per-element by convention (the input grid is
host-side). head MUST be per-tensor: the default would give a per-element kif
over the flattened 32 values, which is a spatially non-uniform requantisation
of conv2's output and destroys conv2's foldability.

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
DATA = HERE / "data" / "digits.npz"
MODELS = HERE / "models"
OUT = HERE / "out"

SEED = 42
BATCH = 64
EPOCHS = 100
TARGET_ACC = 0.90


def _seed_everything(seed: int = SEED) -> None:
    """Fix python / numpy / keras RNGs so the checkpoint is reproducible."""
    import keras

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_model():
    """The exact 5-layer HGQ2 conv net, with the lane-uniform iq granularities.

    Returns:
        an unbuilt-quantiser keras.Model (call it once to prime the quantisers).
    """
    import keras
    from hgq.layers import QConv2D, QDense, QMaxPool2D
    from hgq.quantizer import QuantizerConfig

    def per_channel():
        """kif datalane quantizer heterogeneous ONLY over the channel axis."""
        return QuantizerConfig("kif", "datalane", heterogeneous_axis=(3,))

    def per_tensor():
        """kif datalane quantizer with a single (k, i, f) for the whole tensor."""
        return QuantizerConfig("kif", "datalane", heterogeneous_axis=())

    inp = keras.Input(shape=(8, 8, 1), name="digit")
    h = QConv2D(4, (3, 3), strides=(1, 1), padding="valid", activation="relu",
                use_bias=True, name="conv1")(inp)
    h = QMaxPool2D((2, 2), strides=(2, 2), padding="valid", name="pool",
                   iq_conf=per_channel())(h)
    h = QConv2D(8, (2, 2), strides=(1, 1), padding="valid", activation="relu",
                use_bias=True, name="conv2", iq_conf=per_channel())(h)
    h = keras.layers.Flatten(name="flat")(h)
    logits = QDense(10, use_bias=True, name="head", iq_conf=per_tensor())(h)
    return keras.Model(inp, logits, name="cnn_digits")


def load_data():
    """(x_train, y_train, x_test, y_test) from data/digits.npz.

    The training set is shuffled with the fixed seed so keras'
    `validation_split` (which takes a contiguous tail) sees a class-balanced
    validation fold.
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
            continue
        q = getattr(iq, "quantizer", iq)
        k, i, f = (np.asarray(t) for t in q.kif)
        print(f"  {l.name:8} {type(l).__name__:15} kif{k.shape}  "
              f"k={sorted(set(k.ravel().astype(int).tolist()))} "
              f"i=[{int(i.min())},{int(i.max())}] f=[{int(f.min())},{int(f.max())}]")

    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = MODELS / "cnn_digits.keras"
    model.save(path)
    print(f"\nsaved {path}")
    (OUT / "train_result.json").write_text(json.dumps({
        "epochs_run": epochs_run, "train_acc": float(train_acc),
        "test_acc": float(test_acc), "ebops": ebops, "seed": SEED,
        "batch": BATCH, "max_epochs": EPOCHS,
    }, indent=2))

    if test_acc < TARGET_ACC:
        print(f"WARNING: test accuracy {test_acc:.4f} < target {TARGET_ACC}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
