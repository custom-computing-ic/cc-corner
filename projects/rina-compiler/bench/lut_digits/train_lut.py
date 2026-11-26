"""Train the LUT-digits oracle model: the THIRD tiny HGQ2 net over the same
sklearn `load_digits` 8x8 set, built specifically to exercise the three
TABLE-LOOKUP ops being added to Graphite's import path:

    * QUnaryFunctionLUT('tanh')      rank-4, per-channel input quantizer
    * QUnaryFunctionLUT('sigmoid')   rank-2, per-tensor input quantizer
    * QSoftmax                       stable, all defaults

`bench/cnn_digits` (conv/maxpool/flatten/dense) and `bench/cnn_ops`
(same-pad/avgpool/leakyrelu) are the first two oracles; this one is
deliberately their sibling: same dataset, same split indices used verbatim,
same seeds (42), same quantizer-granularity discipline, so the accuracies are
directly comparable and the only new variables are the three LUT ops.

RUN WITH THE ALKAID VENV:
    ~/.venvs/alkaid/bin/python bench/lut_digits/train_lut.py

REUSES bench/cnn_digits/data/digits.npz (keys x, y, idx_train, idx_test) —
nothing is re-dumped and nothing is downloaded.
Saves bench/lut_digits/models/lut_digits.keras.

Architecture (exact):
    Input (8, 8, 1)                                        "digit"
    QConv2D(4, 3x3, valid, no activation, bias)            "conv1"  -> (6, 6, 4)
    QUnaryFunctionLUT('tanh',  iq per channel)             "act1"   -> (6, 6, 4)
    QMaxPool2D(2x2, stride 2, iq per channel)              "pool"   -> (3, 3, 4)
    Flatten                                                "flat"   -> (36,)
    QDense(8, bias, iq per tensor)                         "fc"     -> (8,)
    QUnaryFunctionLUT('sigmoid', iq per tensor)            "act2"   -> (8,)
    QDense(10, bias, iq per tensor)                        "head"   -> (10,)
    QSoftmax (ALL defaults)                                "sm"     -> (10,)

Both QUnaryFunctionLUT layers get ``allow_heterogeneous_table=False``: the
default (True) would let HGQ learn a PER-ELEMENT output-table quantizer, i.e.
a different lookup table per tensor element, which Graphite cannot express.
With False the oq is forced per-tensor — one (k, i, f) triple, one table per
distinct input format. QSoftmax's own default is already False.

QSoftmax is left at ALL defaults: stable=True (tables exp(-x) of max-x),
allow_heterogeneous_table=False, input_scaler=1.0, enable_iq=False.

TRAINING LOSS. The model ENDS IN SOFTMAX, so the primary route is
``SparseCategoricalCrossentropy(from_logits=False)``. HGQ's quantized softmax
rows do NOT sum to 1 (faithful fixed-point behaviour, not a bug); keras clips
predictions to [eps, 1-eps] inside the loss so log(0) cannot blow up. If test
accuracy stalls below TARGET_ACC, the FALLBACK route trains a logits-head
model (same topology WITHOUT the QSoftmax, from_logits=True), then builds the
full model with the QSoftmax appended, transfers the weights, calibrates the
softmax's WRAP quantizers with a min/max tracing pass over the training set,
primes, and saves THAT. out/train_result.json records which route was used.

QUANTIZER GRANULARITY — the load-bearing part, same rule as the siblings.
Graphite folds this net over lanes, which requires the ACTIVATION quantizers
crossing each layer boundary to be lane-uniform. HGQ2 quantizes layer INPUTS
(`oq` is off by default for non-table layers), so the constraint lands on each
CONSUMER's `iq_conf`:

    layer  iq granularity                        kif shape
    conv1  default (per element)                 (1, 8, 8, 1)
    act1   per channel, heterogeneous_axis=(3,)  (1, 1, 1, 4)
    pool   per channel, heterogeneous_axis=(3,)  (1, 1, 1, 4)
    fc     per TENSOR, heterogeneous_axis=()     (1, 1)
    act2   per TENSOR, heterogeneous_axis=()     (1, 1)
    head   per TENSOR, heterogeneous_axis=()     (1, 1)

The two LUT layers ALSO have an output quantizer (`enable_oq=True` is the
QUnaryFunctionLUT default — the table values must live on a grid); with
allow_heterogeneous_table=False it is per-tensor, verified after training.
QSoftmax has no iq; its four sub-quantizers (exp/inv tables' iq+oq) are all
per-tensor by the same flag.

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
TARGET_ACC = 0.85


def _seed_everything(seed: int = SEED) -> None:
    """Fix python / numpy / keras RNGs so the checkpoint is reproducible."""
    import keras

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def build_model(with_softmax: bool = True):
    """The exact 9-layer HGQ2 net, with the lane-uniform iq granularities.

    Args:
        with_softmax: include the final QSoftmax. False builds the logits-head
            twin used by the fallback training route (identical layer names, so
            weights transfer 1:1 by name).

    Returns:
        an unbuilt-quantiser keras.Model (call it once to prime the quantisers).
    """
    import keras
    from hgq.layers import QConv2D, QDense, QMaxPool2D, QSoftmax, QUnaryFunctionLUT
    from hgq.quantizer import QuantizerConfig

    def per_channel():
        """kif datalane quantizer heterogeneous ONLY over the channel axis."""
        return QuantizerConfig("kif", "datalane", heterogeneous_axis=(3,))

    def per_tensor():
        """kif datalane quantizer with a single (k, i, f) for the whole tensor."""
        return QuantizerConfig("kif", "datalane", heterogeneous_axis=())

    inp = keras.Input(shape=(8, 8, 1), name="digit")
    h = QConv2D(4, (3, 3), strides=(1, 1), padding="valid", activation=None,
                use_bias=True, name="conv1")(inp)
    # rank-4 LUT; allow_heterogeneous_table=False forces a per-tensor oq (one
    # table per input format) — the default True would be per-element tables,
    # which Graphite cannot express.
    h = QUnaryFunctionLUT("tanh", name="act1", iq_conf=per_channel(),
                          allow_heterogeneous_table=False)(h)
    h = QMaxPool2D((2, 2), strides=(2, 2), padding="valid", name="pool",
                   iq_conf=per_channel())(h)
    h = keras.layers.Flatten(name="flat")(h)
    h = QDense(8, use_bias=True, name="fc", iq_conf=per_tensor())(h)
    # rank-2 LUT, same per-tensor-table discipline
    h = QUnaryFunctionLUT("sigmoid", name="act2", iq_conf=per_tensor(),
                          allow_heterogeneous_table=False)(h)
    h = QDense(10, use_bias=True, name="head", iq_conf=per_tensor())(h)
    if not with_softmax:
        return keras.Model(inp, h, name="lut_digits_logits")
    # ALL DEFAULTS: stable=True, allow_heterogeneous_table=False,
    # input_scaler=1.0, enable_iq=False, axis=-1
    out = QSoftmax(name="sm")(h)
    return keras.Model(inp, out, name="lut_digits")


def load_data():
    """(x_train, y_train, x_test, y_test) from cnn_digits' data/digits.npz.

    The SAME idx_train / idx_test arrays as bench/cnn_digits, used verbatim, so
    the oracles' accuracies are comparable. The training set is shuffled with
    the fixed seed so keras' `validation_split` (which takes a contiguous
    tail) sees a class-balanced validation fold — identical to the siblings.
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


def _fit(model, x_tr, y_tr, *, from_logits: bool):
    """Compile + fit with the shared HGQ2 EBOPs-pressure idiom. Returns epochs."""
    import keras
    from hgq.utils.sugar import BetaScheduler, FreeEBOPs, PieceWiseSchedule

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=from_logits),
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
    return len(hist.history["loss"])


def _accuracies(model, x_tr, y_tr, x_te, y_te) -> tuple[float, float]:
    """(train_acc, test_acc) by predict+argmax — loss-independent, so the same
    metric works for the softmax model and the logits twin."""
    p_tr = np.asarray(model.predict(x_tr, verbose=0)).argmax(1)
    p_te = np.asarray(model.predict(x_te, verbose=0)).argmax(1)
    return float((p_tr == y_tr).mean()), float((p_te == y_te).mean())


def _ebops(model) -> int:
    import keras
    from hgq.layers import QLayerBase

    total = 0
    for l in model._flatten_layers():
        if isinstance(l, QLayerBase) and l.enable_ebops:
            total += int(keras.ops.convert_to_numpy(l._ebops))
    return total


def _kif_report(model) -> dict:
    """Print + collect the folding-critical granularities and the LUT/softmax
    sub-quantizer kif values. Asserts every table-side quantizer is per-tensor
    (a SINGLE (k, i, f) triple) — the contract Graphite relies on."""
    import keras

    def triple(q) -> list[int]:
        k, i, f = (np.asarray(keras.ops.convert_to_numpy(t)) for t in q.quantizer.kif)
        assert k.size == 1 and i.size == 1 and f.size == 1, \
            f"expected a per-tensor quantizer, got kif shape {k.shape}"
        return [int(k.ravel()[0]), int(i.ravel()[0]), int(f.ravel()[0])]

    rep: dict = {}
    print("\nlearned iq kif shapes (the folding-critical granularities):")
    for l in model.layers:
        iq = getattr(l, "iq", None) if getattr(l, "enable_iq", False) else None
        if iq is None:
            print(f"  {l.name:8} {type(l).__name__:20} (no input quantizer)")
            continue
        q = getattr(iq, "quantizer", iq)
        k, i, f = (np.asarray(t) for t in q.kif)
        print(f"  {l.name:8} {type(l).__name__:20} kif{k.shape}  "
              f"k={sorted(set(k.ravel().astype(int).tolist()))} "
              f"i=[{int(i.min())},{int(i.max())}] f=[{int(f.min())},{int(f.max())}]")

    print("\nLUT output quantizers (must each be a SINGLE (k, i, f) triple):")
    for nm in ("act1", "act2"):
        l = model.get_layer(nm)
        t = triple(l.oq)
        rep[f"{nm}_oq_kif"] = t
        print(f"  {nm:8} oq kif = {t}  ({l.oq.quantizer.round_mode}/"
              f"{l.oq.quantizer.overflow_mode})")

    sm = model.get_layer("sm")
    print("\nQSoftmax sub-quantizers (must each be a SINGLE (k, i, f) triple):")
    for tab_nm in ("exp_table", "inv_table"):
        tab = getattr(sm, tab_nm)
        for qn in ("iq", "oq"):
            q = getattr(tab, qn)
            t = triple(q)
            rep[f"sm_{tab_nm.split('_')[0]}_{qn}_kif"] = t
            print(f"  {tab_nm}.{qn}  kif = {t}  ({q.quantizer.round_mode}/"
                  f"{q.quantizer.overflow_mode})")
    return rep


def main() -> int:
    """Train, evaluate, prime the quantisers, and save the checkpoint."""
    _seed_everything()
    import keras  # noqa: F401

    x_tr, y_tr, x_te, y_te = load_data()

    # ---- route A: train the full model, softmax included ---------------------
    route = "A_softmax_trained"
    model = build_model(with_softmax=True)
    model.summary()
    epochs_run = _fit(model, x_tr, y_tr, from_logits=False)

    # Prime the quantisers (bitwidth weights) with a forward pass on a real
    # training batch BEFORE saving — an unprimed model has unbuilt quantiser
    # state and extraction/tracing then sees garbage widths.
    model(x_tr[:BATCH], training=False)
    train_acc, test_acc = _accuracies(model, x_tr, y_tr, x_te, y_te)
    print(f"\n[route A] epochs={epochs_run} train_acc={train_acc:.4f} "
          f"test_acc={test_acc:.4f}")

    # ---- route B fallback: logits-head training + appended QSoftmax ----------
    if test_acc < TARGET_ACC:
        print(f"\nroute A test accuracy {test_acc:.4f} < {TARGET_ACC} — "
              f"falling back to route B (logits-head training, softmax appended)")
        route = "B_logits_trained_softmax_appended"
        _seed_everything()
        logits_model = build_model(with_softmax=False)
        epochs_run = _fit(logits_model, x_tr, y_tr, from_logits=True)
        logits_model(x_tr[:BATCH], training=False)

        model = build_model(with_softmax=True)
        model(x_tr[:BATCH], training=False)          # build all weights
        for l in logits_model.layers:
            if l.get_weights():
                model.get_layer(l.name).set_weights(l.get_weights())
        # Calibrate the appended QSoftmax's WRAP quantizers: a min/max tracing
        # pass over the training set grows their `i`/`k` to cover the data
        # (reset=False so the trained base quantizers are kept, not re-derived).
        from hgq.utils import trace_minmax
        trace_minmax(model, x_tr, reset=False, batch_size=BATCH)
        # prime (mandatory): forward pass on a real training batch before saving
        model(x_tr[:BATCH], training=False)
        train_acc, test_acc = _accuracies(model, x_tr, y_tr, x_te, y_te)
        print(f"\n[route B] epochs={epochs_run} train_acc={train_acc:.4f} "
              f"test_acc={test_acc:.4f}")

    ebops = _ebops(model)
    print(f"\nroute       = {route}")
    print(f"epochs_run  = {epochs_run}")
    print(f"train_acc   = {train_acc:.4f}")
    print(f"test_acc    = {test_acc:.4f}")
    print(f"EBOPs       = {ebops}")

    kif_rep = _kif_report(model)

    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = MODELS / "lut_digits.keras"
    model.save(path)
    print(f"\nsaved {path}")
    (OUT / "train_result.json").write_text(json.dumps({
        "route": route, "epochs_run": epochs_run,
        "train_acc": float(train_acc), "test_acc": float(test_acc),
        "ebops": ebops, "seed": SEED, "batch": BATCH, "max_epochs": EPOCHS,
        "target_acc": TARGET_ACC, "data": str(DATA), **kif_rep,
    }, indent=2))

    if test_acc < TARGET_ACC:
        print(f"WARNING: test accuracy {test_acc:.4f} < target {TARGET_ACC}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
