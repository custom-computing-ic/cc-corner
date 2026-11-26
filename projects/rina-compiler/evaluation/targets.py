"""Model registry + check registry for the verification battery.

`Target` binds a model to its bench data (graph dir, trained checkpoint, the
Alkaid/Graphite CombLogic + RTL artifacts). The checks resolve data through the
`preservation.harness` anchors (H.JEDI / H.TRANSFORMER); this module is the
single place those concrete filenames live, and the driver's source of truth for
what to run.
"""
from __future__ import annotations

from dataclasses import dataclass

from preservation.harness import JEDI, TRANSFORMER


@dataclass(frozen=True)
class Target:
    name: str
    graph_dir: object          # Path to the extracted graph dir
    checkpoint: object         # Path to the trained .keras (None if untrained)
    alkaid_comb: object = None
    graphite_comb: object = None
    graphite_rtl: object = None


JEDI_P8X3F = Target(
    name="jedi_p8x3f",
    graph_dir=JEDI / "graph_p8x3f",
    checkpoint=JEDI / "models" / (
        "3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras"),
    alkaid_comb=JEDI / "out" / "3feat-perminv_p8_acc66.97" / "model" / "comb.json.gz",
    graphite_comb=JEDI / "out" / "graphite_emit_p8x3f" / "rtl" / "model" / "comb.json.gz",
    graphite_rtl=JEDI / "out" / "graphite_emit_p8x3f" / "rtl",
)

JEDI_P16X16F = Target(
    name="jedi_p16x16f",
    graph_dir=JEDI / "graph_p16x16f",
    checkpoint=JEDI / "models" / (
        "16feat-perminv_p16_epoch=1795-acc=78.62%-val_acc=78.27%-EBOPs=116699.keras"),
    alkaid_comb=JEDI / "out" / "16feat-perminv_p16_acc78.62" / "model" / "comb.json.gz",
)

TARGETS = {t.name: t for t in (JEDI_P8X3F, JEDI_P16X16F)}


@dataclass(frozen=True)
class Check:
    name: str
    module: str          # importable module, run as `python -m <module>`
    tier: str            # 'preservation' | 'evaluation'
    group: str           # 'fold' | 'correctness' | 'formal' | 'generality' | 'emit'
    interp: str          # 'heterograph' | 'alkaid'
    needs: tuple         # informational toolchain hints
    args: tuple = ()     # fixed argv prepended by the driver (variant selectors)


# The full battery. Preservation = model-free (fold≡spatial, RTL≡reference,
# numpy-oracle); evaluation = model-anchored (bit-exact vs trained Keras gold).
CHECKS = [
    Check("fold_synthetic",     "preservation.fold_synthetic",   "preservation", "generality",  "heterograph", ("verilator", "alkaid")),
    Check("fold_network",       "preservation.fold_network",     "preservation", "fold",        "heterograph", ("verilator", "alkaid")),
    Check("fold_scale",         "preservation.fold_scale",       "preservation", "fold",        "heterograph", ("verilator", "alkaid")),
    Check("fold_transformer",   "preservation.fold_transformer", "preservation", "fold",        "heterograph", ("verilator", "alkaid")),
    Check("fold_linformer",     "preservation.fold_transformer", "preservation", "fold",        "heterograph", ("verilator", "alkaid"), args=("linformer",)),
    Check("fold_transformer_da","preservation.fold_transformer", "preservation", "fold",        "heterograph", ("verilator", "alkaid"), args=("da",)),
    Check("fold_linformer_da",  "preservation.fold_transformer", "preservation", "fold",        "heterograph", ("verilator", "alkaid"), args=("linformer", "da")),
    Check("fold_equiv",         "preservation.fold_equiv",       "preservation", "formal",      "heterograph", ("sby", "yosys", "z3")),
    Check("carve_emit",         "preservation.carve_emit",       "preservation", "emit",        "heterograph", ("verilator", "alkaid")),
    Check("correctness",        "evaluation.correctness",        "evaluation",   "correctness", "alkaid",      ("keras",)),
    Check("correctness_py",     "evaluation.correctness_py",     "evaluation",   "correctness", "alkaid",      ("keras",)),
    Check("rtl",                "evaluation.rtl",                "evaluation",   "correctness", "alkaid",      ("keras", "verilator")),
    Check("fold_network_keras", "evaluation.fold_network_keras", "evaluation",   "fold",        "heterograph", ("verilator", "alkaid")),
    Check("fold_network_da",    "evaluation.fold_network_da",    "evaluation",   "fold",        "heterograph", ("verilator", "alkaid")),
    # p16×16f (the second real trained JEDI model) — same checks, second target.
    # The P=N spatial leg of fold_network_keras doubles as the no-fold-vs-Keras
    # gate for this model (Alkaid's own comb was validated by run_official).
    Check("fold_network_keras_p16", "evaluation.fold_network_keras", "evaluation", "fold", "heterograph", ("verilator", "alkaid"),
          args=("256", "graph_p16x16f", str(JEDI_P16X16F.checkpoint))),
    Check("fold_network_da_p16",    "evaluation.fold_network_da",    "evaluation", "fold", "heterograph", ("verilator", "alkaid"),
          args=("256", "graph_p16x16f", str(JEDI_P16X16F.checkpoint))),
    Check("fold_neurons_p16", "bench.jedi_linear_official.verify_fold_neurons_tail", "preservation", "fold", "heterograph", ("verilator",),
          args=(str(JEDI_P16X16F.graph_dir), "32")),
    # CNN (Conv2D / MaxPool2D / Flatten via the Gather window view). The
    # synthetic check is model-free — integer weights make exact numpy the
    # oracle; the digits check is anchored to a trained HGQ2 checkpoint and is
    # the first Keras-anchored gate for the GENERAL (Op-IR-native) emitter.
    Check("fold_cnn",       "preservation.fold_cnn",       "preservation", "generality", "heterograph", ("verilator", "alkaid"),
          args=("16", "2,4,16")),
    Check("fold_cnn_ops",   "preservation.fold_cnn",       "preservation", "generality", "heterograph", ("verilator", "alkaid"),
          args=("16", "2,4,36", "ops")),
    Check("fold_cnn_keras", "evaluation.fold_cnn_keras",   "evaluation",   "fold",       "heterograph", ("verilator", "alkaid"),
          args=("256", "2,4,36")),
    # second trained CNN: Conv2D 'same' + LeakyReLU + AvgPool2D
    Check("fold_cnn_ops_keras", "evaluation.fold_cnn_keras", "evaluation", "fold",       "heterograph", ("verilator", "alkaid"),
          args=("256", "2,4,64", "cnn_ops")),
    # DA on the CNN path: kernels whose learned quantizers WRAP (part of the
    # trained function) fall back to the multiplier emit per kernel — Alkaid's
    # optimize() mis-wraps overflowing quantizers (OQ-da-002); the rest keep DA.
    Check("fold_cnn_keras_da",     "evaluation.fold_cnn_keras", "evaluation", "fold", "heterograph", ("verilator", "alkaid"),
          args=("256", "4,36", "da")),
    Check("fold_cnn_ops_keras_da", "evaluation.fold_cnn_keras", "evaluation", "fold", "heterograph", ("verilator", "alkaid"),
          args=("256", "4,64", "cnn_ops", "da")),
    # LUT activations (sigmoid/tanh via ActLUT, QSoftmax via the exp/inv
    # chain) — trained oracle with 10 lookup tables, all rebuilt bit-exact
    # from dumped scalars (bench/lut_digits/trace_check.py check d).
    Check("fold_lut_keras",    "evaluation.fold_cnn_keras", "evaluation", "fold", "heterograph", ("verilator", "alkaid"),
          args=("256", "2,4,36", "lut_digits")),
    Check("fold_lut_keras_da", "evaluation.fold_cnn_keras", "evaluation", "fold", "heterograph", ("verilator", "alkaid"),
          args=("256", "4", "lut_digits", "da")),
]
CHECKS_BY_NAME = {c.name: c for c in CHECKS}
