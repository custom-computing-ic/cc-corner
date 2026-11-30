# RINA compiler

RINA (Reuse-Invariant Neural Accelerator) is Arunima Singh's MSc research
compiler for quantised neural networks and FPGA accelerators. Her original
repository is [MSc26-Arunima-Singh](https://github.com/custom-computing-ic/MSc26-Arunima-Singh).

## Installation

Run the commands below from this directory. Both environments install the
compiler in editable mode, along with Verilator, TensorFlow, HGQ2, Alkaid,
Graphite and Loom.

### Linux / WSL2 (x86-64)

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate rina-compiler
```

The environment also installs the `unic-cass` SymbiYosys and Yosys packages.
The formal equivalence check requires Z3 as well; install it using your Linux
distribution's package manager if it is not already available. For example, on
Ubuntu or Ubuntu under WSL2:

```bash
sudo apt install z3
```

### macOS (Apple Silicon)

On macOS 15 or later, install [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html)
and [Homebrew](https://brew.sh/) if needed, then run:

```bash
conda env create -f environment-mac.yml
conda activate rina-compiler-mac
brew install yosys sby z3
source ./setup-alkaid-mac.sh
```

The setup script creates an isolated Alkaid worker environment to avoid an
OpenMP library conflict. After activating the Conda environment, source the
script again in each new terminal before running the compiler or tests.

Before proceeding, check that the formal verification tools are available:

```bash
yosys -V
sby --version
z3 --version
```

Alkaid workers use the active Python environment by default. Set
`RINA_ALKAID_PYTHON` before starting Python to use a different interpreter
with a compatible Alkaid installation. The legacy `ALKAID_PYTHON` variable
is also accepted when `RINA_ALKAID_PYTHON` is unset.

## Compile a model

RINA consumes an extracted model directory containing `graph.json` and
`kernels.npz`. A CNN fixture is included:

```bash
python main.py bench/cnn_digits/graph --output /tmp/rina-cnn.v
```

To extract a graph from the included trained CNN checkpoint first:

```bash
python bench/cnn_digits/extract_graph.py \
  bench/cnn_digits/models/cnn_digits.keras /tmp/rina-cnn-graph
python main.py /tmp/rina-cnn-graph --output /tmp/rina-cnn.v
```

The default `alkaid` emitter produces a functional folded network in Verilog;
intermediate files are written under the model's sibling `out/pipeline_alkaid`
directory. `--fold-factor` controls temporal folding. `--emit spec` selects
the JEDI spec-based Alkaid emitter. `--emit sketch` instead lowers through
Arch-IR and RTL-IR and emits a structural, **non-simulatable** Verilog sketch;
it contains placeholder implementations and is useful for examining the IR,
not for deployment. `--qint-profile proxy` is available for fixtures without
learned quantisation data.

For example, inspect the structural path on the bundled JEDI fixture:

```bash
python main.py tests/fixtures/jedi_p8x3f --emit sketch --qint-profile proxy \
  --output /tmp/rina-jedi-sketch.v
```

## Compiler structure

`src/compiler_pipeline.py` defines `CompilerPipeline`, a Loom `Flow`. A Loom
`Workbench` constructs and executes it in `main.py`. The input importer
builds NN-IR; the flow validates it with a Loom `Verifier` and the local
Graphite schema contract adapter. Lowering and optimisation stages then produce
Op-IR, annotate folding and schedules, and either invoke an Alkaid-backed
emitter or continue through Arch-IR and RTL-IR to the sketch emitter. The
cross-IR lowering gates check schemas and preservation invariants. The sketch
path also validates RTL-IR before emitting. Loom's `FlowResult` retains task
results and the contract checks.

The compiler source lives under `src/`:

- `src/ir/` defines the IRs, graph importer, and schema contract adapter.
- `src/lower/` contains the lowering passes.
- `src/optimisation/` contains optimisation and scheduling passes.
- `src/emit/` contains the Verilog and Alkaid emitters.
- `src/preservation/` contains preservation checks and their shared harness.
- `src/compiler_pipeline.py` orchestrates the compiler, and `src/rina_cli.py`
  implements the command-line interface. The root `main.py` launches it.

`tests/` holds tests and fixtures; `bench/` holds model assets and benchmark
scripts; `evaluation/` holds evaluation scripts and historical results; and
`docs/` contains the original technical documentation.

The compiler flow owns its optional task factory overrides; they are RINA
configuration, not a Loom task registry API.

## Testing

From this directory, with the environment active:

```bash
python -m pytest
```

The suite includes IR validation, lowerings, scheduling, emission and compiler
integration tests. Some tests and evaluation scripts also need external tools,
model assets, or additional software; they may skip if those prerequisites are
missing. The extracted JEDI p8x3f benchmark graph is included, having been generated
from the original trained checkpoint with the pinned Keras and HGQ versions.
See [evaluation/README.md](evaluation/README.md) for the original
verification battery. Historical benchmark output and synthesis results were
not copied into this project.

## Evaluation and reproduction guide

From this project directory with `rina-compiler` active, list the available
checks and run the two verification tiers with:

```bash
python -m evaluation --list
python -m evaluation --tier preservation
python -m evaluation --tier evaluation
```

The preservation tier checks whether transformations preserve the computation;
the evaluation tier includes comparisons against trained Keras models. The
individual commands below let you select experiments. **Ready** means the main
inputs and tools are present, not that every experiment has been rerun since
this port. Runs can take substantial time.

| Experiment | Command or starting point | Status and purpose |
|---|---|---|
| Compiler test suite | `python -m pytest` | The full suite last passed 315 tests with 6 JEDI asset-related skips; after the `src/` move, 48 focused tests passed. |
| Trained CNN to RTL | `python main.py bench/cnn_digits/graph --output /tmp/rina-cnn.v` |  Emits functional Verilog from the extracted model. |
| Extract the CNN checkpoint | `python bench/cnn_digits/extract_graph.py bench/cnn_digits/models/cnn_digits.keras /tmp/rina-cnn-graph` | Extracts graph and weights; compile them with `python main.py /tmp/rina-cnn-graph --output /tmp/rina-cnn.v`. |
| CNN RTL against Keras | `python -m evaluation.fold_cnn_keras 256 2,4,36` | Compares spatial and folded RTL with the trained model. The smaller `4 2` smoke test passed for all four inputs. |
| CNN with additional operators | `python -m evaluation fold_cnn_ops_keras` | Checks the included CNN-ops model against emitted RTL. |
| LUT-activation network | `python -m evaluation fold_lut_keras` |  Checks the included trained LUT-activation model against emitted RTL. |
| DA CNN and LUT variants | `python -m evaluation fold_cnn_keras_da fold_cnn_ops_keras_da fold_lut_keras_da` | Exercises distributed-arithmetic emission against the Keras models. |
| Synthetic folding | `python -m evaluation fold_synthetic` | Compares synthetic designs with a reference and checks folding invariance. |
| CNN folding | `python -m evaluation fold_cnn fold_cnn_ops` | Compares spatial and folded CNN implementations. |
| Alkaid kernel emission | `python -m evaluation carve_emit` | Checks emitted per-lane RTL against the Alkaid reference interpreter. |
| Transformer and Linformer | `python -m evaluation fold_transformer fold_linformer` | Checks spatial versus folded RTL using included kernels. These are seeded, untrained models, so this tests folding invariance rather than accuracy against a trained model. |
| DA transformer and Linformer | `python -m evaluation fold_transformer_da fold_linformer_da` | Checks the distributed-arithmetic variants and their equivalence. |
| JEDI p16 against Keras | `python -m evaluation fold_network_keras_p16 fold_network_da_p16` | The checkpoint and extracted graph are included; runs can be expensive. |
| JEDI p16 neuron tiling | `python -m evaluation fold_neurons_p16` | Exercises dense-tail neuron-tiling verification. |
| Structural JEDI IR walkthrough | `python main.py tests/fixtures/jedi_p8x3f --emit sketch --qint-profile proxy --output /tmp/rina-jedi-sketch.v` | Traverses NN-, Op-, Arch- and RTL-IR; the resulting sketch is **not functional RTL**. |
| JEDI p8 folding | `python -m evaluation fold_network fold_network_keras fold_network_da` | **Inputs present.** The full graph was extracted from the trained checkpoint; some evaluation checks may require additional generated artifacts. |
| JEDI p8 Keras/Alkaid/RTL comparisons | `python -m evaluation correctness correctness_py rtl` | **Ready after artifact generation.** Run the generation script below; these three checks have passed on this port. |
| Formal equivalence | `python -m evaluation fold_equiv` | **Ready; verified.** The packaged SymbiYosys, Yosys and Z3 toolchain proved the configured folding scenarios, including padded cases. |
| FPGA synthesis and area/latency studies | Scripts under `bench/`, including `bench/run_synthesis.py` and the JEDI benchmark | **Additional setup needed:** the relevant synthesis toolchain and, for some results, vendor-specific FPGA tools. |

### Prepare the JEDI p8 benchmark

The trained checkpoint and extracted graph are included. To regenerate the
graph from the checkpoint, run:

```bash
python bench/jedi_linear_official/extract_graph.py \
  'bench/jedi_linear_official/models/3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras' \
  bench/jedi_linear_official/graph_p8x3f
```

This recreates the graph used by the JEDI benchmark scripts and related tests.
It does not create all Alkaid or Graphite artifacts needed by the three-way
and RTL comparison checks.

### Generate the JEDI evaluation artifacts

The trained checkpoints and extracted graphs are included. The larger Alkaid
and Graphite output projects are generated locally and ignored by Git:

```bash
./scripts/generate-jedi-artifacts.sh
python -m evaluation --tier evaluation
```

The script converts the p8 and p16 checkpoints with Alkaid and emits the p8
Graphite RTL project used by the three-way and RTL checks. Existing completed
outputs are reused; incomplete output directories cause the script to stop so
they can be inspected. The generated artifacts depend on the installed tool
versions; keep the small model inputs and configuration in version control and
regenerate the derived projects when needed.

### Interpreting results

Inspect each check's **PASS, FAIL, SKIP or ERR** outcome. A zero exit status
from the battery driver does not establish that every check ran successfully:
skips do not fail the run. Failed checks and abnormal exit codes do fail it.
The driver writes logs to `evaluation/results/`. Some checks replace generated
files or rebuild work directories under benchmark `out/` directories, so
preserve results you want to keep before rerunning them.

The committed result files and original research documents describe Arunima's
historical runs; they are comparison points, not claims that every result has
been reproduced with this port. See [evaluation/README.md](evaluation/README.md)
for the original battery and [README.upstream.md](README.upstream.md) for the
original research description. Those documents may refer to the old separate
Python environments and files that were not copied, including generated
artifacts, unrelated upstream examples, and an external paper.
