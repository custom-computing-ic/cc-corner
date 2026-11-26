# Alkaid — usage notes

A practitioner's view of [Alkaid](https://github.com/calad0i/alkaid) — install, the three entry points, the CLI, the plugin system, and what we've verified on macOS arm64 so far. Companion to [`alkaid-architecture.md`](alkaid-architecture.md).

Alkaid is a domain-specific compiler for **static-dataflow kernels → RTL/HLS**. It sits at the same abstraction niche as hls4ml / FINN / fpgaConvNet but replaces their template-based approach with an arithmetic-centric SSA IR called **ALIR**, which supports both ML and non-ML kernels (sorting networks, histograms, custom dataflow) in the same flow. See [paper](https://github.com/calad0i/alkaid) (FPL '26).

The graphite project's relationship to Alkaid: Alkaid generates *combinational kernels*; graphite is the scheduling / folding / DSE layer above them, per the Alkaid paper's stated future-work paragraph. So learning to drive Alkaid is a prerequisite for the [`scheduler-demo.md`](scheduler-demo.md) work.

## Install

### Binary wheel (preferred)

PyPI ships wheels for **Linux x86_64** and **macOS arm64**, Python 3.10–3.14. Runtime deps are just `numpy>=1.26.4` and `quantizers>=1,<2`.

```bash
python3.13 -m venv ~/.venvs/alkaid
~/.venvs/alkaid/bin/pip install --upgrade pip
~/.venvs/alkaid/bin/pip install alkaid
```

That's it. The macOS arm64 wheel is ~890 KB and pulls numpy + quantizers; no C++ compiler involved.

### Source build (only if no wheel for your platform)

Requires Python ≥ 3.10, NumPy ≥ 2 in the build env, `meson-python ≥ 0.13.1`, and a C++20 compiler with OpenMP. The build wraps several C++ subprojects via meson (nanobind, nlohmann_json, xsimd, xtensor, xtl).

```bash
git clone https://github.com/calad0i/alkaid.git
pip install ./alkaid
# Editable install — note --no-build-isolation is required so meson-python's
# in-place rebuild hooks work
pip install --no-build-isolation -e '.[tests]'
```

### Optional extras

- `pip install alkaid[docs]` — Sphinx docs deps
- `pip install xls-python` — required if using the XLS backend (also bundled in `[tests]`)
- `pip install hgq2` (imports as `hgq`) — HGQ Keras 3 layers for quantization-aware models. **Caveat:** see "Plugin gap" below.
- `pip install keras tensorflow` — to use the Keras tracer plugin path

### Sim/synth toolchain

Alkaid generates RTL / HLS source but doesn't ship simulators or synthesisers. To exercise the full validation loop:

- **Verilator** (for `RTLModel.compile()` + `.predict()` — bit-exact sim against the Python reference). `brew install verilator` on macOS.
- **GHDL** (for the VHDL flavour — chained into Verilator).
- **Vivado / Vitis HLS** (for AMD/Xilinx synth). Linux only in practice; not on macOS.
- **Quartus** (for Altera/Intel synth).

For graphite work on macOS, Verilator is enough to validate generated kernels; Vivado will live on the Imperial cluster.

## The three entry points

### 1. Functional API — symbolic tracing in pure NumPy

Build the kernel against a symbolic `FVArrayInput` and let the tracer record the IR:

```python
import numpy as np
from alkaid.trace import FVArrayInput, trace
from alkaid.trace.ops import einsum, quantize, relu
from alkaid.codegen import RTLModel

W = np.random.randint(-2**7, 2**7, (4, 5, 6)) / 2**7

def kernel(inp):
    inp = quantize(inp, 1, 7, 0)         # ALWAYS quantize before non-trivial ops
    out = relu(inp)
    out = quantize(out @ inp.transpose(), 1, 10, 2)
    return einsum('ijk,ij->ik', W, out)  # CMVM optimization fires here

inp = FVArrayInput((4, 5))
out = kernel(inp)
comb = trace(inp, out)
rtl = RTLModel(comb, '/tmp/rtl', flavor='verilog', latency_cutoff=5)
rtl.write()    # writes a full Vivado/Quartus-ready project
# rtl.compile()        # needs Verilator
# rtl.predict(data_inp)  # bit-exact inference via the compiled emulator
```

**Hard rule:** every value must be explicitly quantized before participating in arithmetic. Skip the `quantize(...)` call and intermediate bitwidths grow unboundedly via affine-arithmetic propagation, producing unsynthesisable Verilog (this is by design — see [`alkaid-architecture.md`](alkaid-architecture.md) §ALIR).

### 2. Framework plugins — Keras / Torch / HGQ

For models already expressed in Keras 3 or PyTorch, the `trace_model` shortcut handles the replay:

```python
import keras
from alkaid.converter import trace_model
from alkaid.trace import trace
from alkaid.codegen import RTLModel

# Build (or load) a Keras model
inp = keras.Input((4, 5))
out = keras.layers.Dense(6)(inp)
model = keras.Model(inp, out)

# Replay the model on symbolic tensors
sym_inp, sym_out = trace_model(model)
comb = trace(sym_inp, sym_out)
RTLModel(comb, '/tmp/rtl', flavor='verilog').write()
```

For HGQ2 models the same API works *if* the second-level plugin is registered — see "Plugin gap" below.

### 3. Serialised ALIR — load and re-emit

Every `RTLModel.write()` / `HLSModel.write()` saves the post-optimisation ALIR as `<output>/model/comb.json.gz`. That artefact is the canonical persistence format and can be re-fed to the CLI later:

```bash
alkaid convert /path/to/comb.json.gz /tmp/new_out --flavor vitis
```

Useful for: archiving a compile result, doing DSE over codegen options without re-tracing, sharing IR between machines, and (for graphite) bridging into the ALIR ↔ Arch-IR translator.

## CLI

```bash
alkaid convert <model> <out_dir> [--flavor {verilog,vhdl,vitis,hlslib,oneapi}] [options]
alkaid report <project_dir> [--sort-by <metric>]
```

Inputs `<model>` can be:
- `*.keras`, `*.h5` — Keras / HGQ-Keras model files (calls `keras.models.load_model`)
- `*.json`, `*.json.gz` — serialised ALIR

Key options:
- `--flavor` — output backend (default `verilog`)
- `--latency-cutoff N` — pipeline stage budget per stage (auto-stages)
- `--n-stages N` — force exactly N pipeline stages (overrides `latency-cutoff`)
- `--clock-period` — for the analytical perf model
- `--part-name` — FPGA part for the Vivado project TCL

`alkaid report` reads a written project and prints the analytical perf model's cost + latency.

## Backend flavours

| Flavor | Output | Notes |
|---|---|---|
| `verilog` | Verilog-2005 + Vivado/Quartus TCL + SDC/XDC | Platform-agnostic; verilator-friendly |
| `vhdl` | VHDL-2008 + Vivado/Quartus TCL + SDC/XDC | Sim via GHDL→Verilator chain |
| `vitis` | Header-only C++ with `ap_types` | AMD/Xilinx Vitis HLS |
| `hlslib` | Header-only C++ with `ac_types` | Intel HLS |
| `oneapi` | Header-only C++ with oneAPI DPC++ | Intel oneAPI |
| `xls` | Verilog via XLS IR translator | Experimental; requires `xls-python` |

`verilog` and `vhdl` support both `CombLogic` (combinational kernel) and `Pipeline` (with `latency_cutoff` or `n_stages`). HLS flavours support `CombLogic` only.

## Plugin system

### Top-level plugins — `alir_tracer.plugins`

Alkaid discovers top-level model tracers from this entry-point group. Built-in registrations (from `pyproject.toml`):

```toml
alir_tracer.plugins.alkaid = "alkaid.converter.example:ExampleALIRTracer"
alir_tracer.plugins.keras  = "alkaid.converter.builtin.keras.main:KerasALIRTracer"
alir_tracer.plugins.torch  = "alkaid.converter.builtin.torch.main:TorchALIRTracer"
```

The active plugin is chosen by `type(model).__module__.split('.', 1)[0]` (e.g. `keras.Model` → `keras` tracer) unless overridden with `trace_model(..., framework='...')`.

### Second-level plugins — `alkaid_keras` / `alkaid_torch`

These let third-party libraries register **layer-level handlers** for layer types Alkaid doesn't ship by default. The contract: a zero-argument callable that imports modules with class-creation side effects, registering subclasses of `ReplayOperationBase` (in `alkaid.converter.builtin.keras.layers._base`).

Each handler binds a layer class via `handles = (LayerType,)`, the metaclass registers it into `_registry[LayerType] = handler`, and the tracer dispatches on exact class identity.

Built-in handlers cover: `Dense`, `EinsumDense`, `Conv*`, `BatchNorm`, `ReLU`, `MaxPool`, `AveragePool`, common image preprocessing, and standard `keras.ops`.

### HGQ integration — resolved in HGQ2 0.1.9

The smoke test on `hgq2 0.1.8` found that the second-level plugin entry point wasn't registered, so any `.keras` file containing HGQ layers (`QDense`, `QEinsumDense`, `QMaxPool1D`, ...) hard-asserted in Alkaid's tracer:

```
AssertionError: ('hgq', 'keras') not found in plugins: []
```

**`hgq2 0.1.9` (released and verified locally) ships the missing entry point** under `hgq._alkaid_keras_plugin:register`. Upgrade with:

```bash
pip install -U 'hgq2>=0.1.9'
python -c "from importlib.metadata import entry_points; \
           print(list(entry_points(group='alkaid_keras')))"
# -> [EntryPoint(name='hgq', value='hgq._alkaid_keras_plugin:register', group='alkaid_keras')]
```

Verified end-to-end on the actual paper models:

- HGQ docs example from `getting_started.md`: 353 ALIR ops, 17,157 predicted LUTs.
- **JEDI-linear 8 particles × 16 features (perm-inv, val acc 73.91%): 72,794 predicted LUTs vs paper Table I's 72k → ~1% match**, latency 14 cycles, bit-exact validation 0 mismatches over 655,360 samples.
- See [`bench/jedi_linear_official/`](../bench/jedi_linear_official/) for the full sweep of trained checkpoints from `calad0i/JEDI-linear`'s `official_models.tar.gz`.

## What's verified on macOS arm64 (this session)

Setup: macOS Darwin 24, Apple Silicon, Python 3.13.12 (Homebrew arm64), venv at `~/.venvs/alkaid/`, alkaid 0.7.1 binary wheel.

| Path | Status | Output location (smoke test) |
|---|---|---|
| `pip install alkaid` (binary wheel) | ✓ green | `~/.venvs/alkaid/lib/python3.13/site-packages/alkaid/` |
| Functional API trace → Verilog (4-stage pipeline) | ✓ green | `/tmp/alkaid_smoke/rtl/` |
| CLI `alkaid convert *.json.gz --flavor verilog` | ✓ green | `/tmp/alkaid_smoke/cli_out/` |
| CLI `alkaid convert *.json.gz --flavor vitis` | ✓ green | `/tmp/alkaid_smoke/cli_vitis/` |
| CLI `alkaid report` | ✓ green | `cost=7880.56, latency=4 cycles` |
| Keras plugin trace on pure-Keras model | ✗ blocked | requires non-trivial wrapper for non-HGQ quantization |
| Keras plugin trace on HGQ model | ✓ green | resolved by `hgq2>=0.1.9` (registers `alkaid_keras` plugin); verified on getting-started example + JEDI-linear-shape arch |
| `RTLModel.compile()` (Verilator sim) | not tested | Verilator not installed locally |
| Synthesis (LUT/latency numbers) | not tested | Vivado not on macOS; deferred to Imperial cluster |

## hls4ml integration mode

Alkaid can plug into existing hls4ml flows as a *strategy provider*. For supported layers (`Dense`, `Conv*`, `EinsumDense`), enabling `Strategy=distributed_arithmetic` in the hls4ml config routes the CMVM portion through Alkaid's optimised HLS codegen while hls4ml handles the rest. Recommended path for `II>1` designs:

```python
from hls4ml.converters import convert_from_keras_model

model_hls = convert_from_keras_model(
    model,
    hls_config={'Model': {'Strategy': 'distributed_arithmetic', ...}, ...},
)
model_hls.write()
```

This isn't relevant to graphite directly (graphite operates above Alkaid kernels, not as a sibling to hls4ml), but worth knowing exists.

## Pointers

- **Paper:** Sun, Que, Danopoulos, Pierini, Luk, Spiropulu — *Alkaid: A Fast Compiler Framework for Static Dataflow Kernels to Hardware*. FPL '26.
- **Repo:** [calad0i/alkaid](https://github.com/calad0i/alkaid). LGPLv3.
- **Docs:** https://calad0i.github.io/alkaid/
- **Predecessor:** [calad0i/da4ml](https://github.com/calad0i/da4ml) — TRETS '25. Alkaid's `da4ml+` is the C++ port.
- **Demo target:** [calad0i/JEDI-linear](https://github.com/calad0i/JEDI-linear) — FPT '25.
- **Companion notes:** [`alkaid-architecture.md`](alkaid-architecture.md), [`scheduler-demo.md`](scheduler-demo.md).
