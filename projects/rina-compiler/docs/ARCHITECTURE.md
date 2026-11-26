# RINA architecture

RINA is the ML-to-FPGA compiler. Graphite is the reusable graph-IR framework
that supplies schemas and contracts; Loom supplies task/pipeline orchestration;
Alkaid supplies arithmetic optimisation and kernel RTL generation.

## End-to-end flow

```text
trained HGQ2/Keras model
        |
        | bench extractor: graph.json + kernels.npz
        v
      NN-IR
        |  lower/nn_to_op.py
        v
      Op-IR  <--- folding + scheduling annotations / DSE
        |  lower/op_to_arch.py
        v
     Arch-IR <--- verified scalar rewrites
        |
        +----------------------+-----------------------+
        |                      |                       |
        | Alkaid kernel emit   | lower/arch_to_rtl.py | spec emitter
        v                      v                       v
 folded functional RTL     RTL-IR sketch       folded functional RTL
```

The functional output paths are the Alkaid-backed emitters in
`optimisation/network_op.py` and `optimisation/network.py`. The Arch-to-RTL
lowering and `emit/verilog.py` provide a structural inspection path; their
output contains placeholders and is not the production accelerator backend.

`compiler_pipeline.CompilerPipeline` expresses these stages as Loom tasks.
Graphite `GraphSchemaContract` verifiers gate the pipeline endpoints, while
RINA's `Lowering` objects validate each internal boundary and its preservation
conditions.

## Representation levels

### NN-IR (`ir/nn.py`)

One vertex represents a model layer. The vocabulary includes inputs, dense and
per-particle embedding layers, convolution, max/average pooling, flattening,
sum pooling, addition, batch normalisation, ReLU/LeakyReLU, unary LUT
activations, softmax, and output markers.

The importer in `ir/graph_import.py` constructs NN-IR from the extraction dump
and carries the learned fixed-point formats. Shape inference is intentionally
duplicated in `ir/nn.py`, `lower/nn_to_op.py`, and
`preservation/structural.py`; the three copies are a maintenance contract and
must remain identical.

### Op-IR (`ir/op.py`)

One vertex represents a tensor operation. Important operations include
`Const`, `MatMul`, `ActMatMul`, `Add`, `ReLU`, `SumReduce`, `MaxReduce`,
`Gather`, `Quantize`, `UnaryLUT`, and `Output`.

`Gather` is a wiring view, not arithmetic. It represents convolution and pool
windows, flattening, repeated indices, and constant-zero convolution padding.
It lowers by scalar aliasing and can therefore add no Arch-IR vertices.

Folding and scheduling live here as annotations on the same graph. They are
optimisations, not separate IR levels:

```python
from optimisation.plan import annotate_folds
from optimisation.schedulers import annotate_schedule

g = annotate_folds(g, factor=4)
g = annotate_schedule(g, algorithm="asap")
```

The fold planner records the logical extent `N`, physical lanes `P`, and
temporal steps `T = ceil(N/P)`. Spatially non-uniform per-lane quantisers are
not folded because sharing one lane implementation would change the learned
function.

### Arch-IR (`ir/arch.py`)

Arch-IR is scalar, combinational SSA. Its vertices include `Input`, `Const`,
`AddSub`, `AddConst`, `Mul`, `ReLU`, `Quantize`, and `Lookup`. Graph-level
metadata records input shifts, output projections, and constant-matrix regions
eligible for Alkaid's distributed-arithmetic optimisation.

Arch-IR owns the verified structural rewrite family: constant-add fusion,
constant folding, global common-subexpression elimination, algebraic
identities/sparsity elimination, and dead-code elimination. These passes can
shrink the intermediate graph substantially, but Alkaid's optimiser subsumes
their hardware effect on the production emit path.

### RTL-IR (`ir/rtl.py`)

RTL-IR is the structural inspection representation produced by
`lower/arch_to_rtl.py`. It is useful for schema and lowering work, but it is
not the source of the production, simulatable accelerator RTL.

## Production emission

RINA has two Alkaid-backed assembly paths:

- `optimisation/network_op.py` segments a folded Op-IR graph into an `OpPlan`,
  asks Alkaid to emit the per-segment kernels, and assembles the general folded
  network. This is the path used for CNN, LUT, transformer, and Linformer work.
- `optimisation/network.py` assembles the extraction-spec JEDI family and
  remains independently covered by trained-model oracle tests.

Both paths build the stateful machinery Alkaid kernels do not provide: fold
FSMs, lane feeders, holding registers, padding masks, reduction boundaries,
broadcast/rejoin glue, and fixed-point conversion at graph cuts.

Distributed-arithmetic optimisation is delegated to Alkaid. RINA guards known
semantic hazards: wrap-prone quantisers are quarantined, and heterogeneous DA
output shifts are aligned through the explicit I/O map rather than treated as
one uniform bus format.

## Correctness hierarchy

RINA uses several distinct gates. Passing a lower tier does not imply a higher
tier:

1. **Schema conformance** checks metadata and structural legality.
2. **Lowering preservation** checks input/output counts, output fixed-point
   formats, provenance, and stage-specific structural invariants.
3. **Fold invariance** compares spatial and folded RTL for the same emitter.
4. **Trained-model oracles** compare emitted RTL with Keras or Alkaid's faithful
   fixed-point interpreter.
5. **Formal checks** prove selected fold-wrapper properties for all inputs.

Fold invariance is deliberately not treated as absolute correctness: two
fold factors can reproduce the same systematic quantisation or assembly bug.

## Optimisation and design-space exploration

`optimisation/` contains the fold policy, region discovery, scheduling,
binding, hardware metadata, emission, and joint DSE. The principal trade-offs
are:

- fold factor / physical lane count;
- Alkaid distributed-arithmetic optimisation;
- kernel pipeline cutoff;
- output-neuron tiling; and
- replication.

Particle/spatial folding and output-neuron tiling act on different axes.
Distributed arithmetic removes constant-weight multipliers, but it cannot
replace activation-by-activation multipliers in attention.

## Environment boundary

The split Python environments are part of the architecture:

- the Heterograph environment runs Graphite, Loom, RINA IR work, tests, and
  orchestration;
- the Alkaid environment runs Alkaid, HGQ2, Keras, extraction, and kernel
  emission.

RINA crosses the boundary using JSON-on-stdin workers and temporary NumPy
files. Code must not assume both dependency stacks can be imported into one
interpreter.

## Verification commands

```bash
# model-free compiler tests
~/anaconda3/envs/heterograph/bin/python -m pytest -q

# named trained-model and RTL gates
~/anaconda3/envs/heterograph/bin/python -m evaluation --list
~/anaconda3/envs/heterograph/bin/python -m evaluation
```

The complete evaluation battery is intentionally much slower than the unit
suite because it emits and simulates real RTL.
