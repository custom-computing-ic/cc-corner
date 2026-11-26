# IR reference

A per-IR functional tour of the Graphite stack: what each level represents, what
it checks, what it can compute or rewrite, and how it lowers onward. This is the
"what is this IR *for*" reference — for vertex schemas, structural rules, and the
worked example numbers, see the deep-dive in [ARCHITECTURE.md](ARCHITECTURE.md);
for a one-line-per-IR glance, see the table in the top-level [README](../README.md).

```
Keras model → NN-IR → Op-IR → Arch-IR (DAIS) → Verilog
                         │
                         └─ fold + schedule annotations (Op-IR optimizations, not IRs)
```

The stack follows a **minimal-IRs principle**: a level exists only if it changes the
*vertex set or edge structure*. Folding and scheduling annotate the *same* Op-IR
graph, so they are optimizations of Op-IR, not separate IRs.

---

## The framework — `ir_framework.py`, `preservations.py`

Every IR level is a **`Profile`** over a Heterograph `HGraph`. A profile bundles four
things for one level:

- **Schemas** — a Pydantic model per vertex kind, type-checking the vertex's pmap dict.
  All schemas share a `VertexCommon` base (lineage `provenance: int | None` + optional optimisation annotations) and the
  shared `QInt(signed, int_bits, frac_bits)` quantization type.
- **Rules** — plain functions checking what schemas can't: arity, acyclicity, port
  assignment, projection validity, width consistency.
- **Analyses** — read-only passes returning structured reports (`Profile.report(g)`
  runs validation + every analysis into one printable `FullReport`).
- **Rewrites** — graph→graph passes that must keep the graph conformant to the profile.

Cross-level transforms are **`Lowering`s**, gated four ways: input conforms to the
source profile, output conforms to the destination profile, the **preservation
invariants** hold between `(src_g, dst_g)`, and every emitted vertex carries a
`provenance` back-pointer. A buggy lowering raises rather than silently corrupting.

The four invariants (`preservations.py`): input element count, output element count,
per-output qint identity, and provenance threading. Element counts collapse the
tensor-vs-scalar mismatch — one Op-IR `Const[4,2]` (8 elements) matches 8 Arch-IR
scalar `Input` vertices.

---

## NN-IR — `nn_ir.py`

**Purpose:** the entry representation. A model imported from Keras/HGQ (via
`graph_import.py`) lands here as a layer graph.

- **A vertex is** one *layer*. **An edge is** dataflow between layers.
- **Vertex kinds:** `Input`, `Embedding` (per-particle Dense), `Dense`, `SumPool`,
  `BatchNorm`, `ReLU`, `Output`. Every vertex carries a per-layer `QInt`.
- **Represents:** small permutation-invariant per-particle networks (the JEDI-linear
  family) at the level a model author thinks in.
- **Validates:** arity, acyclicity, exactly one `Output`.
- **Analyses:** `layer_counts`, `count_params`, `quantization_summary`,
  `model_summary`, `bops_estimate`, `topology_kind`.
- **Rewrites:** `fold_batchnorm`, `drop_redundant_relu`.
- **Lowers to Op-IR** by layer expansion (`lower_nn_to_op.py`): each layer becomes its
  constituent tensor ops; `BatchNorm` must be folded away first.

## Op-IR — `op_ir.py`

**Purpose:** the primitive-op level, and the level where **folding and scheduling** are
applied.

- **A vertex is** one *elementary tensor op*, carrying its **output shape + qint**.
- **Vertex kinds:** `Const` (with `role`, e.g. input/weight), `MatMul`, `ActMatMul`,
  `Add`/`Sub`/`Mul`, `ReLU`, `UnaryLUT`, `SumReduce`/`MaxReduce`, `Output` (softmax and
  similar are decomposed into these primitives).
- **Represents:** the dataflow of the model with layers dissolved into ops but still
  tensor-valued (not yet scalarized).
- **Validates:** arity, acyclicity.
- **Analyses:** `op_counts`, `total_tensor_size`, `flop_estimate` (exact scalar
  mul/add count via role-based weight identification), `weight_memory`,
  `activation_memory`; plus the fold/schedule analyses below.
- **Folding (an Op-IR annotation, not an IR):** `fold_plan.annotate_folds(g, factor)`
  stamps an N/P/T policy onto each foldable vertex (`g.pmap[v]["fold"]`) and validates
  it in place. Companions: `fold_scheduler.py` (cycle-accurate schedule),
  `fold_dse.py` (area↔latency sweep, Pareto frontier, fold-to-fit),
  `fold_bind.py`/`fold_hardware.py` (lane binding, live ranges, register pressure,
  muxing), `alkaid_cost.py` (calibrated DA cost via Alkaid's `cmvm_solve`). Scheduling
  is the analogous `schedulers.annotate_schedule` annotation (`time_slot`).
- **Lowers to Arch-IR** by scalar expansion (`lower_op_to_arch.py`): each op explodes
  into per-scalar arithmetic vertices and reduction trees.

## Arch-IR — `arch_ir.py`

**Purpose:** the distributed-arithmetic optimization target. Modeled after da4ml's
DAIS.

- **A vertex is** a *single scalar value* in a fully-unrolled, SSA-form, combinational
  dataflow graph. **An edge** between binary ops carries `port: 0|1`.
- **Vertex kinds:** `Input` (with `buf_idx`), `Const` (with `value`), `AddSub` (with
  `sign ∈ {±1}` and `shift` — the DA hallmark `port0 + sign·port1·2^shift`),
  `AddConst`, `Mul`, `ReLU`, `Quantize`, `Lookup`. Outputs are **graph-level
  projections** (`g.pmap["arch"]["outputs"]`), not vertices.
- **Represents:** the design as pure scalar arithmetic — the form on which a
  distributed-arithmetic solver reasons. Alkaid's DA machinery operates as a substrate
  *within* this level of the Graphite stack (priced via `arch_to_alkaid.py` /
  `alkaid_cost.py`), not as a parallel IR.
- **Validates:** arity, acyclicity, binary-port assignment, output-projection validity.
- **Analyses:** `op_counts`, `da_potential`, `dataflow_depth`, `width_distribution`,
  `fanout_distribution`, `parallelism_profile`, `weight_reuse`.
- **Emits Verilog** — Arch-IR is the hand-off point. The real path is the Alkaid
  bridge (`arch_to_alkaid.py`: Arch-IR → Alkaid `CombLogic` → Verilog via Alkaid's
  RTL backend, DA-optimised and bit-exact), plus the Graphite emitter for folded
  designs. A legacy debug pseudo-Verilog path (`lower_arch_to_rtl.py` →
  `verilog_emit.py`) also exists; it is a debug view, not a stack IR.

---

## Where to read next

- [ARCHITECTURE.md](ARCHITECTURE.md) — vertex schemas, structural rules, lowering
  behavior, preservation semantics, and worked example numbers across the chain.
- [../README.md](../README.md) — setup, quick demos, the one-glance IR table, headline
  folding numbers.
- [../bench/jedi_linear_official/README.md](../bench/jedi_linear_official/README.md) —
  running the real JEDI-linear model through both Alkaid and Graphite, with the current
  measured and estimated numbers.
