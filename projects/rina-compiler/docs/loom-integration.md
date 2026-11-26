# How Graphite uses Loom

[Loom](https://github.com/custom-computing-ic/loom) (pkg `loom-workflow`,
v0.3.0) provides the domain-neutral orchestration layer: **`loom.core`**
(Task/Pipeline/Contract/Verifier). Its `loom.graphite` subpackage is the
*packaging slot* for the graph-IR framework — a sketch of the intended
surface. **The canonical graphite framework is the `graphite/` package in
this repository**: seeded from that sketch, evolved here, and imported into
Loom (graphite -> loom), not the reverse. `loom.agent` exists upstream and
is unused here by decision.

The `graphite` package carries both the schema/rewrite core (`GraphSchema`,
`GraphProcessor`, match strategies, `GraphSchemaContract`) and the layers
this project adds on top of it: `Profile` (schema + analyses/rewrites with
auto-revalidating `optimize`), the cross-IR `Lowering` gate with
preservation invariants, and `stamp()`. The compiler in this repo is the
example that consumes it; the only Loom import left is `loom.core`.

Graphite's IR machinery (`ir/framework.py`'s `Profile`) was built around the
same idea: pydantic models per vertex kind, structural rules, a validation
report. This branch (`loom-integration`) rebuilds that layer **natively on**
Loom: `Profile` *is* a Loom `GraphSchema` subclass, every graph lives in Loom's
flat property layout (`pmap[v] = {"_type": kind, ...}`), and validation is
Loom's `GraphSchema.validate` — including its stricter `extra="forbid"` check,
which now audits every annotation key instead of ignoring extras. Loom itself
is never modified.

Verified against **Loom v0.3.0** (`59c108b`, pkg `loom-workflow`): the full pytest suite is green
on the migrated tree, and the Keras-anchored battery oracle re-verifies the
compiled hardware bit-exactly.

## The division of labour

| Layer | Owner | What |
|---|---|---|
| Graph substrate | Heterograph | `HGraph`, property maps, viewers |
| Schema + validation | **graphite** (this repo, canonical) | `GraphSchema` (pydantic `_type`-discriminated models), structural rules, `ValidationReport` |
| Match/rewrite engine | **graphite** (this repo, canonical) | `GraphProcessor` (AQL select/rewrite), match strategies |
| Orchestration + verification | **Loom** (`loom.core`) | `Task`, `Pipeline`, `Contract`, `Verifier` |
| IR definitions | graphite | NN-IR, Op-IR, Arch-IR, RTL-IR vertex models + rules |
| Cross-IR lowerings + preservation | graphite (`graphite.profile`) | `Lowering` gates: conform → transform → conform, plus preservation invariants (element counts, output qint, provenance threading) |
| Analyses, rewrites, optimize, fold/schedule | graphite | registered per-Profile; folding/scheduling are Op-IR temporal optimisations |
| Emit + verification battery | graphite | Alkaid-backed emitters; bit-exact oracles, fold-invariance gates |

Note the fifth row: published Loom has **no cross-IR preservation layer** —
`GraphSchemaContract` validates a graph against one schema, but the invariants
a lowering must preserve *between* schemas (and the provenance to audit them)
are graphite's `Lowering`/`preservation/` machinery, layered on top.

## What exists on this branch

### The native migration (all four IRs)

`Profile` (in `ir/framework.py`) subclasses `loom.graphite.GraphSchema` and adds only
what Loom deliberately does not provide: the analyses/rewrites registries with
auto-revalidating `optimize`, printable reports, and the cross-IR `Lowering`
gate with preservation invariants. Loom's `Issue`/`Severity`/
`ValidationReport` are re-exported from `ir.framework` so rule and
preservation modules keep one import point.

All four IRs (NN, Op, Arch, RTL) register their pydantic vertex models
directly on the schema, discriminated by a top-level `_type` (the old
`op_type` field carries `Field(alias="_type")`). Annotation namespaces
(`fold`, `sched`, `neuron_fold`, `qiv`) are declared optional fields — they
survive `extra="forbid"` because they are *declared*, which turns Loom's
strict validation into an audit of annotation hygiene. The Arch-IR
graph-level program stays under the graph key `"arch"`.

A framework `stamp()` helper sets the graph-level `_type` and defaults every
unkinded edge to `"data"`; it is called at the three construction gates
(importer, `Lowering.run`, `optimize`), so producers never hand-maintain
Loom's bookkeeping props.

The interim `ir/loom_bridge.py` + feasibility spike from the first step of
this branch are **deleted** — the layout they bridged is now the native one.
The layout mapping they implemented, for reference:

| | graphite (namespaced) | Loom (flat) |
|---|---|---|
| vertex kind | `pmap[v]["nn"]["op_type"]` | `pmap[v]["_type"]` |
| vertex fields | `pmap[v]["nn"][...]` | `pmap[v][...]` (top-level) |
| edge kind | (property-less at NN level) | `pmap[(s,t)]["_type"]` (required) |
| graph kind | — | `pmap["_type"] = schema name` |


## The compiler as a Loom Pipeline (`compiler_pipeline.py`)

The whole compiler is now also expressible as one `loom.core.Pipeline`
instance — the "compiler as an example that uses the framework" shape:

```
CompilerPipeline slots:
  import -> lower-nn-op -> fold -> schedule -> lower-op-arch
         -> [optimize-arch] -> lower-arch-rtl -> emit-verilog
```

Each slot is a thin `Task` wrapper over the existing, battery-certified
stage — orchestration shape, not behavior. Endpoint schemas (NN-IR after
import, RTL-IR before emit) are `GraphSchemaContract` verifiers and hard
gates (`ContractException`); every in-between boundary keeps its full
`Lowering` gate (schema both sides + preservation invariants) inside its
Task. Stage outputs ride in `PipelineResult.task_results`, so a downstream
Contract can see any intermediate graph. Slots are overridable through the
task-factory registry (`tests/test_compiler_pipeline.py` demonstrates an
override and a contract rejecting a corrupted stage) — that registry is the
joint an agent experiment would use, currently unused by decision.

## Mapping graphite onto the Loom concepts

- **The compiler = a `Pipeline`** — realized in `compiler_pipeline.py`
  (above): the stages as registered task slots, ordinary Python as the
  orchestration.
- **One bounded concern = a `Task`**: a lowering, the fold or schedule
  annotator, the rewrite chain, an emit stage. Fixed-point behavior comes
  from `Pipeline.repeat(task, value)`.
- **Acceptance = `Contract`s, aggregated by a `Verifier`** (which *raises*
  `ContractException` on failure — contracts are hard gates). Graphite's
  wider verification ladder is deliberately graded — schema validity <
  self-consistency (fold-invariance) < trained-model bit-exactness — and
  graphite has a documented case (the DA `out_shifts` bug) where the middle
  tier passes on wrong hardware, which is exactly why the strong tier
  exists. The battery rows are the strong tier; `GraphSchemaContract` is
  the weak one.

Loom also ships `loom.agent` (editable task slots + an agent loop). The
task-factory registry in `CompilerPipeline` is the joint it would use;
by decision it is currently unused.

## Migration status

**Done (this branch): the full native migration, all four IRs at once,
current with Loom v0.3.0, plus the compiler as a Pipeline.**
Profile is a GraphSchema; every graph is flat-layout; the bridge is deleted;
the whole pytest suite is green and the Keras-anchored battery gates
re-verify the compiled hardware bit-exactly. Zero Loom modifications.

`main` deliberately does not carry Loom; everything happens on this branch
until the migration earns the merge.
