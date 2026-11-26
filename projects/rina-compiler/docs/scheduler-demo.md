# Scheduler demonstrator — design doc

> **Status (2026-07-27): implemented, then restructured.** Open question §1
> below ("separate profile, or annotation pass?") was originally decided as
> *separate profile* (Sched-IR) — and later reversed by the minimal-IRs
> principle: scheduling, like folding, is now an **Op-IR optimization**
> (`schedulers.annotate_schedule`, `OP_IR.optimize("schedule", g)`; the
> `sched_ir.py` profile + `lower_op_to_sched.py` lowering were removed).
> The algorithms, causality validation, and analyses described here survive
> unchanged in `schedulers.py`. Kept as the design-history record.

A small first scheduler: add explicit time-slot annotations to an existing graphite IR, with both an unconstrained ASAP variant and a resource-constrained list-scheduling variant, and a demo run showing the throughput-area trade-off on the synthetic JEDI graph.

This is the **first concrete step** towards the graphite mission — the Alkaid (FPL '26) paper's stated future work:

> "In the future, we plan to combine Alkaid with the XLS IR backend and its stateful concurrent process abstraction to support **scheduling**, processing-element reuse and throughput-area trade-offs for larger models, while preserving Alkaid's arithmetic-level optimizations within each pipeline."

This demo realises the **scheduling** word, leaving folding/binding and the ALIR ↔ Arch-IR bridge to subsequent demos. See [`alkaid-architecture.md`](alkaid-architecture.md) for what Alkaid does and doesn't already do here — short version: pipelining lives in codegen, not in any IR, and there is no notion of cycle assignment or resource constraints anywhere in the Alkaid stack today.

## Goals

In priority order:

1. **Express scheduling as a first-class IR transformation** in the graphite framework — Pydantic-validated, preservation-invariant-checked, analysed via the standard `Profile.report()` surface.
2. **Show throughput-area trade-off** — run the demo at two operating points and observe latency change as resource caps tighten.
3. **Connect the demo to graphite's mission** — close the loop on "why we built the multi-IR substrate in the first place" by showing it can carry a concrete optimisation Alkaid doesn't have today.

Non-goals for this demo:

- Generating actual time-multiplexed RTL (that requires PE binding + muxing, which belongs to a Hardware-IR demo).
- Interfacing with real Alkaid kernels via the ALIR ↔ Arch-IR bridge (separate work).
- Beating any prior scheduler on quality of result. A simple ASAP + list scheduler is enough to *prove the substrate*.

## Substrate

- **heterograph** — the underlying typed property-graph library (Imperial CCG). Every IR is a Profile over an `HGraph`.
- **graphite** — the IR framework (`ir_framework.py`): Profile, Lowering, VertexCommon, preservation invariants, validation + analyses + rewrites per IR.
- **Op-IR** — primitive tensor ops with output shape + qint (defined in `op_ir.py`). The vertex set we'll schedule.

The Op-IR is the right level for a first scheduler because:

- Vertices are tensor ops, not scalars. Scheduling at Arch-IR (scalar SSA) is the eventual target but produces N×bigger graphs (1241 Arch-IR vertices vs 22 Op-IR for the synthetic JEDI demo). Op-IR keeps the demo readable.
- Each Op-IR vertex has a well-defined op type (MatMul, Add, ReLU, SumReduce, Const, Output) — clear resource-class buckets.
- Lowering Op→Arch can carry the schedule down to scalar level later via provenance.

## Design — Sched-IR

A parallel-namespace IR over the same vertex set as Op-IR. The graph topology is identical; only the per-vertex pmap dict gains a `sched` namespace with the schedule annotation.

### Vertex schema

```python
# graphite/sched_ir.py (to be added)
from typing import Literal
from pydantic import Field
from ir.framework import Profile, Issue, Severity, VertexCommon

NS = "sched"


class ScheduledOp(VertexCommon):
    op_type: Literal["Const", "MatMul", "Add", "ReLU", "SumReduce", "Output"]
    time_slot: int = Field(ge=0)
    # Optional binding hint for downstream Hardware-IR (deferred):
    # resource_class: Literal["mul", "add", "relu", "reduce", "wire"] | None = None
```

The `op_type` Literal matches Op-IR's set exactly (parallel-namespace constraint). `time_slot ≥ 0` is the schedule.

### Profile

```python
SCHED_IR = Profile(
    name="Sched-IR",
    namespace=NS,
    vertex_models={k: ScheduledOp for k in
                   ["Const", "MatMul", "Add", "ReLU", "SumReduce", "Output"]},
    rules=[rule_arity, rule_acyclic, rule_topo_order],
    analyses={
        "schedule_length":           ana_schedule_length,
        "time_slot_histogram":       ana_time_slot_histogram,
        "resource_usage_per_slot":   ana_resource_usage_per_slot,
        "weight_reuse_under_folding": ana_weight_reuse_under_folding,
    },
    rewrites={
        # future: "to_alap": rewrite_to_alap,
        # future: "reschedule_for_resource": rewrite_resource_aware,
    },
)
```

### Rules

`rule_arity` and `rule_acyclic` are inherited from Op-IR (the vertex set is unchanged). The new rule:

```python
def rule_topo_order(g: HGraph) -> list[Issue]:
    """Edges must respect time order: time_slot[src] < time_slot[dst]."""
    issues = []
    for s, t in g.edges:
        ts_s = g.pmap[s].get(NS, {}).get("time_slot")
        ts_t = g.pmap[t].get(NS, {}).get("time_slot")
        if ts_s is None or ts_t is None:
            continue
        if ts_s >= ts_t:
            issues.append(Issue(
                Severity.ERROR, f"edge ({s},{t})",
                f"time_slot[{s}]={ts_s} must be < time_slot[{t}]={ts_t}"
            ))
    return issues
```

This is the schedule-validity invariant. Any scheduling algorithm that produces a Sched-IR graph must satisfy it; the Profile's `validate()` raises with a structured Issue report if it doesn't.

### Analyses

| Name | What it returns |
|---|---|
| `schedule_length` | `max(time_slot) + 1` — total cycle count |
| `time_slot_histogram` | `dict[int, dict[op_type, count]]` — what runs in each slot |
| `resource_usage_per_slot` | `dict[int, dict[resource_class, count]]` — peak parallelism per cycle |
| `weight_reuse_under_folding` | `mean(uses_of_const / 1)` aggregated per Const-typed vertex; >1 means weights are reused across cycles |

## Lowering — Op-IR → Sched-IR

`Lowering(src=OP_IR, dst=SCHED_IR, fn=<algorithm>)` with the standard four-way gate (src conformance, fn, dst conformance, preservation invariants).

The lowering preserves the **vertex set and edge set exactly** — only the pmap gains a `sched` namespace entry. So preservation is straightforward:

| Invariant | What it checks for Sched-IR |
|---|---|
| `preserve_input_count` | Same input vertices |
| `preserve_output_count` | Same output vertices |
| `preserve_qint_at_outputs` | qint is unchanged (we don't modify Op-IR's pmap, just add a namespace) |
| `preserve_provenance` | Sched vertex i has `provenance = i` (identity) |

A new invariant worth adding (`preserve_op_type`): the `op_type` Literal at each vertex must match Op-IR's. Cheap and catches schema confusion.

## Algorithms

### (a) ASAP — As Soon As Possible

```python
def asap_schedule(g: HGraph) -> dict[int, int]:
    """Returns {vertex_id: time_slot}. Pure topological recursion."""
    slot = {}
    for v in topo_order(g):
        preds = list(g.preds(v))
        slot[v] = 0 if not preds else 1 + max(slot[u] for u in preds)
    return slot
```

Unconstrained baseline. Schedule length = depth of the dataflow graph. Every Op-IR vertex runs in its earliest possible cycle. This is the **closest analogue to what Alkaid currently emits** — fully unrolled, every op gets its own hardware, no reuse — but expressed as a schedule rather than implicit in codegen.

### (b) Resource-constrained list scheduling

```python
def list_schedule(g: HGraph, caps: dict[str, int]) -> dict[int, int]:
    """List scheduling with per-resource-class capacity caps.

    caps: {"mul": int, "add": int, "relu": int, "reduce": int, "wire": int|None}

    Wire-only ops (Const, Output) have no resource bucket — always schedulable.
    """
    ready = [v for v in g.vertices if not list(g.preds(v))]
    scheduled = {}
    slot = 0
    while ready or len(scheduled) < len(g.vertices):
        used = {k: 0 for k in caps}
        next_ready = []
        for v in ready:
            cls = resource_class(g, v)
            if cls is None or used[cls] < caps[cls]:
                scheduled[v] = slot
                if cls is not None:
                    used[cls] += 1
            else:
                next_ready.append(v)
        # promote successors whose preds are all scheduled into next_ready
        ...
        slot += 1
        ready = next_ready + newly_ready
    return scheduled
```

Caps tighter than the unconstrained peak → some vertices defer to later slots → schedule lengthens. The classic latency-vs-area trade-off.

Resource classes (initial mapping):

| Op-IR `op_type` | Resource class | Cost rationale |
|---|---|---|
| `MatMul` | `mul` | A MatMul Op-IR vertex is a tensor multiply — for the demo, count one per vertex. Real binding would expand each MatMul to K×N scalar muls, but that's Hardware-IR's job. |
| `Add` | `add` | One adder |
| `SumReduce` | `add` | A SumReduce of N inputs is N-1 adds; for the demo, charge one `add` unit per SumReduce vertex (or expand later) |
| `ReLU` | `relu` | One ReLU unit |
| `Const` | (none) | Constants are wires / ROM lookups; never on the critical path of a scheduler |
| `Output` | (none) | Graph-level marker; not a hardware op |

## Demo plan

### Input

The existing `synthetic_jedi.build_synthetic_jedi()` → `keras_to_nn_ir` → `NN_IR.optimize('fold_batchnorm')` → `lower_nn_to_op` → Op-IR. That gives us 22 Op-IR vertices for n=4 particles / f=3 features (per the current README numbers).

### Runs

| Run | `caps` | Expected `schedule_length` |
|---|---|---|
| Unconstrained ASAP | (no caps applied) | Equal to Op-IR dataflow depth (~6 in the synthetic demo) |
| Generous (no folding) | `{"mul": 8, "add": 16, "relu": 4, "reduce": 2}` | Same as ASAP — caps not binding |
| Moderate folding | `{"mul": 2, "add": 4, "relu": 1, "reduce": 1}` | Longer; some MatMuls/Adds serialise |
| Heavy folding | `{"mul": 1, "add": 1, "relu": 1, "reduce": 1}` | Maximum serialisation — schedule length ≈ vertex count |

The demo emits a table of `(caps, schedule_length, peak_parallelism_per_slot, total_cycles)` and saves it as `/tmp/scheduler_demo_results.json`.

### Verification

Pytest cases in `tests/test_sched_ir.py`:

1. **Schema valid** — ScheduledOp Pydantic schema rejects negative time_slot.
2. **Topo invariant** — `rule_topo_order` catches a hand-crafted backward edge.
3. **ASAP gives schedule_length == dataflow depth** for a small hand-built graph.
4. **List scheduling respects caps** — for `caps={"mul": 1}` on a graph with 4 MatMuls, no slot has more than 1 MatMul.
5. **List scheduling is no shorter than ASAP** — monotonicity sanity check.
6. **All preservation invariants pass** on Op→Sched lowering for the synthetic JEDI graph.

## Files to add

```
graphite/
├── sched_ir.py             # Profile, schemas, rules, analyses
├── lower_op_to_sched.py    # Lowering(src=OP_IR, dst=SCHED_IR, ...)
├── schedulers/
│   ├── __init__.py
│   ├── asap.py             # asap_schedule
│   └── list_scheduling.py  # list_schedule (with resource_class helper)
├── demo/
│   └── demo_scheduler.py   # End-to-end demo
└── tests/
    └── test_sched_ir.py    # 6 cases per "Verification" above
```

Approximate size: ~200 lines of code + ~100 lines of tests + a few hundred lines of demo / analyses. Self-contained — touches no existing files.

## Open design questions

1. **Sched-IR as a separate profile, or as an annotation pass on Op-IR?** Two viable shapes:
   - *Separate profile* (this doc): cleaner preservation story, explicit lowering, but the vertex set is duplicated.
   - *Annotation pass*: a `Rewrite` on Op-IR that adds the `sched` namespace in place, no new profile. Less ceremonious but the schedule isn't surfaced to the Profile system. The framework's `Lowering` machinery is built around "src and dst are different Profiles"; trying to model in-place annotation as a Lowering is awkward.
   - **Default for the demo:** separate profile. Revisit if it feels excessive.

2. **Where do resource constraints live?** Three options:
   - (a) Passed as a parameter to the lowering's `fn`. Simple; the Sched-IR graph doesn't remember the constraints.
   - (b) Tagged on the Profile at construction. Profile is a static description though; constraints feel dynamic.
   - (c) A separate `ScheduleConfig` object passed alongside `src_g, dst_g` everywhere. Most general; most ceremony.
   - **Default for the demo:** (a). Lift to (c) if multiple schedulers grow.

3. **Granularity of the resource cost.** Each Op-IR MatMul → one "mul" unit is coarse. A 2×3 @ 3×4 MatMul is really 8 scalar muls. The next iteration of this demo should either (i) split Op-IR MatMuls before scheduling, or (ii) use a "weighted" capacity model. The latter is closer to how list scheduling actually works in compilers (per-cycle "issue width" not "per-resource count").

4. **Critical-path-aware ordering.** Pure list scheduling without priority hits the FIFO trap on diamond-shaped DAGs. The standard fix is to weight ready-queue insertion by *distance to the deepest sink* (longest-path heuristic). Worth adding as a `priority='longest_path'` option once basic list scheduling works.

5. **What does this demo NOT teach about Alkaid kernels?** Alkaid kernels are themselves directed acyclic combinational graphs at the ALIR / Arch-IR level. Scheduling at that fine grain is what `latency_cutoff` does heuristically in Alkaid's codegen today. The Op-IR demo here is one level coarser — scheduling whole tensor ops, not scalar ops. The eventual graphite scheduler probably needs both granularities, with Alkaid kernels as leaf "macro-ops" inside a coarse-grained schedule. This demo is the coarse half.

## Success criteria — for this design doc → implementation transition

Implementation is "done enough" when:

- `pytest tests/test_sched_ir.py` is green (6 cases above).
- `python demo/demo_scheduler.py` produces the 4-run trade-off table and writes `/tmp/scheduler_demo_results.json`.
- `SCHED_IR.report(sched_g)` runs cleanly and reports `schedule_length`, `time_slot_histogram`, `resource_usage_per_slot`, `weight_reuse_under_folding`.
- All four standard preservation invariants pass on the Op→Sched lowering.

When that's green, **the next demo** is: thread time_slot down to Arch-IR via the Op→Arch lowering's provenance, and emit a `Hardware IR` with PE binding metadata (resource_class + bound_pe_id + live_range per vertex). At that point we have the substrate for the throughput-area DSE the Alkaid paper's future-work paragraph describes.

## Pointers

- **Mission framing:** see `wiki/projects/graphite.md` in the research-wiki for the full statement of the Alkaid future-work mapping.
- **Pipeline diagram for the IRs:** [`../mindmap/pipeline.md`](../mindmap/pipeline.md) + PNG.
- **Existing IR descriptions:** [`ARCHITECTURE.md`](ARCHITECTURE.md) — particularly the "Adding a new profile / lowering" sketch, which already shows the bare-bones Sched profile this doc fleshes out.
- **Companion notes:** [`alkaid-usage.md`](alkaid-usage.md), [`alkaid-architecture.md`](alkaid-architecture.md).
