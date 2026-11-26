"""
The compiler's IR framework layer, built on the graphite package.

`graphite` (pkg ``graphite-ir``, github.com/custom-computing-ic/graphite) is
the graph-IR framework: ``GraphSchema`` (pydantic models per vertex/edge kind
discriminated by a top-level ``_type``, structural rules, validation),
``GraphProcessor`` (AQL match/rewrite), and the ``Contract``/``Verifier``
acceptance layer. This module adds what a *compiler* needs on top of it and
graphite deliberately does not provide:

  - analyses:      read-only passes that emit a Report
  - rewrites:      graph -> graph passes auto-revalidated by ``optimize``
  - Lowering:      cross-IR transforms gated on src/dst conformance AND
                   preservation invariants (element counts, qints,
                   provenance threading) between (src_g, dst_g)

Each "IR level" is a ``Profile`` — a graphite ``GraphSchema`` subclass carrying
the analysis/rewrite registries. All properties live in graphite's flat layout:
``pmap[v] = {"_type": kind, ...fields}``, ``pmap[edge] = {"_type": kind,
...}``, ``pmap["_type"] = <profile name>``. Annotation namespaces (``fold``,
``sched``) are declared optional fields on the vertex models they attach to.

``Issue``/``Severity``/``ValidationReport`` are graphite's own classes,
re-exported so every rule and preservation module keeps one import point.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Literal
from pydantic import BaseModel, Field
from heterograph import HGraph

from graphite import GraphSchema, Issue, Severity, ValidationReport

__all__ = [
    "Profile", "Lowering", "DataEdge", "stamp",
    "VertexCommon", "VertexLineage", "VertexAnnotations",
    "Issue", "Severity", "ValidationReport",
    "AnalysisReport", "FullReport",
    "Rule", "Analysis", "Rewrite", "Preservation",
]


# ---------- shared schema base ----------------------------------------------

class VertexLineage(BaseModel):
    """WHERE A VERTEX CAME FROM. `None` on hand-built (root) graphs; an int
    after any lowering, referencing the source-graph vertex this one came from.

    Needed because our lowerings CREATE vertices, so identity is not preserved
    structurally (unlike a rewrite that keeps its operands in place, e.g.
    graphite's LowerDenseTask example) — and schema conformance cannot replace
    it: a graph lowered with all weights dropped, or a whole layer deleted,
    still validates. Only this thread makes "same program?" checkable.

    This is not bookkeeping — it is the join key the compiler binds trained
    weights through (`op vertex -> provenance -> nn layer vertex -> layer name
    -> kernel`; see `ir.graph_import.weights_by_fold_vertex` and
    `stamp_values_on_op_consts`), the key `optimisation.regions` names fold
    regions by, and what `preservation.structural.preserve_provenance` checks
    to catch a lowering that silently drops or invents a vertex.

    Lineage is deliberately NOT value: `ir.arch._op_key` excludes it from the
    CSE signature, so two otherwise-identical ops still hash equal.
    """
    provenance: int | None = None


class VertexAnnotations(BaseModel):
    """OPTIONAL OPTIMISATION ANNOTATIONS — not lineage, not value.

    Written by the Op-IR optimisation passes (`annotate_folds`,
    `annotate_schedule`, dense-tail tiling) and by the emit bridge. Declared
    here so every vertex schema accepts them uniformly under `extra="forbid"`.
    """
    fold: dict | None = None          # temporal-fold annotation (Op-IR optimisation)
    sched: dict | None = None         # schedule annotation (Op-IR optimisation)
    neuron_fold: dict | None = None   # dense-tail tiling annotation
    qiv: list | None = None           # value-interval hint threaded to the emit bridge


class VertexCommon(VertexLineage, VertexAnnotations):
    """The optional fields every IR vertex schema carries: lineage +
    annotations. Vertex schemas inherit this so both are type-checked
    everywhere uniformly.

    (Was `WithProvenance`, which named only one of the two halves and read as
    lineage bookkeeping bolted onto every vertex.)
    """


class DataEdge(BaseModel):
    """Default edge kind: dataflow, optionally ported (multi-input ops)."""
    type_: Literal["data"] = Field(alias="_type")
    port: int | None = None


def stamp(g: HGraph, profile: "Profile") -> HGraph:
    """Stamp Loom's bookkeeping props: graph-level ``_type`` and a default
    ``data`` kind on every unkinded edge. Called at the construction gates
    (import, lowering, rewrite) so producers never hand-maintain them."""
    g.pmap["_type"] = profile.name
    for e in g.edges:
        g.pmap[e].setdefault("_type", "data")
    return g


# ---------- reports ----------------------------------------------------------

@dataclass
class AnalysisReport:
    name: str
    profile: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        """Metric name/value rows under an analysis header."""
        rows = "\n".join(f"  {k}: {_fmt(v)}" for k, v in self.metrics.items())
        return f"analysis '{self.name}' on {self.profile}\n{rows}"


@dataclass
class FullReport:
    """Validation + every analysis on one IR, in one printable bundle."""
    profile: str
    validation: ValidationReport
    analyses: dict[str, AnalysisReport] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True iff the underlying validation passed."""
        return self.validation.ok

    def __str__(self) -> str:
        """Boxed validation + per-analysis dump for one IR."""
        out = []
        out.append("=" * 72)
        out.append(f" {self.profile} — full report")
        out.append("=" * 72)
        out.append(str(self.validation))
        if self.analyses:
            out.append("")
            for name, ar in self.analyses.items():
                out.append(str(ar))
                out.append("")
        return "\n".join(out).rstrip()


def _fmt(v):
    """Compact rendering of dicts/lists used inside metrics."""
    if isinstance(v, dict):
        if len(v) <= 12:
            return v
        return f"{{...{len(v)} entries...}}"
    if isinstance(v, list):
        if len(v) <= 12:
            return v
        return f"[...{len(v)} entries...]"
    return v


# ---------- profile ---------------------------------------------------------

Rule         = Callable[[HGraph], list[Issue]]
Analysis     = Callable[[HGraph], dict[str, Any]]
Rewrite      = Callable[[HGraph], HGraph]
Preservation = Callable[[HGraph, HGraph], list[Issue]]


@dataclass
class Profile(GraphSchema):
    """One level of the IR ladder: a Loom GraphSchema + graphite's registries.

    Inherited from GraphSchema: ``name``, ``graph`` (optional graph-level
    model), ``vertex`` ({kind: model}, discriminated on ``_type``),
    ``edge`` ({kind: model}), ``rules``, and ``validate`` /
    ``new_graph`` / ``new_vertex`` / ``new_edge``.

    Added here:
        analyses: Named read-only passes HGraph -> metrics dict.
        rewrites: Named graph -> graph passes; auto-revalidated by
            ``optimize``.
    """
    analyses: dict[str, Analysis] = field(default_factory=dict)
    rewrites: dict[str, Rewrite]  = field(default_factory=dict)

    def analyze(self, name: str, g: HGraph) -> AnalysisReport:
        """Run a single named analysis (graph must conform first)."""
        rep = self.validate(g)
        if not rep.ok:
            raise RuntimeError(f"cannot analyze: graph does not conform to {self.name}\n{rep}")
        if name not in self.analyses:
            raise KeyError(f"no analysis named {name!r} in profile {self.name}")
        metrics = self.analyses[name](g)
        return AnalysisReport(name=name, profile=self.name, metrics=metrics)

    def report(self, g: HGraph) -> FullReport:
        """Validation + every registered analysis in one bundle. If
        validation fails, ``analyses`` is empty."""
        v_rep = self.validate(g)
        if not v_rep.ok:
            return FullReport(profile=self.name, validation=v_rep)
        analyses = {
            name: AnalysisReport(name=name, profile=self.name, metrics=fn(g))
            for name, fn in self.analyses.items()
        }
        return FullReport(profile=self.name, validation=v_rep, analyses=analyses)

    def optimize(self, name: str, g: HGraph) -> HGraph:
        """Run a named within-profile rewrite, with auto-revalidation.
        A buggy rewrite raises instead of silently corrupting the graph."""
        if name not in self.rewrites:
            raise KeyError(f"no rewrite named {name!r} in profile {self.name}")
        new_g = stamp(self.rewrites[name](g), self)
        rep = self.validate(new_g)
        if not rep.ok:
            raise RuntimeError(f"rewrite '{name}' broke {self.name} conformance:\n{rep}")
        return new_g


# ---------- lowering (cross-profile) ----------------------------------------

@dataclass
class Lowering:
    """One cross-profile transformation (e.g. NN-IR -> Op-IR).

    Gated four ways: (1) input conforms to ``src``; (2) ``fn`` produces a
    new HGraph; (3) output conforms to ``dst``; (4) every preservation
    invariant holds between (input, output). Any failure raises
    RuntimeError with the full issue report.
    """
    name: str
    src: Profile
    dst: Profile
    fn:  Callable[[HGraph], HGraph]
    preservations: list[Preservation] = field(default_factory=list)

    def run(self, g: HGraph) -> HGraph:
        rep = self.src.validate(g)
        if not rep.ok:
            raise RuntimeError(f"lowering '{self.name}': input does not conform to {self.src.name}:\n{rep}")
        new_g = stamp(self.fn(g), self.dst)
        rep = self.dst.validate(new_g)
        if not rep.ok:
            raise RuntimeError(f"lowering '{self.name}': output does not conform to {self.dst.name}:\n{rep}")
        all_pres_issues: list[Issue] = []
        for check in self.preservations:
            all_pres_issues += check(g, new_g)
        if all_pres_issues:
            head = f"lowering '{self.name}': {len(all_pres_issues)} preservation issue(s)"
            body = "\n".join(f"  {i}" for i in all_pres_issues)
            raise RuntimeError(f"{head}\n{body}")
        return new_g
