"""
RTL-IR profile.

Final layer. Each Arch-IR vertex maps 1:1 to an RTL primitive (with bit-width
derived from `qint`); Arch-IR's graph-level output projections are realised as
explicit `Port(direction='out')` vertices.

Vertex types:
    Logic(kind, width, latency)   compute primitive
        kinds: mul, addsub, addconst, relu, quantize, lookup
    Reg(kind, width)              register
        kinds: const, pipe
    Port(direction, width)        module boundary signal

Single implicit clock domain. No explicit clock/reset wiring (deferred);
gate-level decomposition is also out of scope (see README).

All RTL-IR data lives under pmap key 'rtl'.
"""
from typing import Literal
from pydantic import BaseModel, Field
from heterograph import HGraph
from ir.framework import Profile, Issue, Severity, VertexCommon, DataEdge


# ---------- vertex schemas --------------------------------------------------

class LogicProps(VertexCommon):
    op_type: Literal["Logic"] = Field(alias="_type")
    kind: Literal["mul", "addsub", "addconst", "relu", "quantize", "lookup"]
    width: int = Field(gt=0)
    latency: int = Field(ge=0)


class RegProps(VertexCommon):
    op_type: Literal["Reg"] = Field(alias="_type")
    kind: Literal["const", "pipe"] = "const"
    width: int = Field(gt=0)


class PortProps(VertexCommon):
    op_type: Literal["Port"] = Field(alias="_type")
    direction: Literal["in", "out"]
    width: int = Field(gt=0)


# ---------- structural rules ------------------------------------------------

LOGIC_ARITY = {"mul": 2, "addsub": 2, "addconst": 1, "relu": 1, "quantize": 1,
               "lookup": 1}


def _vp(g: HGraph, v: int) -> dict:
    """The 'rtl' pmap slice of vertex ``v`` (empty dict if absent)."""
    return g.pmap[v]


def rule_arity(g: HGraph) -> list[Issue]:
    """Each Logic/Reg/Port vertex must match its kind's fan-in/fan-out contract."""
    out = []
    for v in g.vertices:
        p = _vp(g, v)
        op = p.get("_type")
        in_n  = len(g.in_vx(v))
        out_n = len(g.out_vx(v))
        if op == "Logic":
            want = LOGIC_ARITY.get(p.get("kind"))
            if want is not None and in_n != want:
                out.append(Issue(Severity.ERROR, f"vertex {v}",
                                 f"Logic(kind={p['kind']}) needs {want} inputs, has {in_n}"))
            if out_n < 1:
                out.append(Issue(Severity.ERROR, f"vertex {v}",
                                 f"Logic must drive at least one consumer"))
        elif op == "Reg":
            kind = p.get("kind", "const")
            if kind == "const" and in_n != 0:
                out.append(Issue(Severity.ERROR, f"vertex {v}",
                                 f"Reg(const) must have 0 inputs, has {in_n}"))
            if kind == "pipe" and in_n != 1:
                out.append(Issue(Severity.ERROR, f"vertex {v}",
                                 f"Reg(pipe) must have 1 input, has {in_n}"))
        elif op == "Port":
            d = p.get("direction")
            if d == "in" and (in_n != 0 or out_n < 1):
                out.append(Issue(Severity.ERROR, f"vertex {v}",
                                 f"Port(in) needs 0 inputs and >=1 consumers, got in={in_n}, out={out_n}"))
            if d == "out" and (in_n != 1 or out_n != 0):
                out.append(Issue(Severity.ERROR, f"vertex {v}",
                                 f"Port(out) needs 1 input and 0 consumers, got in={in_n}, out={out_n}"))
    return out


def rule_acyclic(g: HGraph) -> list[Issue]:
    """The RTL netlist must be a DAG — flag any combinational cycle."""
    color = {v: 0 for v in g.vertices}
    def dfs(v):
        """Three-colour DFS; returns True once a back-edge is found."""
        color[v] = 1
        for u in g.out_vx(v):
            if color[u] == 1: return True
            if color[u] == 0 and dfs(u): return True
        color[v] = 2
        return False
    for v in g.vertices:
        if color[v] == 0 and dfs(v):
            return [Issue(Severity.ERROR, "graph", "cycle detected")]
    return []


def rule_port_width_match(g: HGraph) -> list[Issue]:
    """Ports are the module boundary — their widths must match what drives /
    is driven by them. (Internal wire widths follow source.width and are not
    expected to equal sink.width: a Logic block's declared `width` is its
    output width, possibly different from its inputs.)"""
    out = []
    for v in g.vertices:
        p = _vp(g, v)
        if p.get("_type") != "Port":
            continue
        if p.get("direction") == "out":
            ins = list(g.in_vx(v))
            if ins:
                src_w = _vp(g, ins[0]).get("width")
                if src_w is not None and src_w != p["width"]:
                    out.append(Issue(Severity.ERROR, f"vertex {v}",
                                     f"Port(out) width={p['width']} but driven by width={src_w}"))
    return out


# ---------- analyses --------------------------------------------------------

def analysis_resource_count(g: HGraph) -> dict:
    """Tally Logic (by kind), Reg, Port(in/out), and wire counts."""
    logic_by_kind: dict[str, int] = {}
    regs = 0
    ports_in = ports_out = 0
    for v in g.vertices:
        p = _vp(g, v)
        op = p.get("_type")
        if op == "Logic":
            logic_by_kind[p["kind"]] = logic_by_kind.get(p["kind"], 0) + 1
        elif op == "Reg":
            regs += 1
        elif op == "Port":
            if p["direction"] == "in":  ports_in  += 1
            else:                        ports_out += 1
    return {
        "logic_by_kind": logic_by_kind,
        "logic_total":   sum(logic_by_kind.values()),
        "regs":          regs,
        "ports_in":      ports_in,
        "ports_out":     ports_out,
        "wires":         len(g.edges),
    }


def analysis_critical_path_latency(g: HGraph) -> dict:
    """Longest accumulated Logic.latency to any output Port, in cycles."""
    visited = set()
    order: list[int] = []
    def dfs(v):
        """Post-order DFS; ``order`` ends up reverse-topological."""
        visited.add(v)
        for u in g.out_vx(v):
            if u not in visited: dfs(u)
        order.append(v)
    for v in g.vertices:
        if v not in visited: dfs(v)
    order.reverse()
    lat: dict[int, int] = {}
    for v in order:
        p = _vp(g, v)
        own = p.get("latency", 0) if p.get("_type") == "Logic" else 0
        ins = g.in_vx(v)
        lat[v] = own + (max(lat[u] for u in ins) if ins else 0)
    out_ports = [v for v in g.vertices
                 if _vp(g, v).get("_type") == "Port"
                 and _vp(g, v).get("direction") == "out"]
    return {
        "critical_path_cycles": max((lat[v] for v in out_ports), default=0),
        "latency_at_outputs":   {v: lat[v] for v in out_ports},
    }


def analysis_total_bits(g: HGraph) -> dict:
    """Sum of driver widths over all wires — a raw interconnect-bit proxy."""
    total = 0
    for s, t in g.edges:
        w = _vp(g, s).get("width", 0)
        total += w
    return {"total_wire_bits": total}


def analysis_dsp_estimate(g: HGraph) -> dict:
    """Rough DSP-block count for FPGA targets. Xilinx DSP48 handles up to
    18x18 signed multiplication in 1 block; wider muls cost more.
    Very rough cost model — real synthesis is more nuanced."""
    dsps = 0
    by_band: dict[str, int] = {}
    for v in g.vertices:
        p = _vp(g, v)
        if p.get("_type") != "Logic" or p.get("kind") != "mul":
            continue
        w = p["width"]
        if w <= 18:
            cost = 1; band = "<=18"
        elif w <= 36:
            cost = 4; band = "19-36"
        else:
            cost = 9; band = ">36"
        dsps += cost
        by_band[band] = by_band.get(band, 0) + 1
    return {"dsp_count_estimate": dsps, "muls_by_width_band": by_band}


def analysis_lut_estimate(g: HGraph) -> dict:
    """Rough LUT count for combinational logic. Cost per kind is approximate;
    real synthesis varies by FPGA family."""
    luts = 0
    by_kind: dict[str, int] = {}
    for v in g.vertices:
        p = _vp(g, v)
        if p.get("_type") != "Logic":
            continue
        kind = p["kind"]; w = p["width"]
        if   kind == "addsub":   cost = w
        elif kind == "addconst": cost = w
        elif kind == "mul":      cost = (w * w) // 2     # if not on DSP
        elif kind == "relu":     cost = w
        elif kind == "quantize": cost = 0                # bit drop
        else:                    cost = w
        luts += cost
        by_kind[kind] = by_kind.get(kind, 0) + cost
    return {"lut_count_estimate": luts, "luts_by_kind": by_kind}


def analysis_pipeline_balance(g: HGraph) -> dict:
    """Variance of latency across paths to outputs. High variance => unbalanced
    pipeline; balancing requires inserting Reg(pipe) on shorter paths."""
    visited = set(); order: list[int] = []
    def dfs(v):
        """Post-order DFS; ``order`` ends up reverse-topological."""
        visited.add(v)
        for u in g.out_vx(v):
            if u not in visited: dfs(u)
        order.append(v)
    for v in g.vertices:
        if v not in visited: dfs(v)
    order.reverse()
    lat: dict[int, int] = {}
    for v in order:
        p = _vp(g, v)
        own = p.get("latency", 0) if p.get("_type") == "Logic" else 0
        ins = g.in_vx(v)
        lat[v] = own + (max(lat[u] for u in ins) if ins else 0)
    out_lats = [lat[v] for v in g.vertices
                if _vp(g, v).get("_type") == "Port"
                and _vp(g, v).get("direction") == "out"]
    if not out_lats:
        return {"min_latency": 0, "max_latency": 0, "spread": 0, "balanced": True}
    return {
        "min_latency": min(out_lats),
        "max_latency": max(out_lats),
        "spread":      max(out_lats) - min(out_lats),
        "balanced":    max(out_lats) == min(out_lats),
    }


# ---------- profile bundle --------------------------------------------------

RTL_IR = Profile(
    name="RTL-IR",
    edge={"data": DataEdge},
    vertex={
        "Logic": LogicProps,
        "Reg":   RegProps,
        "Port":  PortProps,
    },
    rules=[rule_arity, rule_acyclic, rule_port_width_match],
    analyses={
        "resource_count":           analysis_resource_count,
        "critical_path_latency":    analysis_critical_path_latency,
        "total_bits":               analysis_total_bits,
        "dsp_estimate":             analysis_dsp_estimate,
        "lut_estimate":             analysis_lut_estimate,
        "pipeline_balance":         analysis_pipeline_balance,
    },
    rewrites={},
)
