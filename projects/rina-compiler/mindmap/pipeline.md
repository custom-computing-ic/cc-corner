# Pipeline mind map

A single horizontal flow showing what each IR represents and what each
arrow does. Read it left to right.

```mermaid
flowchart LR
    K["<b>Keras model</b><br/>e.g. JEDI-linear<br/>(.h5 or built in code)"]:::ml
    NN["<b>NN-IR</b><br/>layer level<br/>Dense, ReLU, SumPool…"]:::ml
    OP["<b>Op-IR</b><br/>tensor primitives<br/>MatMul, Add, ReLU…"]:::ml
    AR["<b>Arch-IR</b><br/><i>scalar SSA</i><br/>DAIS-flavored<br/>Mul, AddSub, ReLU"]:::hw
    V["<b>Verilog</b><br/>design.v file"]:::hw

    K  -->|"Keras importer<br/>(static / dynamic)"| NN
    NN -->|"layer expansion"| OP
    OP -->|"<b>scalar expansion</b><br/>tensors → scalars"| AR
    AR -->|"emit (Alkaid backend<br/>+ folded emitter)"| V

    classDef ml fill:#e3f2fd,stroke:#1565c0,stroke-width:2px,color:#0d47a1
    classDef hw fill:#fff3e0,stroke:#ef6c00,stroke-width:2px,color:#e65100
```

## What lives in each box

| IR | What a vertex IS | Headline check |
|---|---|---|
| **NN-IR** | one *layer* (Dense, ReLU, SumPool, …) | shape and qint propagate; topology is a DAG |
| **Op-IR** | one *tensor op* (MatMul, Add, …) with output shape | weight Const has `role` — disambiguates MatMul operands |
| **Arch-IR** (DAIS) | one *scalar value* in fully-unrolled SSA | edge `port: 0\|1` for non-commutative ops; outputs are graph-level |

## What every arrow guarantees

Each arrow runs through `Lowering.run()`:

```
1. validate input  against source profile  (schema + structural rules)
2. transform                                (the lowering function)
3. validate output against destination profile
4. preservation invariants between input and output:
     - input element count preserved
     - output element count preserved
     - output qint preserved
     - every dst vertex has provenance pointing to a valid src vertex
```

Any failure raises with the full report. No silent corruption.
