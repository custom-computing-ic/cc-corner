# Simple ML lowering

This project demonstrates a small compiler pipeline using Loom for task
orchestration and Graphite for graph schemas and rewriting. It builds a Keras
model with two Dense layers, imports it into a layer-level intermediate
representation (NN-IR), and lowers it to a primitive-operation representation
(OP-IR). Both representations are validated during the run.

## Setup and run

From this directory, create and activate the project environment:

```bash
conda env create -f environment.yml
conda activate simple-ml-lowering
./run-main.sh
```

The environment installs Heterograph from Conda and Loom, Graphite, and
TensorFlow from pip. The schema contract adapter is included in this example;
no other CC Corner package or sibling checkout is required.

Alternatively, run `python main.py` in the activated environment. The shell
script preloads the Conda `libstdc++` and filters specific TensorFlow startup
messages about unavailable CUDA drivers; the example disables GPU use.

A successful run prints the outcome of each schema check, followed by the
per-stage contract results:

```text
Checking NN-IR schema...
NN-IR schema check succeeded.
Checking OP-IR schema...
OP-IR schema check succeeded.
{'import': {'valid-NN-IR': True}, 'lower': {'valid-OP-IR': True}}
```

## Pipeline and validation

`main.py` creates a Loom `Workbench` for `LoweringFlow`. The flow constructs
its tasks and executes these stages:

1. `ImportKerasTask` converts the Keras model into a Graphite graph with
   `Input`, `Dense`, `Parameter`, and `Output` vertices, and indexed data and
   parameter edges. `nn_ir.py` defines the NN-IR schema and an acyclicity rule.
2. A Loom `Verifier` runs `GraphSchemaContract(NN_IR)` on the import result.
   The local `schema_contract.py` adapter calls Graphite schema validation and converts
   its errors to Loom contract failures.
3. `LowerDenseTask` uses Graphite's `GraphProcessor` to rewrite each Dense
   vertex into `MatMul → BiasAdd → Activation`, retyping its parameters as
   `Weight` and `Bias`. It rewrites one match per pass; Loom's `Flow.repeat()`
   runs the task until it reports no modification or reaches its limit.
4. A second verifier checks the resulting graph against `OP_IR`, defined in
   `op_ir.py`, including its vertex and edge properties and acyclicity rule.

Each check prints a message before it runs and reports success or failure.
On failure, the example prints the individual validation errors and re-raises
Loom's `ContractException`, stopping the flow. On success, the `FlowResult`
contains the graph, task results, and contract results in its metadata; the
entry point prints the contract pass/fail summary shown above.

A `FlowVariant` can configure the flow's repetition limit through the
Workbench. For example, with `LoweringFlow` and a Keras `model`:

```python
from loom.core import FlowVariant, Workbench

workbench = Workbench(LoweringFlow)
result = workbench.run(model, FlowVariant(configuration={"max_iterations": 3}))
```

For the supplied two-layer model, three passes allow two rewrites and a final
pass that confirms convergence. A lower limit can leave Dense vertices in the
graph, causing the OP-IR contract to reject the result.

## Tests

Install `pytest` in the environment and run:

```bash
python -m pytest test_workbench.py
```

The tests exercise a configured Workbench run and an incomplete lowering that
fails OP-IR validation, including its printed error details.
