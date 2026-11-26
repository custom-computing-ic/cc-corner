"""Build the example Keras model and import it into NN-IR."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from tensorflow import keras
from tensorflow.keras.layers import Dense

from import_keras_task import ImportKerasTask
from loom.core import ContractException, Flow, FlowResult, Verifier, Workbench
from schema_contract import GraphSchemaContract

from nn_ir import NN_IR
from op_ir import OP_IR
from lower_dense_task import LowerDenseTask

def build_keras_model(input_dim=16, hidden=32, output=10, batch_size=2):
    """Build the two-layer Keras model used by the lowering example."""
    inp = keras.Input(shape=(input_dim,), batch_size=batch_size, name="input")
    x = Dense(hidden, activation="relu", name="dense_1")(inp)
    out = Dense(output, activation="softmax", name="dense_2")(x)
    return keras.Model(inputs=inp, outputs=out, name="keras_dense")


def check_schema(verifier, result, name):
    """Report a schema check while preserving Loom's contract failure."""
    print(f"Checking {name} schema...", flush=True)
    try:
        checks = verifier.verify(result)
    except ContractException as error:
        print(f"{name} schema check failed.", flush=True)
        for contract_name, result in error.failures.items():
            for issue in result.failures:
                print(f"  {contract_name}: {issue}", flush=True)
        raise
    print(f"{name} schema check succeeded.", flush=True)
    return checks


class LoweringFlow(Flow):
    """Import and lower a Keras graph through the NN-IR and OP-IR stages."""

    def __init__(self, *, max_iterations=1000):
        super().__init__(name="keras-to-op-ir", max_iterations=max_iterations)
        self.import_model = ImportKerasTask(self)
        self.lowering = LowerDenseTask(self)
        self.source_verifier = Verifier([GraphSchemaContract(NN_IR)])
        self.target_verifier = Verifier([GraphSchemaContract(OP_IR)])

    def execute(self, model) -> FlowResult:
        import_result = self.import_model.execute(model)
        source_contracts = check_schema(self.source_verifier, import_result, "NN-IR")
        graph = import_result.output
        lower_result = self.repeat(self.lowering, graph)
        target_contracts = check_schema(self.target_verifier, lower_result, "OP-IR")
        return FlowResult(
            output=graph,
            modified=lower_result.modified,
            metadata={
                "contract_results": {
                    "import": source_contracts,
                    "lower": target_contracts,
                },
            },
            task_results={"import": import_result, "lower": lower_result},
        )


if __name__ == "__main__":
    model = build_keras_model()
    workbench = Workbench(LoweringFlow)
    result = workbench.run(model)
    print({
        stage: {name: check.passed for name, check in checks.items()}
        for stage, checks in result.metadata["contract_results"].items()
    })
