"""Exercise the lowering flow through Loom's current Workbench API."""

import importlib.util
import sys
from pathlib import Path

import pytest

from loom.core import ContractException, FlowVariant, Workbench

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
spec = importlib.util.spec_from_file_location("simple_ml_lowering_main", PROJECT / "main.py")
lowering = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lowering)
sys.path.remove(str(PROJECT))


def test_workbench_runs_configured_lowering_flow(capsys):
    workbench = Workbench(lowering.LoweringFlow)
    result = workbench.run(
        lowering.build_keras_model(),
        FlowVariant(configuration={"max_iterations": 3}),
    )

    assert capsys.readouterr().out.splitlines() == [
        "Checking NN-IR schema...",
        "NN-IR schema check succeeded.",
        "Checking OP-IR schema...",
        "OP-IR schema check succeeded.",
    ]
    assert result.task_results["lower"].metadata["iterations"] == 3
    assert result.task_results["lower"].metadata["converged"]
    assert result.output.pmap["_type"] == "OP-IR"
    assert not any(result.output.pmap[v].get("_type") == "Dense"
                   for v in result.output.vertices)
    assert all(check.passed for stage in result.metadata["contract_results"].values()
               for check in stage.values())


def test_workbench_propagates_contract_failure_for_incomplete_lowering(capsys):
    workbench = Workbench(lowering.LoweringFlow)
    with pytest.raises(ContractException) as failure:
        workbench.run(
            lowering.build_keras_model(),
            FlowVariant(configuration={"max_iterations": 1}),
        )
    assert "valid-OP-IR" in failure.value.failures
    output = capsys.readouterr().out
    assert "Checking OP-IR schema...\nOP-IR schema check failed.\n" in output
    issues = failure.value.failures["valid-OP-IR"].failures
    assert issues
    assert all(f"  valid-OP-IR: {issue}" in output for issue in issues)
