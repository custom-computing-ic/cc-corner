"""Adapt Graphite schema validation to Loom contracts."""

from loom.core import Contract, ContractResult


class GraphSchemaContract(Contract):
    """Accept a task result when its output conforms to a Graphite schema."""

    def __init__(self, schema):
        super().__init__(name=f"valid-{schema.name}")
        self.schema = schema

    def evaluate(self, result):
        report = self.schema.validate(result.output)
        return ContractResult(
            passed=report.ok,
            output=result.output,
            failures=[str(issue) for issue in report.errors],
            metrics={"errors": len(report.errors), "issues": len(report.issues)},
        )
