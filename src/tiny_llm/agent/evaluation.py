# Compatibility shim: moved to tiny_llm.harness.eval.evaluation.
# Removed once every agent/ module has been migrated into harness/.

from ..harness.eval.evaluation import (  # noqa: F401
    EvaluationCase,
    EvaluationCheck,
    EvaluationReport,
    FileExpectation,
    ReceiptExpectation,
    ResultExpectation,
    evaluate_run,
)
