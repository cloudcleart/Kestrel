"""Agent harness: protocol, tools, context, sessions, evaluation and branching.

Layering inside the harness (imports only point downward):

    branching / model_client
    eval            -> session, tools
    context         -> tools
    session, tools  -> protocol
    protocol
"""

from .branching import (
    BranchOutcome,
    KvPrefixGenerator,
    PrefixReuse,
    run_branch,
    select_branch,
)
from .context import CompactionResult, compact_completed_interactions
from .eval import (
    EvaluationCase,
    EvaluationCheck,
    EvaluationReport,
    FileExpectation,
    ReceiptExpectation,
    ResultExpectation,
    evaluate_run,
)
from .model_client import (
    generate_response,
    make_http_chat_generator,
    make_serving_generator,
)
from .protocol import (
    AgentError,
    FinalAction,
    ToolAction,
    build_system_prompt,
    initial_messages,
    parse_action,
)
from .session import (
    AgentCheckpoint,
    AgentEvent,
    AgentLimits,
    AgentRun,
    AgentStatus,
    ModelCheckpoint,
    create_checkpoint,
    inspect_checkpoint,
    resume_agent,
    resume_with_steering,
    run_agent,
    run_to_checkpoint,
)
from .tools import (
    ApprovalDecision,
    ArtifactRef,
    ArtifactStore,
    BoundedEvidenceWorkspace,
    EffectReceipt,
    ReceiptStore,
    ToolPolicy,
    Workspace,
)

__all__ = [
    "AgentCheckpoint",
    "AgentError",
    "AgentEvent",
    "AgentLimits",
    "AgentRun",
    "AgentStatus",
    "ApprovalDecision",
    "ArtifactRef",
    "ArtifactStore",
    "BoundedEvidenceWorkspace",
    "BranchOutcome",
    "CompactionResult",
    "EffectReceipt",
    "EvaluationCase",
    "EvaluationCheck",
    "EvaluationReport",
    "FileExpectation",
    "FinalAction",
    "KvPrefixGenerator",
    "ModelCheckpoint",
    "PrefixReuse",
    "ReceiptExpectation",
    "ReceiptStore",
    "ResultExpectation",
    "ToolAction",
    "ToolPolicy",
    "Workspace",
    "build_system_prompt",
    "compact_completed_interactions",
    "create_checkpoint",
    "evaluate_run",
    "generate_response",
    "initial_messages",
    "inspect_checkpoint",
    "make_http_chat_generator",
    "make_serving_generator",
    "parse_action",
    "resume_agent",
    "resume_with_steering",
    "run_agent",
    "run_branch",
    "run_to_checkpoint",
    "select_branch",
]
