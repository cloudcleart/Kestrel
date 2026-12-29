//! Sandboxed coding-agent harness, tools, and model client.

pub mod model_client;

pub mod protocol {
    pub mod actions;
    pub mod messages;

    pub use actions::{
        build_system_prompt, canonical_json, canonicalize_value, parse_action, sha256_hex,
        AgentAction, AgentError, ToolAction, ToolExecutor, ToolSpec, TOOL_SPECS,
    };
    pub use messages::{initial_messages, ChatMessage};

    // Compatibility for callers of the original flat API.
    #[doc(hidden)]
    pub use crate::session::{AgentCheckpoint, ModelCheckpoint};
    #[doc(hidden)]
    pub use crate::tools::EffectReceipt;
}

pub mod tools {
    pub mod evidence;
    pub mod receipts;
    pub mod workspace;

    pub use evidence::{ArtifactRef, ArtifactStore, BoundedEvidenceWorkspace};
    pub use receipts::{EffectReceipt, ReceiptStore};
    pub use workspace::{ApprovalDecision, ApprovalFn, ToolPolicy, Workspace};
}

pub mod session {
    pub mod branching;
    pub mod checkpoint;
    pub mod r#loop;
    pub mod steering;

    pub use branching::{
        fork_workspace_dir, run_branch, select_branch, select_first_passing, BranchGenerator,
        BranchOutcome, BranchSpec, HttpBranchGenerator, PrefixReuse, PrefixTrackingGenerator,
    };
    pub use checkpoint::{snapshot_checkpoint, AgentCheckpoint, ModelCheckpoint};
    pub use r#loop::{resume_agent, run_agent, AgentEvent, AgentLimits, AgentRun};
}

pub mod eval {
    pub mod evaluation;

    pub use evaluation::{
        evaluate_run, normalize_relative_path, EvaluationCase, EvaluationCheck, EvaluationReport,
        FileExpectation, ReceiptExpectation, ResultExpectation,
    };
}

pub mod context {
    pub mod compaction;

    pub use compaction::{compact_completed_interactions, CompactionResult};
}

// Mirror Python top-level `tiny_llm.harness.branching` import path.
pub use session::branching;

// Preserve the previous import paths without duplicating implementations.
#[doc(hidden)]
pub use {context::compaction, model_client as client, tools::evidence};
#[doc(hidden)]
pub mod loop_runner {
    pub use crate::protocol::{initial_messages, ToolExecutor};
    pub use crate::session::{
        resume_agent, run_agent, snapshot_checkpoint, AgentEvent, AgentLimits, AgentRun,
    };
}
#[doc(hidden)]
pub mod workspace {
    pub use crate::tools::{workspace::*, ReceiptStore};
}
