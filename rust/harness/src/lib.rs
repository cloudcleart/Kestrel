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

#[doc(hidden)]
pub use {model_client as client, tools::evidence};
#[doc(hidden)]
pub mod workspace {
    pub use crate::tools::{workspace::*, ReceiptStore};
}
