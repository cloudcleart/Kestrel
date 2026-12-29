//! Serializable model and conversation snapshots compatible with Python.

use crate::protocol::{canonical_json, sha256_hex, AgentError, ChatMessage};
use serde::{Deserialize, Serialize};

/// Deterministic model state snapshot stored inside an [`AgentCheckpoint`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCheckpoint {
    pub conversation_position: usize,
    pub response_index: usize,
    pub cached_token_ids: Vec<usize>,
    pub layer_offsets: Vec<usize>,
}

impl ModelCheckpoint {
    pub fn validate(&self) -> Result<(), AgentError> {
        if self.layer_offsets.is_empty()
            || self
                .layer_offsets
                .iter()
                .any(|&off| off != self.cached_token_ids.len())
        {
            return Err(AgentError::new(
                "model checkpoint layer offsets must match the cached prefix",
            ));
        }
        Ok(())
    }
}

/// Content-addressed resumable agent checkpoint matching Python `AgentCheckpoint`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentCheckpoint {
    pub checkpoint_id: String,
    pub task: String,
    pub messages: Vec<(String, String)>,
    pub model: ModelCheckpoint,
}

impl AgentCheckpoint {
    pub fn compute_id(
        task: &str,
        messages: &[(String, String)],
        model: &ModelCheckpoint,
    ) -> String {
        let payload = serde_json::json!({
            "task": task,
            "messages": messages,
            "model": {
                "cached_token_ids": model.cached_token_ids,
                "conversation_position": model.conversation_position,
                "layer_offsets": model.layer_offsets,
                "response_index": model.response_index,
            },
        });
        sha256_hex(canonical_json(&payload).as_bytes())
    }

    pub fn create(
        task: impl Into<String>,
        messages: Vec<(String, String)>,
        model: ModelCheckpoint,
    ) -> Result<Self, AgentError> {
        let task = task.into();
        let checkpoint_id = Self::compute_id(&task, &messages, &model);
        let cp = Self {
            checkpoint_id,
            task,
            messages,
            model,
        };
        cp.validate()?;
        Ok(cp)
    }

    pub fn validate(&self) -> Result<(), AgentError> {
        if self.task.trim().is_empty() {
            return Err(AgentError::new(
                "checkpoint task must be a non-empty string",
            ));
        }
        if self.messages.is_empty() {
            return Err(AgentError::new("checkpoint messages must be non-empty"));
        }
        for (role, _) in &self.messages {
            if !matches!(role.as_str(), "system" | "user" | "assistant") {
                return Err(AgentError::new(
                    "checkpoint messages must contain valid role/content pairs",
                ));
            }
        }
        self.model.validate()?;
        if self.model.conversation_position != self.messages.len() {
            return Err(AgentError::new(
                "checkpoint conversation position must match its messages",
            ));
        }
        if self.checkpoint_id != Self::compute_id(&self.task, &self.messages, &self.model) {
            return Err(AgentError::new(
                "checkpoint identity does not match its content",
            ));
        }
        Ok(())
    }

    /// Deserialize a checkpoint JSON document, rejecting unknown schema fields and verifying integrity.
    pub fn from_json_str(raw: &str) -> Result<Self, AgentError> {
        let cp: Self = serde_json::from_str(raw)
            .map_err(|e| AgentError::new(format!("invalid checkpoint JSON: {e}")))?;
        cp.validate()?;
        Ok(cp)
    }

    /// Validate and serialize this checkpoint as canonical JSON.
    pub fn to_canonical_json(&self) -> Result<String, AgentError> {
        self.validate()?;
        let val = serde_json::to_value(self)
            .map_err(|e| AgentError::new(format!("cannot serialize checkpoint: {e}")))?;
        Ok(canonical_json(&val))
    }
}

/// Build a content-addressed checkpoint from a completed or paused message list.
pub fn snapshot_checkpoint(
    task: &str,
    messages: &[ChatMessage],
    response_index: usize,
) -> Result<AgentCheckpoint, AgentError> {
    let pairs: Vec<(String, String)> = messages
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();
    let model = ModelCheckpoint {
        conversation_position: pairs.len(),
        response_index,
        cached_token_ids: Vec::new(),
        layer_offsets: vec![0],
    };
    AgentCheckpoint::create(task, pairs, model)
}
