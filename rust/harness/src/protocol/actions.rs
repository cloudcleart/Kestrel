//! Validated agent actions, tool contracts, and canonical serialization.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Recoverable agent protocol, policy, or storage error.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct AgentError(pub String);

impl AgentError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

/// Validated model response: either a terminal `final` answer or one tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentAction {
    Final(String),
    Tool(ToolAction),
}

/// One validated tool invocation from the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolAction {
    pub tool: String,
    pub arguments: BTreeMap<String, Value>,
}

impl ToolAction {
    pub fn new(tool: impl Into<String>, arguments: BTreeMap<String, Value>) -> Self {
        Self {
            tool: tool.into(),
            arguments,
        }
    }

    /// Canonical signature used for identical-action loop detection.
    pub fn signature(&self) -> String {
        let mut root = Map::new();
        root.insert("tool".into(), Value::String(self.tool.clone()));
        let mut args = Map::new();
        for (k, v) in &self.arguments {
            args.insert(k.clone(), canonicalize_value(v));
        }
        root.insert("arguments".into(), Value::Object(args));
        serde_json::to_string(&Value::Object(root)).unwrap_or_default()
    }
}

/// Interface between the agent loop and a host that executes tools.
pub trait ToolExecutor {
    fn available_tools(&self) -> BTreeSet<String>;
    fn allowed_commands(&self) -> &[Vec<String>];
    fn modified_files(&self) -> Vec<String>;
    fn execute(&mut self, action: &ToolAction) -> String;

    /// Execute a tool action while optionally deduplicating against a previously
    /// persisted receipt for `replay_call_id` during crash-recovery resume.
    fn execute_for_resume(&mut self, action: &ToolAction, replay_call_id: Option<&str>) -> String {
        let _ = replay_call_id;
        self.execute(action)
    }
}

/// Schema specification for one harness tool.
pub struct ToolSpec {
    pub name: &'static str,
    pub required: &'static [&'static str],
    pub optional: &'static [&'static str],
    pub prompt_example: &'static str,
}

pub const TOOL_SPECS: &[ToolSpec] = &[
    ToolSpec {
        name: "list_files",
        required: &[],
        optional: &["path"],
        prompt_example: r#"{"tool":"list_files","path":"."}"#,
    },
    ToolSpec {
        name: "read_file",
        required: &["path"],
        optional: &[],
        prompt_example: r#"{"tool":"read_file","path":"README.md"}"#,
    },
    ToolSpec {
        name: "write_file",
        required: &["path", "content"],
        optional: &[],
        prompt_example: r#"{"tool":"write_file","path":"hello.py","content":"..."}"#,
    },
    ToolSpec {
        name: "edit_file",
        required: &["path", "old", "new"],
        optional: &[],
        prompt_example: r#"{"tool":"edit_file","path":"hello.py","old":"...","new":"..."}"#,
    },
    ToolSpec {
        name: "run_command",
        required: &["argv"],
        optional: &[],
        prompt_example: r#"{"tool":"run_command","argv":["exact","arguments"]}"#,
    },
];

/// Strictly parse and validate one JSON action object from raw model output.
/// Rejects unknown fields, disabled tools, empty strings, and non-object payloads.
pub fn parse_action(
    response: &str,
    available_tools: Option<&BTreeSet<String>>,
) -> Result<AgentAction, AgentError> {
    let raw: Value = serde_json::from_str(response)
        .map_err(|e| AgentError::new(format!("response is not valid JSON: {e}")))?;
    let obj = raw
        .as_object()
        .ok_or_else(|| AgentError::new("action must be a JSON object"))?;

    if obj.contains_key("final") {
        if obj.len() != 1 {
            return Err(AgentError::new("final action must contain only final"));
        }
        let summary = obj
            .get("final")
            .and_then(|v| v.as_str())
            .ok_or_else(|| AgentError::new("final must be a non-empty string"))?;
        if summary.trim().is_empty() {
            return Err(AgentError::new("final must be a non-empty string"));
        }
        return Ok(AgentAction::Final(summary.to_string()));
    }

    let tool = obj
        .get("tool")
        .and_then(|v| v.as_str())
        .ok_or_else(|| AgentError::new("unknown tool: None"))?;
    let spec = TOOL_SPECS
        .iter()
        .find(|s| s.name == tool)
        .ok_or_else(|| AgentError::new(format!("unknown tool: {tool}")))?;

    if let Some(allowed) = available_tools {
        if !allowed.contains(tool) {
            return Err(AgentError::new(format!("tool not enabled: {tool}")));
        }
    }

    let supplied: BTreeSet<&str> = obj
        .keys()
        .map(|k| k.as_str())
        .filter(|k| *k != "tool")
        .collect();
    let required: BTreeSet<&str> = spec.required.iter().copied().collect();
    let optional: BTreeSet<&str> = spec.optional.iter().copied().collect();

    let missing: Vec<&str> = required.difference(&supplied).copied().collect();
    if !missing.is_empty() {
        return Err(AgentError::new(format!(
            "missing fields for {tool}: {}",
            missing.join(", ")
        )));
    }
    let allowed_fields: BTreeSet<&str> = required.union(&optional).copied().collect();
    let extra: Vec<&str> = supplied.difference(&allowed_fields).copied().collect();
    if !extra.is_empty() {
        return Err(AgentError::new(format!(
            "unexpected fields for {tool}: {}",
            extra.join(", ")
        )));
    }

    let mut arguments = BTreeMap::new();
    for (name, value) in obj {
        if name == "tool" {
            continue;
        }
        if name == "argv" {
            let arr = value.as_array().ok_or_else(|| {
                AgentError::new("argv must be a non-empty array of non-empty strings")
            })?;
            if arr.is_empty()
                || arr
                    .iter()
                    .any(|p| p.as_str().map(|s| s.is_empty()).unwrap_or(true))
            {
                return Err(AgentError::new(
                    "argv must be a non-empty array of non-empty strings",
                ));
            }
        } else if !value.is_string() {
            return Err(AgentError::new(format!("{name} must be a string")));
        }
        arguments.insert(name.clone(), value.clone());
    }

    Ok(AgentAction::Tool(ToolAction {
        tool: tool.to_string(),
        arguments,
    }))
}

/// Render the system prompt advertising only authorized tools and commands.
pub fn build_system_prompt(
    available_tools: &BTreeSet<String>,
    allowed_commands: &[Vec<String>],
) -> String {
    let mut lines = vec![
        "You are a coding agent. Inspect the workspace before editing it.".to_string(),
        "Reply with exactly one JSON object and no markdown.".to_string(),
        r#"Finish with: {"final":"brief summary"}"#.to_string(),
        "Available actions:".to_string(),
    ];
    for spec in TOOL_SPECS {
        if available_tools.contains(spec.name) {
            lines.push(spec.prompt_example.to_string());
        }
    }
    if available_tools.contains("write_file") || available_tools.contains("edit_file") {
        lines.push("Read an existing file before changing it.".to_string());
    }
    if available_tools.contains("run_command") && !allowed_commands.is_empty() {
        lines.push("The operator allowed only these exact command arrays:".to_string());
        for cmd in allowed_commands {
            if let Ok(encoded) = serde_json::to_string(cmd) {
                lines.push(encoded);
            }
        }
    }
    lines.push("Paths must be relative to the workspace.".to_string());
    lines.push("Keep changes small and never invent file contents.".to_string());
    lines.join("\n")
}

/// Recursively sort all JSON object keys for canonical SHA-256 hashing.
pub fn canonicalize_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted: BTreeMap<&String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k, canonicalize_value(v));
            }
            let mut out = Map::new();
            for (k, v) in sorted {
                out.insert(k.clone(), v);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(canonicalize_value).collect()),
        _ => value.clone(),
    }
}

/// Canonical compact JSON matching Python `json.dumps(..., sort_keys=True, separators=(",", ":"), ensure_ascii=False)`.
pub fn canonical_json(value: &Value) -> String {
    serde_json::to_string(&canonicalize_value(value)).expect("canonical JSON serialization")
}

/// Lowercase hex SHA-256 digest of UTF-8 bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}
