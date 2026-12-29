//! Content-addressed tool receipts and append-only JSONL persistence.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;

use crate::protocol::{canonical_json, canonicalize_value, sha256_hex, AgentError};
use serde_json::{Map, Value};

/// Validate a normalized POSIX relative artifact path.
fn is_valid_artifact_path(artifact: &str) -> bool {
    if artifact.is_empty()
        || artifact == "."
        || artifact.contains('\0')
        || artifact.starts_with('/')
    {
        return false;
    }
    let parts: Vec<&str> = artifact.split('/').collect();
    if parts
        .iter()
        .any(|p| p.is_empty() || *p == "." || *p == "..")
    {
        return false;
    }
    true
}

/// Content-addressed receipt for one completed side-effecting tool invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectReceipt {
    pub tool_call_id: String,
    pub tool: String,
    pub arguments: BTreeMap<String, Value>,
    pub exit_state: String,
    pub result: String,
    pub changed_artifacts: Vec<String>,
}

impl EffectReceipt {
    pub fn new(
        tool_call_id: impl Into<String>,
        tool: impl Into<String>,
        arguments: BTreeMap<String, Value>,
        exit_state: impl Into<String>,
        result: impl Into<String>,
        changed_artifacts: Vec<String>,
    ) -> Result<Self, AgentError> {
        let receipt = Self {
            tool_call_id: tool_call_id.into(),
            tool: tool.into(),
            arguments,
            exit_state: exit_state.into(),
            result: result.into(),
            changed_artifacts,
        };
        receipt.validate()?;
        Ok(receipt)
    }

    pub fn validate(&self) -> Result<(), AgentError> {
        if self.tool_call_id.is_empty() || self.tool.is_empty() {
            return Err(AgentError::new(
                "receipt call id and tool must be non-empty strings",
            ));
        }
        if self.exit_state != "ok" && self.exit_state != "error" {
            return Err(AgentError::new("invalid receipt outcome"));
        }
        for artifact in &self.changed_artifacts {
            if !is_valid_artifact_path(artifact) {
                return Err(AgentError::new(
                    "receipt artifacts must be normalized relative paths",
                ));
            }
        }
        Ok(())
    }

    fn payload_value(&self) -> Value {
        let mut args = Map::new();
        for (k, v) in &self.arguments {
            args.insert(k.clone(), canonicalize_value(v));
        }
        let mut root = Map::new();
        root.insert("arguments".into(), Value::Object(args));
        root.insert(
            "changed_artifacts".into(),
            Value::Array(
                self.changed_artifacts
                    .iter()
                    .map(|s| Value::String(s.clone()))
                    .collect(),
            ),
        );
        root.insert("exit_state".into(), Value::String(self.exit_state.clone()));
        root.insert("result".into(), Value::String(self.result.clone()));
        root.insert("tool".into(), Value::String(self.tool.clone()));
        root.insert(
            "tool_call_id".into(),
            Value::String(self.tool_call_id.clone()),
        );
        Value::Object(root)
    }

    /// SHA-256 digest matching Python `EffectReceipt.receipt_id`.
    pub fn receipt_id(&self) -> String {
        sha256_hex(canonical_json(&self.payload_value()).as_bytes())
    }

    /// Serialize the receipt together with its `receipt_id` as a canonical JSON line.
    pub fn to_canonical_json(&self) -> String {
        let mut val = self.payload_value();
        if let Value::Object(ref mut map) = val {
            map.insert("receipt_id".into(), Value::String(self.receipt_id()));
        }
        canonical_json(&val)
    }

    /// Deserialize a receipt JSON object and verify its fields and SHA-256 digest.
    pub fn from_json_str(line: &str) -> Result<Self, AgentError> {
        let raw: Value = serde_json::from_str(line)
            .map_err(|e| AgentError::new(format!("invalid receipt JSON: {e}")))?;
        let obj = raw
            .as_object()
            .ok_or_else(|| AgentError::new("invalid receipt fields"))?;
        let expected_keys: BTreeSet<&str> = [
            "tool_call_id",
            "tool",
            "arguments",
            "exit_state",
            "result",
            "changed_artifacts",
            "receipt_id",
        ]
        .into_iter()
        .collect();
        let actual_keys: BTreeSet<&str> = obj.keys().map(|k| k.as_str()).collect();
        if actual_keys != expected_keys {
            return Err(AgentError::new("invalid receipt fields"));
        }

        let tool_call_id = obj["tool_call_id"]
            .as_str()
            .ok_or_else(|| AgentError::new("invalid receipt fields"))?
            .to_string();
        let tool = obj["tool"]
            .as_str()
            .ok_or_else(|| AgentError::new("invalid receipt fields"))?
            .to_string();
        let exit_state = obj["exit_state"]
            .as_str()
            .ok_or_else(|| AgentError::new("invalid receipt fields"))?
            .to_string();
        let result = obj["result"]
            .as_str()
            .ok_or_else(|| AgentError::new("invalid receipt fields"))?
            .to_string();
        let receipt_id = obj["receipt_id"]
            .as_str()
            .ok_or_else(|| AgentError::new("invalid receipt fields"))?;
        let args_obj = obj["arguments"]
            .as_object()
            .ok_or_else(|| AgentError::new("receipt arguments must be an object"))?;
        let mut arguments = BTreeMap::new();
        for (k, v) in args_obj {
            arguments.insert(k.clone(), v.clone());
        }
        let arr = obj["changed_artifacts"]
            .as_array()
            .ok_or_else(|| AgentError::new("invalid receipt artifacts"))?;
        let mut changed_artifacts = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item
                .as_str()
                .ok_or_else(|| AgentError::new("invalid receipt artifacts"))?;
            changed_artifacts.push(s.to_string());
        }

        let receipt = Self::new(
            tool_call_id,
            tool,
            arguments,
            exit_state,
            result,
            changed_artifacts,
        )?;
        if receipt.receipt_id() != receipt_id {
            return Err(AgentError::new("receipt digest mismatch"));
        }
        Ok(receipt)
    }
}

/// Returns true when `s` is an incomplete prefix of a JSON object that failed
/// strictly because input reached EOF before the object completed.
fn is_truncated_json_object_prefix(s: &str) -> bool {
    let trimmed = s.trim_start();
    if !trimmed.starts_with('{') {
        return false;
    }
    matches!(serde_json::from_str::<Value>(trimmed), Err(err) if err.is_eof())
}

/// Append-only JSONL receipt store with crash-safe recovery and tamper detection.
#[derive(Debug, Default)]
pub struct ReceiptStore {
    path: Option<PathBuf>,
    by_call: HashMap<String, EffectReceipt>,
    ordered: Vec<EffectReceipt>,
    /// Tracks whether an incomplete trailing line was encountered and truncated during recovery.
    pub truncated_tail_recovered: bool,
    /// Tracks whether the on-disk file currently ends without a trailing newline.
    needs_leading_newline: bool,
}

impl ReceiptStore {
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// Backing JSONL file path, or `None` for an in-memory receipt store.
    pub fn path(&self) -> Option<&std::path::Path> {
        self.path.as_deref()
    }

    /// Open or create a JSONL receipt store, verifying every entry's SHA-256 digest.
    ///
    /// If `tolerate_truncated_tail` is true, an incomplete final JSONL line from a crash
    /// (missing its trailing `\n` and failing with EOF while parsing a JSON object or an
    /// incomplete trailing UTF-8 sequence) is cleanly truncated on disk while keeping all
    /// earlier verified receipts. Complete corrupted records (malformed JSON, unknown fields,
    /// tampered payload / SHA-256 mismatch, or conflicting `tool_call_id`) are always rejected.
    pub fn open(
        path: impl Into<PathBuf>,
        tolerate_truncated_tail: bool,
    ) -> Result<Self, AgentError> {
        let path = path.into();
        let mut store = Self {
            path: Some(path.clone()),
            by_call: HashMap::new(),
            ordered: Vec::new(),
            truncated_tail_recovered: false,
            needs_leading_newline: false,
        };
        if !path.exists() {
            return Ok(store);
        }
        let mut truncated_tail_at: Option<u64> = None;
        {
            let file = File::open(&path)
                .map_err(|e| AgentError::new(format!("cannot load receipt log: {e}")))?;
            let file_len = file
                .metadata()
                .map_err(|e| AgentError::new(format!("cannot load receipt log: {e}")))?
                .len();
            let mut reader = BufReader::new(file);
            let mut offset = 0u64;
            let mut raw_line = Vec::new();
            loop {
                raw_line.clear();
                let n = reader
                    .read_until(b'\n', &mut raw_line)
                    .map_err(|e| AgentError::new(format!("cannot load receipt log: {e}")))?;
                if n == 0 {
                    break;
                }
                let line_start = offset;
                offset += n as u64;
                let ends_with_newline = raw_line.ends_with(b"\n");
                let is_last_line = offset >= file_len;

                let line_str = match std::str::from_utf8(&raw_line) {
                    Ok(s) => s,
                    Err(utf8_err) => {
                        if tolerate_truncated_tail
                            && is_last_line
                            && !ends_with_newline
                            && utf8_err.error_len().is_none()
                        {
                            let valid_prefix =
                                std::str::from_utf8(&raw_line[..utf8_err.valid_up_to()])
                                    .unwrap_or("");
                            if is_truncated_json_object_prefix(valid_prefix) {
                                truncated_tail_at = Some(line_start);
                                break;
                            }
                        }
                        return Err(AgentError::new(format!(
                            "cannot load receipt log: invalid UTF-8: {utf8_err}"
                        )));
                    }
                };

                let trimmed = line_str.trim_end_matches(['\r', '\n']);
                if trimmed.trim().is_empty() {
                    return Err(AgentError::new(
                        "cannot load receipt log: empty receipt line",
                    ));
                }

                match EffectReceipt::from_json_str(trimmed) {
                    Ok(receipt) => {
                        if let Some(prev) = store.by_call.get(&receipt.tool_call_id) {
                            if prev != &receipt {
                                return Err(AgentError::new("tool call id already used"));
                            }
                            if !ends_with_newline {
                                store.needs_leading_newline = true;
                            }
                            continue;
                        }
                        store
                            .by_call
                            .insert(receipt.tool_call_id.clone(), receipt.clone());
                        store.ordered.push(receipt);
                        if !ends_with_newline {
                            store.needs_leading_newline = true;
                        }
                    }
                    Err(err) => {
                        if tolerate_truncated_tail
                            && is_last_line
                            && !ends_with_newline
                            && is_truncated_json_object_prefix(trimmed)
                        {
                            truncated_tail_at = Some(line_start);
                            break;
                        }
                        return Err(AgentError::new(format!("cannot load receipt log: {err}")));
                    }
                }
            }
        }

        if let Some(valid_end) = truncated_tail_at {
            let file = OpenOptions::new()
                .write(true)
                .open(&path)
                .map_err(|e| AgentError::new(format!("cannot truncate receipt log: {e}")))?;
            file.set_len(valid_end)
                .map_err(|e| AgentError::new(format!("cannot truncate receipt log: {e}")))?;
            file.sync_all()
                .map_err(|e| AgentError::new(format!("cannot sync receipt log: {e}")))?;
            store.truncated_tail_recovered = true;
            store.needs_leading_newline = false;
        } else if tolerate_truncated_tail && store.needs_leading_newline {
            let mut file = OpenOptions::new()
                .append(true)
                .open(&path)
                .map_err(|e| AgentError::new(format!("cannot normalize receipt log: {e}")))?;
            file.write_all(b"\n")
                .map_err(|e| AgentError::new(format!("cannot normalize receipt log: {e}")))?;
            file.sync_all()
                .map_err(|e| AgentError::new(format!("cannot sync receipt log: {e}")))?;
            store.needs_leading_newline = false;
        }
        Ok(store)
    }

    pub fn get(&self, tool_call_id: &str) -> Option<&EffectReceipt> {
        self.by_call.get(tool_call_id)
    }

    pub fn all(&self) -> &[EffectReceipt] {
        &self.ordered
    }

    /// Persist a receipt to disk (`sync_all`) before updating in-memory state.
    pub fn put(&mut self, receipt: EffectReceipt) -> Result<EffectReceipt, AgentError> {
        receipt.validate()?;
        if let Some(prev) = self.by_call.get(&receipt.tool_call_id) {
            if prev != &receipt {
                return Err(AgentError::new("tool call id already used"));
            }
            return Ok(prev.clone());
        }
        if let Some(ref path) = self.path {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|e| AgentError::new(format!("cannot append receipt: {e}")))?;
            if self.needs_leading_newline {
                file.write_all(b"\n")
                    .map_err(|e| AgentError::new(format!("cannot append receipt: {e}")))?;
            }
            writeln!(file, "{}", receipt.to_canonical_json())
                .map_err(|e| AgentError::new(format!("cannot append receipt: {e}")))?;
            file.sync_all()
                .map_err(|e| AgentError::new(format!("cannot sync receipt: {e}")))?;
            self.needs_leading_newline = false;
        }
        self.by_call
            .insert(receipt.tool_call_id.clone(), receipt.clone());
        self.ordered.push(receipt.clone());
        Ok(receipt)
    }
}
