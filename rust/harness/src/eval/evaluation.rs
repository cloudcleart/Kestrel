//! Week 4, Day 7: pure outcome evaluation from declared observable facts.
//!
//! Mirrors `tiny_llm.harness.eval.evaluation` with exact declaration validation,
//! literal final-answer matching, read-only exact-UTF-8 file inspection, event
//! result checks, durable receipt reload & verification, and deterministic
//! report rendering.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::protocol::AgentError;
use crate::session::AgentRun;
use crate::tools::{ReceiptStore, Workspace};

fn validate_required_string(value: &str, name: &str) -> Result<(), AgentError> {
    if value.trim().is_empty() {
        return Err(AgentError::new(format!(
            "{name} must be a non-blank string"
        )));
    }
    Ok(())
}

/// Normalize a POSIX relative file path, matching Python `PurePosixPath(value).as_posix()`.
///
/// Rejects blank strings, NUL bytes, absolute paths, `..` traversal, and the
/// workspace root (`.` / `./.`).
pub fn normalize_relative_path(value: &str, name: &str) -> Result<String, AgentError> {
    validate_required_string(value, name)?;
    if value.contains('\0') || value.starts_with('/') {
        return Err(AgentError::new(format!(
            "{name} must be a relative file path without traversal"
        )));
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in value.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            return Err(AgentError::new(format!(
                "{name} must be a relative file path without traversal"
            )));
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        return Err(AgentError::new(format!(
            "{name} must be a relative file path without traversal"
        )));
    }
    Ok(parts.join("/"))
}

/// One exact UTF-8 file fact expected after a run completes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileExpectation {
    pub path: String,
    pub content: String,
}

impl FileExpectation {
    pub fn new(path: impl Into<String>, content: impl Into<String>) -> Result<Self, AgentError> {
        let normalized = normalize_relative_path(&path.into(), "file path")?;
        Ok(Self {
            path: normalized,
            content: content.into(),
        })
    }

    pub fn validate(&mut self) -> Result<(), AgentError> {
        self.path = normalize_relative_path(&self.path, "file path")?;
        Ok(())
    }
}

/// One required substring in an observable tool result event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResultExpectation {
    pub tool: String,
    pub contains: String,
}

impl ResultExpectation {
    pub fn new(tool: impl Into<String>, contains: impl Into<String>) -> Result<Self, AgentError> {
        let exp = Self {
            tool: tool.into(),
            contains: contains.into(),
        };
        exp.validate()?;
        Ok(exp)
    }

    pub fn validate(&self) -> Result<(), AgentError> {
        validate_required_string(&self.tool, "result tool")?;
        validate_required_string(&self.contains, "result substring")?;
        Ok(())
    }
}

/// Declared facts for one named durable effect receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReceiptExpectation {
    pub tool_call_id: String,
    pub tool: String,
    pub exit_state: String,
    pub result_contains: String,
    #[serde(default)]
    pub changed_artifacts: Vec<String>,
}

impl ReceiptExpectation {
    pub fn new(
        tool_call_id: impl Into<String>,
        tool: impl Into<String>,
        exit_state: impl Into<String>,
        result_contains: impl Into<String>,
        changed_artifacts: Vec<String>,
    ) -> Result<Self, AgentError> {
        let exp = Self {
            tool_call_id: tool_call_id.into(),
            tool: tool.into(),
            exit_state: exit_state.into(),
            result_contains: result_contains.into(),
            changed_artifacts,
        };
        exp.validate()?;
        Ok(exp)
    }

    pub fn validate(&self) -> Result<(), AgentError> {
        validate_required_string(&self.tool_call_id, "receipt call id")?;
        validate_required_string(&self.tool, "receipt tool")?;
        validate_required_string(&self.result_contains, "receipt result substring")?;
        if self.exit_state != "ok" && self.exit_state != "error" {
            return Err(AgentError::new("receipt exit_state must be ok or error"));
        }
        for artifact in &self.changed_artifacts {
            let normalized = normalize_relative_path(artifact, "receipt artifact path")?;
            if normalized != *artifact {
                return Err(AgentError::new("receipt artifact paths must be normalized"));
            }
        }
        Ok(())
    }
}

/// The observable facts one deterministic evaluation case requires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvaluationCase {
    pub final_contains: String,
    #[serde(default)]
    pub files: Vec<FileExpectation>,
    #[serde(default)]
    pub results: Vec<ResultExpectation>,
    #[serde(default)]
    pub receipts: Vec<ReceiptExpectation>,
}

impl EvaluationCase {
    pub fn new(
        final_contains: impl Into<String>,
        files: Vec<FileExpectation>,
        results: Vec<ResultExpectation>,
        receipts: Vec<ReceiptExpectation>,
    ) -> Result<Self, AgentError> {
        let mut case = Self {
            final_contains: final_contains.into(),
            files,
            results,
            receipts,
        };
        case.validate_and_normalize()?;
        Ok(case)
    }

    /// Parse a strict JSON `EvaluationCase` document and validate all declarations.
    pub fn from_json_str(raw: &str) -> Result<Self, AgentError> {
        let mut case: Self = serde_json::from_str(raw)
            .map_err(|e| AgentError::new(format!("invalid evaluation case JSON: {e}")))?;
        case.validate_and_normalize()?;
        Ok(case)
    }

    /// Validate declarations and normalize file paths in place.
    pub fn validate_and_normalize(&mut self) -> Result<(), AgentError> {
        validate_required_string(&self.final_contains, "final substring")?;
        let mut seen_files = HashSet::with_capacity(self.files.len());
        for item in &mut self.files {
            item.validate()?;
            if !seen_files.insert(item.path.clone()) {
                return Err(AgentError::new("file paths must be unique"));
            }
        }
        for item in &self.results {
            item.validate()?;
        }
        let mut seen_receipts = HashSet::with_capacity(self.receipts.len());
        for item in &self.receipts {
            item.validate()?;
            if !seen_receipts.insert(item.tool_call_id.clone()) {
                return Err(AgentError::new("receipt call ids must be unique"));
            }
        }
        Ok(())
    }

    /// Validate declarations without mutating `self`.
    pub fn validate(&self) -> Result<(), AgentError> {
        let mut copy = self.clone();
        copy.validate_and_normalize()
    }
}

/// One named PASS/FAIL result backed by an observable fact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluationCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

impl EvaluationCheck {
    pub fn new(name: impl Into<String>, passed: bool, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            passed,
            detail: detail.into(),
        }
    }
}

/// Stable ordered checks for one evaluation case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub checks: Vec<EvaluationCheck>,
}

impl EvaluationReport {
    pub fn new(checks: Vec<EvaluationCheck>) -> Self {
        Self { checks }
    }

    /// Returns `true` if every declared observable fact passed independently.
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.passed)
    }

    /// Render a deterministic human-readable summary matching Python `EvaluationReport.render()`.
    pub fn render(&self) -> String {
        let mut lines = Vec::with_capacity(self.checks.len() + 1);
        lines.push(format!(
            "evaluation: {}",
            if self.passed() { "PASS" } else { "FAIL" }
        ));
        for check in &self.checks {
            let status = if check.passed { "PASS" } else { "FAIL" };
            lines.push(format!("- {}: {} ({})", check.name, status, check.detail));
        }
        lines.join("\n")
    }
}

/// Judge one run strictly from the observable facts declared by `case`.
///
/// Pure and read-only: never mutates `workspace` observation history, never replays
/// tool effects, and reloads durable on-disk receipt logs strictly so stale in-memory
/// caches cannot mask external deletion or tampering.
pub fn evaluate_run(
    run: &AgentRun,
    workspace: &Workspace,
    receipts: &ReceiptStore,
    case: &EvaluationCase,
) -> Result<EvaluationReport, AgentError> {
    let mut normalized_case = case.clone();
    normalized_case.validate_and_normalize()?;

    let mut checks = Vec::with_capacity(
        1 + normalized_case.files.len()
            + normalized_case.results.len()
            + normalized_case.receipts.len(),
    );

    // 1. Final answer requires completion and a literal substring in the public final answer.
    let final_passed = run.completed
        && run
            .final_answer
            .as_deref()
            .is_some_and(|answer| answer.contains(&normalized_case.final_contains));
    checks.push(EvaluationCheck::new(
        "final",
        final_passed,
        if final_passed {
            "required final observed"
        } else {
            "required final not observed"
        },
    ));

    // 2. Exact UTF-8 file contents in declaration order, without mutating workspace observations.
    for expected in &normalized_case.files {
        let (passed, detail) = match workspace.read_file_utf8_readonly(&expected.path) {
            Ok(content) => {
                if content == expected.content {
                    (true, "content matches".to_string())
                } else {
                    (false, "content mismatch".to_string())
                }
            }
            Err(err) => (false, format!("file evidence unavailable: {err}")),
        };
        checks.push(EvaluationCheck::new(
            format!("file:{}", expected.path),
            passed,
            detail,
        ));
    }

    // 3. Tool result checks: tool identity and substring must match within the same event.
    for expected in &normalized_case.results {
        let passed = run.events.iter().any(|event| {
            event.tool.as_deref() == Some(expected.tool.as_str())
                && event
                    .result
                    .as_deref()
                    .is_some_and(|res| res.contains(&expected.contains))
        });
        checks.push(EvaluationCheck::new(
            format!("result:{}", expected.tool),
            passed,
            if passed {
                "required result observed"
            } else {
                "required result not observed"
            },
        ));
    }

    // 4. Receipt checks: reload durable on-disk store strictly if backed by a file.
    let mut reloaded_store: Option<ReceiptStore> = None;
    let mut receipt_error: Option<String> = None;
    if !normalized_case.receipts.is_empty() {
        if let Some(path) = receipts.path() {
            match ReceiptStore::open(path, false) {
                Ok(store) => reloaded_store = Some(store),
                Err(err) => receipt_error = Some(format!("receipt evidence unavailable: {err}")),
            }
        }
    }
    let receipt_source = reloaded_store.as_ref().unwrap_or(receipts);

    for expected in &normalized_case.receipts {
        let (passed, detail) = if let Some(ref err_detail) = receipt_error {
            (false, err_detail.clone())
        } else {
            let matched = receipt_source.get(&expected.tool_call_id).is_some_and(|r| {
                r.tool == expected.tool
                    && r.exit_state == expected.exit_state
                    && r.result.contains(&expected.result_contains)
                    && r.changed_artifacts == expected.changed_artifacts
            });
            if matched {
                (true, "receipt facts match".to_string())
            } else {
                (false, "receipt facts mismatch".to_string())
            }
        };
        checks.push(EvaluationCheck::new(
            format!("receipt:{}", expected.tool_call_id),
            passed,
            detail,
        ));
    }

    Ok(EvaluationReport::new(checks))
}
