//! Content-addressed artifact store and bounded observation wrapper.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use super::workspace::Workspace;
use crate::protocol::{canonical_json, sha256_hex, AgentError, ToolAction, ToolExecutor};
use serde_json::json;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactRef {
    pub artifact_id: String,
    pub byte_count: usize,
    pub sha256: String,
}

/// Persists oversized tool observations by exact SHA-256 digest.
#[derive(Debug)]
pub struct ArtifactStore {
    root: PathBuf,
    records: HashMap<String, ArtifactRef>,
}

impl ArtifactStore {
    pub fn new(root: impl AsRef<Path>) -> Result<Self, AgentError> {
        let p = root.as_ref();
        fs::create_dir_all(p).map_err(|e| AgentError::new(format!("artifact root error: {e}")))?;
        let canonical = fs::canonicalize(p)
            .map_err(|e| AgentError::new(format!("artifact root error: {e}")))?;
        Ok(Self {
            root: canonical,
            records: HashMap::new(),
        })
    }

    pub fn put(&mut self, result: &str) -> Result<ArtifactRef, AgentError> {
        let data = result.as_bytes();
        let digest = sha256_hex(data);
        let id = format!("artifact-{digest}");
        let path = self.root.join(&id);
        if fs::symlink_metadata(&path)
            .map(|m| m.file_type().is_symlink())
            .unwrap_or(false)
        {
            return Err(AgentError::new("artifact storage is not available"));
        }
        fs::write(&path, data).map_err(|_| AgentError::new("artifact storage is not available"))?;
        let rec = ArtifactRef {
            artifact_id: id.clone(),
            byte_count: data.len(),
            sha256: digest,
        };
        self.records.insert(id, rec.clone());
        Ok(rec)
    }

    pub fn read_range(
        &self,
        artifact_id: &str,
        start: usize,
        end: usize,
    ) -> Result<Vec<u8>, AgentError> {
        let rec = self
            .records
            .get(artifact_id)
            .ok_or_else(|| AgentError::new("artifact is not available in this store"))?;
        if start >= end {
            return Err(AgentError::new("artifact range requires 0 <= start < end"));
        }
        if end > rec.byte_count {
            return Err(AgentError::new("artifact range exceeds stored byte count"));
        }
        let path = self.root.join(artifact_id);
        let meta = fs::symlink_metadata(&path)
            .map_err(|_| AgentError::new("artifact is not available in this store"))?;
        if meta.file_type().is_symlink() {
            return Err(AgentError::new("artifact is not available in this store"));
        }
        let mut data = Vec::new();
        fs::File::open(&path)
            .map_err(|_| AgentError::new("artifact is not available in this store"))?
            .take((rec.byte_count + 1) as u64)
            .read_to_end(&mut data)
            .map_err(|_| AgentError::new("artifact is not available in this store"))?;
        if data.len() != rec.byte_count || sha256_hex(&data) != rec.sha256 {
            return Err(AgentError::new(
                "artifact digest does not match its recorded identity",
            ));
        }
        Ok(data[start..end].to_vec())
    }

    pub fn range_path(artifact_id: &str, start: usize, end: usize) -> String {
        format!(".tool-artifacts/{artifact_id}/bytes/{start}-{end}")
    }
}

/// Move a UTF-8 prefix end inward to a valid char boundary.
fn head_end(data: &[u8], limit: usize) -> usize {
    let mut end = data.len().min(limit);
    while end < data.len() && (data[end] & 0xC0) == 0x80 {
        end -= 1;
    }
    end
}

/// Move a UTF-8 suffix start inward to a valid char boundary.
fn tail_start(data: &[u8], limit: usize) -> usize {
    let mut start = data.len().saturating_sub(limit);
    while start < data.len() && (data[start] & 0xC0) == 0x80 {
        start += 1;
    }
    start
}

/// Wraps a [`Workspace`] to externalize oversized tool results into [`ArtifactStore`].
pub struct BoundedEvidenceWorkspace {
    pub workspace: Workspace,
    pub artifacts: ArtifactStore,
    pub max_inline_bytes: usize,
    pub preview_bytes: usize,
    pub max_range_bytes: usize,
}

impl BoundedEvidenceWorkspace {
    pub fn new(workspace: Workspace, artifacts: ArtifactStore) -> Self {
        Self {
            workspace,
            artifacts,
            max_inline_bytes: 512,
            preview_bytes: 64,
            max_range_bytes: 512,
        }
    }

    pub fn execute(&mut self, action: &ToolAction, tool_call_id: Option<&str>) -> String {
        if action.tool == "read_file" {
            if let Some(path) = action.arguments.get("path").and_then(|v| v.as_str()) {
                if path.starts_with(".tool-artifacts/") {
                    return self.read_artifact_path(path);
                }
            }
        }
        let result = self.workspace.execute(action, tool_call_id);
        self.bound_result(result)
    }

    pub fn execute_for_resume(
        &mut self,
        action: &ToolAction,
        replay_call_id: Option<&str>,
    ) -> String {
        if action.tool == "read_file" {
            if let Some(path) = action.arguments.get("path").and_then(|v| v.as_str()) {
                if path.starts_with(".tool-artifacts/") {
                    return self.read_artifact_path(path);
                }
            }
        }
        let result = self.workspace.execute_for_resume(action, replay_call_id);
        self.bound_result(result)
    }

    fn bound_result(&mut self, result: String) -> String {
        if result.starts_with("error:") || result.len() <= self.max_inline_bytes {
            return result;
        }
        match self.artifacts.put(&result) {
            Ok(rec) => match self.bounded_observation(&rec, result.as_bytes()) {
                Ok(obs) => obs,
                Err(err) => format!("error: {err}"),
            },
            Err(err) => format!("error: {err}"),
        }
    }

    fn read_artifact_path(&self, path: &str) -> String {
        let Some(rest) = path.strip_prefix(".tool-artifacts/") else {
            return "error: artifact range path is malformed".into();
        };
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() != 3 || parts[1] != "bytes" {
            return "error: artifact range path is malformed".into();
        }
        let artifact_id = parts[0];
        let Some((s_str, e_str)) = parts[2].split_once('-') else {
            return "error: artifact range path is malformed".into();
        };
        let (Ok(start), Ok(end)) = (s_str.parse::<usize>(), e_str.parse::<usize>()) else {
            return "error: artifact range path is malformed".into();
        };
        if start >= end {
            return "error: artifact range requires 0 <= start < end".into();
        }
        if end - start > self.max_range_bytes {
            return format!(
                "error: artifact range exceeds {} bytes",
                self.max_range_bytes
            );
        }
        let data = match self.artifacts.read_range(artifact_id, start, end) {
            Ok(d) => d,
            Err(err) => return format!("error: {err}"),
        };
        let text = match String::from_utf8(data) {
            Ok(t) => t,
            Err(_) => return "error: artifact range does not align to UTF-8 text".into(),
        };
        let rec = &self.artifacts.records[artifact_id];
        let envelope = json!({
            "artifact_id": artifact_id,
            "total_byte_count": rec.byte_count,
            "sha256": rec.sha256,
            "start": start,
            "end": end,
            "byte_count": text.len(),
            "data": text,
        });
        format!("Artifact range:\n{}", canonical_json(&envelope))
    }

    fn bounded_observation(&self, rec: &ArtifactRef, data: &[u8]) -> Result<String, AgentError> {
        let range_end = head_end(data, self.max_range_bytes);
        let mut preview = self.preview_bytes;
        loop {
            let h_end = head_end(data, preview);
            let t_start = tail_start(data, preview).max(h_end);
            let obs = format!(
                "Tool result externalized:\n{}",
                canonical_json(&json!({
                    "artifact_id": rec.artifact_id,
                    "byte_count": rec.byte_count,
                    "sha256": rec.sha256,
                    "head_preview": std::str::from_utf8(&data[..h_end]).unwrap_or(""),
                    "head_range": [0, h_end],
                    "tail_preview": std::str::from_utf8(&data[t_start..]).unwrap_or(""),
                    "tail_range": [t_start, data.len()],
                    "omitted_range": [h_end, t_start],
                    "range_request": {
                        "tool": "read_file",
                        "path": ArtifactStore::range_path(&rec.artifact_id, 0, range_end),
                    },
                }))
            );
            if obs.len() <= self.max_inline_bytes {
                return Ok(obs);
            }
            if preview == 0 {
                return Err(AgentError::new(
                    "artifact metadata exceeds inline byte limit",
                ));
            }
            preview -= 1;
        }
    }
}

impl ToolExecutor for BoundedEvidenceWorkspace {
    fn available_tools(&self) -> BTreeSet<String> {
        self.workspace.available_tools()
    }
    fn allowed_commands(&self) -> &[Vec<String>] {
        &self.workspace.policy.allowed_commands
    }
    fn modified_files(&self) -> Vec<String> {
        self.workspace.modified_files()
    }
    fn execute(&mut self, action: &ToolAction) -> String {
        self.execute(action, None)
    }
    fn execute_for_resume(&mut self, action: &ToolAction, replay_call_id: Option<&str>) -> String {
        self.execute_for_resume(action, replay_call_id)
    }
}
