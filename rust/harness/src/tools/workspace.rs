//! Sandboxed workspace tools with `openat(O_NOFOLLOW)`, atomic writes,
//! and process-group command timeouts.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use super::receipts::{EffectReceipt, ReceiptStore};
use crate::protocol::{sha256_hex, AgentError, ToolAction, ToolExecutor};
use serde_json::Value;

/// Operator approval decision returned by a confirmation callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovalDecision {
    pub approved: bool,
    pub reason: String,
}

impl ApprovalDecision {
    pub fn approve() -> Self {
        Self {
            approved: true,
            reason: String::new(),
        }
    }

    pub fn deny(reason: impl Into<String>) -> Result<Self, AgentError> {
        let reason = reason.into();
        if reason.trim().is_empty() {
            return Err(AgentError::new(
                "denial requires a nonblank operator reason",
            ));
        }
        Ok(Self {
            approved: false,
            reason,
        })
    }
}

/// Policy bounding all tool operations inside one workspace root.
#[derive(Debug, Clone)]
pub struct ToolPolicy {
    pub root: PathBuf,
    pub max_file_bytes: usize,
    pub max_list_entries: usize,
    pub allow_writes: bool,
    pub allowed_commands: Vec<Vec<String>>,
    pub max_write_bytes: usize,
    pub command_timeout: Duration,
}

impl ToolPolicy {
    pub fn new(root: impl AsRef<Path>) -> Result<Self, AgentError> {
        let raw = root.as_ref();
        let meta =
            fs::symlink_metadata(raw).map_err(|_| AgentError::new("workspace root must exist"))?;
        if meta.file_type().is_symlink() {
            return Err(AgentError::new("workspace root must not be a symlink"));
        }
        if !meta.is_dir() {
            return Err(AgentError::new("workspace root must be a directory"));
        }
        let canonical = fs::canonicalize(raw)
            .map_err(|e| AgentError::new(format!("workspace root invalid: {e}")))?;
        Ok(Self {
            root: canonical,
            max_file_bytes: 64 * 1024,
            max_list_entries: 200,
            allow_writes: false,
            allowed_commands: Vec::new(),
            max_write_bytes: 64 * 1024,
            command_timeout: Duration::from_secs(30),
        })
    }

    pub fn with_writes(mut self, allow: bool) -> Self {
        self.allow_writes = allow;
        self
    }

    pub fn with_allowed_commands(mut self, commands: Vec<Vec<String>>) -> Result<Self, AgentError> {
        for cmd in &commands {
            if cmd.is_empty() || cmd.iter().any(|p| p.is_empty() || p.contains('\0')) {
                return Err(AgentError::new(
                    "allowed commands must contain non-empty strings without NUL",
                ));
            }
        }
        self.allowed_commands = commands;
        Ok(self)
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Result<Self, AgentError> {
        if timeout.is_zero() {
            return Err(AgentError::new("command timeout must be positive"));
        }
        self.command_timeout = timeout;
        Ok(self)
    }
}

pub type ApprovalFn = Box<dyn Fn(&ToolAction) -> ApprovalDecision + Send + Sync>;

/// Sandboxed workspace executing file and command tools under one policy.
pub struct Workspace {
    pub policy: ToolPolicy,
    root_fd: OwnedFd,
    confirm_tool: Option<ApprovalFn>,
    pub receipt_store: ReceiptStore,
    observed: HashMap<String, String>,
    modified: BTreeSet<String>,
    next_call_number: usize,
    next_tmp_id: u64,
}

impl Workspace {
    pub fn new(
        policy: ToolPolicy,
        confirm_tool: Option<ApprovalFn>,
        receipt_store: ReceiptStore,
    ) -> Result<Self, AgentError> {
        let root_fd = open_dir_nofollow(&policy.root)?;
        Ok(Self {
            policy,
            root_fd,
            confirm_tool,
            receipt_store,
            observed: HashMap::new(),
            modified: BTreeSet::new(),
            next_call_number: 1,
            next_tmp_id: 1,
        })
    }

    pub fn available_tools(&self) -> BTreeSet<String> {
        let mut tools: BTreeSet<String> = ["list_files", "read_file"]
            .into_iter()
            .map(String::from)
            .collect();
        if self.policy.allow_writes {
            tools.insert("write_file".into());
            tools.insert("edit_file".into());
        }
        if !self.policy.allowed_commands.is_empty() {
            tools.insert("run_command".into());
        }
        tools
    }

    pub fn modified_files(&self) -> Vec<String> {
        self.modified.iter().cloned().collect()
    }

    /// Validate relative path components and reject traversal, symlinks, and secrets.
    fn parse_relative_components(&self, raw: &str) -> Result<Vec<String>, AgentError> {
        if raw.trim().is_empty() || raw.contains('\0') {
            return Err(AgentError::new("path must be a non-empty relative path"));
        }
        let path = Path::new(raw);
        if path.is_absolute() {
            return Err(AgentError::new(
                "absolute paths and parent traversal are not allowed",
            ));
        }
        let mut parts = Vec::new();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(AgentError::new(
                        "absolute paths and parent traversal are not allowed",
                    ));
                }
                Component::Normal(os) => {
                    let s = os
                        .to_str()
                        .ok_or_else(|| AgentError::new(format!("invalid workspace path: {raw}")))?;
                    if is_protected_component(s) {
                        return Err(AgentError::new(format!("protected path: {raw}")));
                    }
                    parts.push(s.to_string());
                }
            }
        }
        Ok(parts)
    }

    /// Walk directories from `root_fd` using `openat(O_NOFOLLOW | O_DIRECTORY)`
    /// to prevent TOCTOU symlink escapes.
    fn open_parent_dir(&self, parts: &[String], raw: &str) -> Result<OwnedFd, AgentError> {
        let mut cur = dup_fd(&self.root_fd)?;
        for part in parts {
            cur = openat_component(
                cur.as_raw_fd(),
                part,
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_DIRECTORY,
                raw,
            )?;
        }
        Ok(cur)
    }

    fn resolve_existing_file_fd(&self, raw: &str) -> Result<(String, File), AgentError> {
        let parts = self.parse_relative_components(raw)?;
        if parts.is_empty() {
            return Err(AgentError::new(format!(
                "path must be a regular file: {raw}"
            )));
        }
        let (parent_parts, leaf) = parts.split_at(parts.len() - 1);
        let parent_fd = self.open_parent_dir(parent_parts, raw)?;
        let fd = openat_component(
            parent_fd.as_raw_fd(),
            &leaf[0],
            libc::O_RDONLY | libc::O_NOFOLLOW,
            raw,
        )?;
        let file = File::from(fd);
        let meta = file
            .metadata()
            .map_err(|e| AgentError::new(format!("cannot read file: {raw}: {e}")))?;
        if !meta.is_file() {
            return Err(AgentError::new(format!(
                "path must be a regular file: {raw}"
            )));
        }
        Ok((parts.join("/"), file))
    }

    pub fn list_files(&self, raw: &str) -> Result<String, AgentError> {
        let parts = self.parse_relative_components(raw)?;
        // Validate every directory component with openat(O_NOFOLLOW | O_DIRECTORY).
        let _dir_fd = self.open_parent_dir(&parts, raw)?;
        let mut dir_path = self.policy.root.clone();
        for p in &parts {
            dir_path.push(p);
        }
        let mut entries: Vec<String> = fs::read_dir(&dir_path)
            .map_err(|e| AgentError::new(format!("cannot list directory: {raw}: {e}")))?
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        entries.sort();

        let mut lines = Vec::new();
        for name in entries {
            if is_protected_component(&name) {
                continue;
            }
            let full = dir_path.join(&name);
            let meta = match fs::symlink_metadata(&full) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            let kind = if meta.is_file() {
                "file"
            } else if meta.is_dir() {
                "dir"
            } else {
                continue;
            };
            let rel = if parts.is_empty() {
                name
            } else {
                format!("{}/{name}", parts.join("/"))
            };
            lines.push(format!("{kind} {rel}"));
            if lines.len() >= self.policy.max_list_entries {
                break;
            }
        }
        if lines.is_empty() {
            Ok("(empty directory)".to_string())
        } else {
            Ok(lines.join("\n"))
        }
    }

    pub fn read_file(&mut self, raw: &str) -> Result<String, AgentError> {
        let (rel, mut file) = self.resolve_existing_file_fd(raw)?;
        let limit = self.policy.max_file_bytes;
        let meta = file
            .metadata()
            .map_err(|e| AgentError::new(format!("cannot read file: {raw}: {e}")))?;
        if meta.len() as usize > limit {
            return Err(AgentError::new(format!(
                "file exceeds {limit} bytes: {raw}"
            )));
        }
        let mut data = Vec::new();
        Read::by_ref(&mut file)
            .take((limit + 1) as u64)
            .read_to_end(&mut data)
            .map_err(|e| AgentError::new(format!("cannot read file: {raw}: {e}")))?;
        if data.len() > limit {
            return Err(AgentError::new(format!(
                "file exceeds {limit} bytes: {raw}"
            )));
        }
        let content = String::from_utf8(data.clone())
            .map_err(|_| AgentError::new(format!("file must contain valid UTF-8: {raw}")))?;
        self.observed.insert(rel, sha256_hex(&data));
        Ok(content)
    }

    /// Read raw file bytes under workspace path/symlink restrictions without mutating
    /// observation history (used by pure outcome evaluation).
    pub fn read_file_bytes_readonly(&self, raw: &str) -> Result<Vec<u8>, AgentError> {
        let (_rel, mut file) = self.resolve_existing_file_fd(raw)?;
        let mut data = Vec::new();
        file.read_to_end(&mut data)
            .map_err(|e| AgentError::new(format!("cannot read file: {raw}: {e}")))?;
        Ok(data)
    }

    /// Read exact UTF-8 file contents without mutating observation history.
    pub fn read_file_utf8_readonly(&self, raw: &str) -> Result<String, AgentError> {
        let data = self.read_file_bytes_readonly(raw)?;
        String::from_utf8(data)
            .map_err(|_| AgentError::new(format!("file must contain valid UTF-8: {raw}")))
    }

    fn approve(&self, action: &ToolAction) -> Result<(), AgentError> {
        let Some(ref cb) = self.confirm_tool else {
            return Err(AgentError::new("operator denied the tool action"));
        };
        let decision = cb(action);
        if decision.approved {
            Ok(())
        } else if decision.reason.trim().is_empty() {
            Err(AgentError::new("operator denied the tool action"))
        } else {
            Err(AgentError::new(format!(
                "operator denied the tool action: {}",
                decision.reason
            )))
        }
    }

    fn check_mutation_target(
        &self,
        raw: &str,
    ) -> Result<(Vec<String>, String, Option<String>), AgentError> {
        if !self.policy.allow_writes {
            return Err(AgentError::new("writes are not enabled"));
        }
        let parts = self.parse_relative_components(raw)?;
        if parts.is_empty() {
            return Err(AgentError::new(format!(
                "path must be a regular file: {raw}"
            )));
        }
        let (parent_parts, leaf) = parts.split_at(parts.len() - 1);
        let parent_fd = self
            .open_parent_dir(parent_parts, raw)
            .map_err(|_| AgentError::new("parent directory must already exist"))?;
        let rel = parts.join("/");
        // Check if target already exists using openat(O_NOFOLLOW).
        match openat_component(
            parent_fd.as_raw_fd(),
            &leaf[0],
            libc::O_RDONLY | libc::O_NOFOLLOW,
            raw,
        ) {
            Ok(fd) => {
                let meta = File::from(fd)
                    .metadata()
                    .map_err(|e| AgentError::new(format!("cannot inspect file: {raw}: {e}")))?;
                if !meta.is_file() {
                    return Err(AgentError::new(format!(
                        "path must be a regular file: {raw}"
                    )));
                }
                let expected =
                    self.observed.get(&rel).cloned().ok_or_else(|| {
                        AgentError::new("read the existing file before changing it")
                    })?;
                Ok((parts, rel, Some(expected)))
            }
            Err(err) => {
                if err.0.contains("symlinks are not allowed") {
                    return Err(err);
                }
                Ok((parts, rel, None))
            }
        }
    }

    fn replace_atomic(
        &mut self,
        raw: &str,
        parts: &[String],
        rel: &str,
        proposed: &[u8],
        expected: Option<&str>,
    ) -> Result<(), AgentError> {
        let (parent_parts, leaf) = parts.split_at(parts.len() - 1);
        let parent_fd = self.open_parent_dir(parent_parts, raw)?;
        let leaf_name = &leaf[0];

        // Post-approval staleness & symlink recheck before mutating disk.
        match expected {
            None => {
                if openat_component(
                    parent_fd.as_raw_fd(),
                    leaf_name,
                    libc::O_RDONLY | libc::O_NOFOLLOW,
                    raw,
                )
                .is_ok()
                {
                    return Err(AgentError::new("file changed since it was read"));
                }
            }
            Some(expected_hash) => {
                let fd = openat_component(
                    parent_fd.as_raw_fd(),
                    leaf_name,
                    libc::O_RDONLY | libc::O_NOFOLLOW,
                    raw,
                )
                .map_err(|_| AgentError::new("file changed since it was read"))?;
                let mut current = Vec::new();
                File::from(fd)
                    .take((self.policy.max_file_bytes + 1) as u64)
                    .read_to_end(&mut current)
                    .map_err(|e| AgentError::new(format!("cannot read file: {raw}: {e}")))?;
                if current.len() > self.policy.max_file_bytes
                    || sha256_hex(&current) != expected_hash
                {
                    return Err(AgentError::new("file changed since it was read"));
                }
            }
        }

        // Write to a unique sibling temp file, fsync, and renameat atomically.
        let target_cstr = CString::new(leaf_name.as_bytes()).unwrap();
        let (tmp_cstr, tmp_fd) = loop {
            self.next_tmp_id += 1;
            let tmp_name = format!(".agent-{}-{}.tmp", std::process::id(), self.next_tmp_id);
            let candidate = CString::new(tmp_name.as_bytes()).unwrap();
            let fd = unsafe {
                libc::openat(
                    parent_fd.as_raw_fd(),
                    candidate.as_ptr(),
                    libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW,
                    0o600,
                )
            };
            if fd >= 0 {
                break (candidate, fd);
            }
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EEXIST) {
                continue;
            }
            return Err(AgentError::new(format!(
                "cannot create temp file for {raw}: {err}"
            )));
        };
        let mut tmp_file = unsafe { File::from_raw_fd(tmp_fd) };
        let write_res = tmp_file
            .write_all(proposed)
            .and_then(|_| tmp_file.sync_all());
        drop(tmp_file);
        if let Err(err) = write_res {
            unsafe {
                libc::unlinkat(parent_fd.as_raw_fd(), tmp_cstr.as_ptr(), 0);
            }
            return Err(AgentError::new(format!("cannot write file {raw}: {err}")));
        }

        let rc = unsafe {
            libc::renameat(
                parent_fd.as_raw_fd(),
                tmp_cstr.as_ptr(),
                parent_fd.as_raw_fd(),
                target_cstr.as_ptr(),
            )
        };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            unsafe {
                libc::unlinkat(parent_fd.as_raw_fd(), tmp_cstr.as_ptr(), 0);
            }
            return Err(AgentError::new(format!("cannot replace file {raw}: {err}")));
        }

        self.modified.insert(rel.to_string());
        self.observed.insert(rel.to_string(), sha256_hex(proposed));
        Ok(())
    }

    pub fn write_file(&mut self, raw: &str, content: &str) -> Result<String, AgentError> {
        let (parts, rel, expected) = self.check_mutation_target(raw)?;
        let proposed = content.as_bytes();
        if proposed.len() > self.policy.max_write_bytes {
            return Err(AgentError::new(format!(
                "write exceeds {} bytes",
                self.policy.max_write_bytes
            )));
        }
        let mut args = BTreeMap::new();
        args.insert("path".into(), Value::String(raw.to_string()));
        args.insert("content".into(), Value::String(content.to_string()));
        self.approve(&ToolAction::new("write_file", args))?;
        self.replace_atomic(raw, &parts, &rel, proposed, expected.as_deref())?;
        Ok(format!("wrote {rel}"))
    }

    pub fn edit_file(&mut self, raw: &str, old: &str, new: &str) -> Result<String, AgentError> {
        if old.is_empty() {
            return Err(AgentError::new("old must be a non-empty string"));
        }
        let (parts, rel, expected) = self.check_mutation_target(raw)?;
        let expected_hash = expected
            .as_deref()
            .ok_or_else(|| AgentError::new("read the existing file before changing it"))?;
        let (_, mut file) = self.resolve_existing_file_fd(raw)?;
        let mut data = Vec::new();
        Read::by_ref(&mut file)
            .take((self.policy.max_file_bytes + 1) as u64)
            .read_to_end(&mut data)
            .map_err(|e| AgentError::new(format!("cannot read file: {raw}: {e}")))?;
        if data.len() > self.policy.max_file_bytes {
            return Err(AgentError::new(format!(
                "file exceeds {} bytes: {raw}",
                self.policy.max_file_bytes
            )));
        }
        let content = String::from_utf8(data)
            .map_err(|_| AgentError::new(format!("file must contain valid UTF-8: {raw}")))?;
        if content.matches(old).count() != 1 {
            return Err(AgentError::new("old must occur exactly once"));
        }
        let updated = content.replacen(old, new, 1);
        let proposed = updated.as_bytes();
        if proposed.len() > self.policy.max_write_bytes {
            return Err(AgentError::new(format!(
                "write exceeds {} bytes",
                self.policy.max_write_bytes
            )));
        }
        let mut args = BTreeMap::new();
        args.insert("path".into(), Value::String(raw.to_string()));
        args.insert("old".into(), Value::String(old.to_string()));
        args.insert("new".into(), Value::String(new.to_string()));
        self.approve(&ToolAction::new("edit_file", args))?;
        self.replace_atomic(raw, &parts, &rel, proposed, Some(expected_hash))?;
        Ok(format!("edited {rel}"))
    }

    /// Run one exact allowlisted `argv` without a shell, in its own process group,
    /// killing the entire process group on timeout.
    pub fn run_command(&self, argv: &[String]) -> Result<String, AgentError> {
        if argv.is_empty() || argv.iter().any(|p| p.is_empty() || p.contains('\0')) {
            return Err(AgentError::new(
                "argv must contain non-empty strings without NUL",
            ));
        }
        if !self.policy.allowed_commands.iter().any(|c| c == argv) {
            return Err(AgentError::new("command is not allowed"));
        }
        let mut args = BTreeMap::new();
        args.insert(
            "argv".into(),
            Value::Array(argv.iter().cloned().map(Value::String).collect()),
        );
        self.approve(&ToolAction::new("run_command", args))?;

        let mut cmd = Command::new(&argv[0]);
        cmd.args(&argv[1..])
            .current_dir(&self.policy.root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // Put child in its own process group so timeout kills every descendant process.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = cmd
            .spawn()
            .map_err(|e| AgentError::new(format!("cannot run command: {e}")))?;
        let pgid = child.id() as libc::pid_t;
        let limit = self.policy.max_file_bytes;

        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let t_out = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut r) = stdout_pipe {
                let _ = r.take((limit + 1) as u64).read_to_end(&mut buf);
            }
            buf
        });
        let t_err = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(ref mut r) = stderr_pipe {
                let _ = r.take((limit + 1) as u64).read_to_end(&mut buf);
            }
            buf
        });

        let deadline = Instant::now() + self.policy.command_timeout;
        let status_str = loop {
            match child.try_wait() {
                Ok(Some(st)) => break st.code().unwrap_or(-1).to_string(),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        unsafe {
                            libc::kill(-pgid, libc::SIGKILL);
                        }
                        let _ = child.wait();
                        break "timeout".to_string();
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    unsafe {
                        libc::kill(-pgid, libc::SIGKILL);
                    }
                    let _ = child.wait();
                    return Err(AgentError::new(format!("cannot run command: {e}")));
                }
            }
        };

        let mut combined = t_out.join().unwrap_or_default();
        combined.extend_from_slice(&t_err.join().unwrap_or_default());
        combined.truncate(limit);
        let text = String::from_utf8_lossy(&combined).into_owned();
        Ok(format!("status: {status_str}\noutput:\n{text}"))
    }

    /// Dispatch a validated tool action, returning recoverable errors as `"error: ..."`.
    pub fn execute(&mut self, action: &ToolAction, tool_call_id: Option<&str>) -> String {
        match self.execute_inner(action, tool_call_id) {
            Ok(out) => out,
            Err(err) => format!("error: {err}"),
        }
    }

    /// Execute a tool action while deduplicating an already-receipted step on crash-recovery resume.
    ///
    /// If `replay_call_id` matches an existing receipt with identical `tool` and `arguments`,
    /// returns the cached receipt result without re-executing side effects or re-prompting approval.
    /// If `replay_call_id` already exists for a different action (e.g. operator steering changed the
    /// next action), falls back to allocating a fresh non-colliding call ID.
    pub fn execute_for_resume(
        &mut self,
        action: &ToolAction,
        replay_call_id: Option<&str>,
    ) -> String {
        if let Some(cid) = replay_call_id {
            if matches!(
                action.tool.as_str(),
                "write_file" | "edit_file" | "run_command"
            ) {
                if let Some(prev) = self.receipt_store.get(cid) {
                    if prev.tool == action.tool && prev.arguments == action.arguments {
                        for artifact in &prev.changed_artifacts {
                            self.modified.insert(artifact.clone());
                        }
                        return prev.result.clone();
                    }
                    return self.execute(action, None);
                }
                return self.execute(action, Some(cid));
            }
        }
        self.execute(action, None)
    }

    fn execute_inner(
        &mut self,
        action: &ToolAction,
        tool_call_id: Option<&str>,
    ) -> Result<String, AgentError> {
        if !self.available_tools().contains(&action.tool) {
            return Err(AgentError::new(format!(
                "tool is not enabled: {}",
                action.tool
            )));
        }
        if action.tool == "list_files" {
            let p = action
                .arguments
                .get("path")
                .and_then(|v| v.as_str())
                .unwrap_or(".");
            return self.list_files(p);
        }
        if action.tool == "read_file" {
            let p = action
                .arguments
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| AgentError::new("missing path"))?;
            return self.read_file(p);
        }

        let call_id = match tool_call_id {
            Some(id) => {
                if id.is_empty() {
                    return Err(AgentError::new("tool call id must be a non-empty string"));
                }
                id.to_string()
            }
            None => loop {
                let candidate = format!("call-{}", self.next_call_number);
                self.next_call_number += 1;
                if self.receipt_store.get(&candidate).is_none() {
                    break candidate;
                }
            },
        };

        // Idempotent replay on identical retries; reject conflicting call-ID reuse.
        if let Some(prev) = self.receipt_store.get(&call_id) {
            if prev.tool != action.tool || prev.arguments != action.arguments {
                return Err(AgentError::new("tool call id already used"));
            }
            for artifact in &prev.changed_artifacts {
                self.modified.insert(artifact.clone());
            }
            return Ok(prev.result.clone());
        }

        let mut artifacts = Vec::new();
        let result = match action.tool.as_str() {
            "write_file" => {
                let path = action
                    .arguments
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AgentError::new("missing path"))?;
                let content = action
                    .arguments
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AgentError::new("missing content"))?;
                let res = self.write_file(path, content)?;
                let rel = self.parse_relative_components(path)?.join("/");
                artifacts.push(rel);
                res
            }
            "edit_file" => {
                let path = action
                    .arguments
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AgentError::new("missing path"))?;
                let old = action
                    .arguments
                    .get("old")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AgentError::new("missing old"))?;
                let new = action
                    .arguments
                    .get("new")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| AgentError::new("missing new"))?;
                let res = self.edit_file(path, old, new)?;
                let rel = self.parse_relative_components(path)?.join("/");
                artifacts.push(rel);
                res
            }
            "run_command" => {
                let raw_argv = action
                    .arguments
                    .get("argv")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| AgentError::new("argv must be array"))?;
                let mut argv = Vec::with_capacity(raw_argv.len());
                for item in raw_argv {
                    let s = item
                        .as_str()
                        .ok_or_else(|| AgentError::new("argv must contain strings"))?;
                    argv.push(s.to_string());
                }
                self.run_command(&argv)?
            }
            other => return Err(AgentError::new(format!("unknown tool: {other}"))),
        };

        let exit_state = if action.tool == "run_command" && !result.starts_with("status: 0\n") {
            "error"
        } else {
            "ok"
        };
        let receipt = EffectReceipt::new(
            call_id,
            action.tool.clone(),
            action.arguments.clone(),
            exit_state,
            result.clone(),
            artifacts,
        )?;
        self.receipt_store.put(receipt)?;
        Ok(result)
    }
}

fn is_protected_component(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        ".git"
            | ".env"
            | ".ssh"
            | ".aws"
            | ".netrc"
            | ".npmrc"
            | "credentials"
            | "credentials.json"
            | "id_rsa"
            | "id_dsa"
            | "id_ecdsa"
            | "id_ed25519"
    ) || lower.starts_with(".env.")
        || lower.starts_with("credentials")
        || lower.starts_with("id_")
        || lower.ends_with(".pem")
        || lower.ends_with(".key")
        || lower.ends_with(".p12")
        || lower.ends_with(".pfx")
}

fn open_dir_nofollow(path: &Path) -> Result<OwnedFd, AgentError> {
    let cstr = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| AgentError::new("workspace root contains NUL"))?;
    let fd = unsafe {
        libc::open(
            cstr.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW,
        )
    };
    if fd < 0 {
        return Err(AgentError::new(format!(
            "cannot open workspace root: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

fn dup_fd(fd: &OwnedFd) -> Result<OwnedFd, AgentError> {
    let duped = unsafe { libc::dup(fd.as_raw_fd()) };
    if duped < 0 {
        return Err(AgentError::new(format!(
            "dup failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(duped) })
}

fn openat_component(
    dir_fd: libc::c_int,
    name: &str,
    flags: libc::c_int,
    raw: &str,
) -> Result<OwnedFd, AgentError> {
    let cstr = CString::new(name.as_bytes())
        .map_err(|_| AgentError::new(format!("invalid workspace path: {raw}")))?;
    let fd = unsafe { libc::openat(dir_fd, cstr.as_ptr(), flags) };
    if fd < 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ELOOP) {
            return Err(AgentError::new(format!("symlinks are not allowed: {raw}")));
        }
        return Err(AgentError::new(format!(
            "invalid workspace path: {raw}: {err}"
        )));
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

impl ToolExecutor for Workspace {
    fn available_tools(&self) -> BTreeSet<String> {
        self.available_tools()
    }
    fn allowed_commands(&self) -> &[Vec<String>] {
        &self.policy.allowed_commands
    }
    fn modified_files(&self) -> Vec<String> {
        self.modified_files()
    }
    fn execute(&mut self, action: &ToolAction) -> String {
        self.execute(action, None)
    }
    fn execute_for_resume(&mut self, action: &ToolAction, replay_call_id: Option<&str>) -> String {
        self.execute_for_resume(action, replay_call_id)
    }
}
