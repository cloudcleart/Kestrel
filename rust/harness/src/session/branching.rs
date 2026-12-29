//! Week 4, Day 8: fork, steer, evaluate, and select isolated agent branches.
//!
//! Mirrors `tiny_llm.harness.branching` without coupling `kestrel-agent` to
//! in-process MLX model weights or dense KV tensors: branches validate strict
//! checkpoint prefix extension, execute against an OpenAI HTTP endpoint (reusing
//! server-side `PrefixTrie` KV cache in `kestrel-gateway` / `ServingWorker`) or
//! any deterministic async generator, isolate filesystem & receipt state, and
//! enforce explicit passing-branch selection.

use std::fs;
use std::future::Future;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::eval::{evaluate_run, EvaluationCase, EvaluationReport};
use crate::model_client::OpenAiClient;
use crate::protocol::{AgentError, ChatMessage};
use crate::session::r#loop::{resume_agent_with_step_gen, StepGenerator};
use crate::session::{AgentCheckpoint, AgentLimits, AgentRun};
use crate::tools::Workspace;

/// Logical prefix reuse facts reported for a forked branch continuation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PrefixReuse {
    pub reused_tokens: usize,
    pub layer_offsets: Vec<usize>,
    pub avoided_prefill_tokens: usize,
}

/// Declarative specification for one steered branch candidate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchSpec {
    pub name: String,
    pub steering: String,
}

impl BranchSpec {
    pub fn new(name: impl Into<String>, steering: impl Into<String>) -> Result<Self, AgentError> {
        let spec = Self {
            name: name.into(),
            steering: steering.into(),
        };
        spec.validate()?;
        Ok(spec)
    }

    pub fn validate(&self) -> Result<(), AgentError> {
        if self.name.trim().is_empty() {
            return Err(AgentError::new("branch name must not be blank"));
        }
        if self.steering.trim().is_empty() {
            return Err(AgentError::new("steering note must not be blank"));
        }
        Ok(())
    }
}

/// One steered branch run, its pure observable evaluation report, and prefix reuse metadata.
#[derive(Debug, Clone, Serialize)]
pub struct BranchOutcome {
    pub name: String,
    pub steering: String,
    pub run: AgentRun,
    pub report: EvaluationReport,
    pub reuse: PrefixReuse,
}

/// Generator interface for branch continuations that also reports logical prefix reuse.
pub trait BranchGenerator {
    fn generate<'a>(
        &'a mut self,
        messages: &'a [ChatMessage],
    ) -> impl Future<Output = Result<String, String>> + Send + 'a;

    fn reuse(&self) -> PrefixReuse;
}

/// Validates that `messages` strictly extends the saved checkpoint message prefix
/// and adds at least one trailing message (steering or follow-up turn).
fn validate_prefix_extension(
    saved_prefix: &[(String, String)],
    messages: &[ChatMessage],
) -> Result<(), String> {
    if messages.len() <= saved_prefix.len() {
        return Err("steered prompt must add tokens after the saved prefix".to_string());
    }
    for (idx, (role, content)) in saved_prefix.iter().enumerate() {
        if messages[idx].role != *role || messages[idx].content != *content {
            return Err("steered prompt does not extend the saved token prefix".to_string());
        }
    }
    Ok(())
}

/// Prefix-validating branch generator wrapping an [`OpenAiClient`] talking to an
/// OpenAI-compatible HTTP server (such as `kestrel-gateway` with `PrefixTrie` caching).
#[derive(Clone)]
pub struct HttpBranchGenerator {
    client: OpenAiClient,
    checkpoint: AgentCheckpoint,
    restored: bool,
    response_index: usize,
    reuse: PrefixReuse,
}

impl HttpBranchGenerator {
    /// Bind a fresh HTTP branch generator to one validated [`AgentCheckpoint`].
    pub fn from_checkpoint(
        client: OpenAiClient,
        checkpoint: AgentCheckpoint,
    ) -> Result<Self, AgentError> {
        checkpoint.validate()?;
        let reused = checkpoint.model.cached_token_ids.len();
        let offsets = checkpoint.model.layer_offsets.clone();
        Ok(Self {
            client,
            response_index: checkpoint.model.response_index,
            reuse: PrefixReuse {
                reused_tokens: reused,
                layer_offsets: offsets,
                avoided_prefill_tokens: reused,
            },
            checkpoint,
            restored: false,
        })
    }

    /// Verify and bind the checkpoint before allowing branch generation.
    pub fn restore_checkpoint(&mut self, checkpoint: &AgentCheckpoint) -> Result<(), AgentError> {
        checkpoint.validate()?;
        if *checkpoint != self.checkpoint {
            return Err(AgentError::new(
                "model checkpoint does not match the saved prefix",
            ));
        }
        self.response_index = checkpoint.model.response_index;
        self.restored = true;
        Ok(())
    }

    /// Fork an isolated branch handle sharing only immutable checkpoint metadata and HTTP pool.
    pub fn fork(&self) -> Self {
        Self {
            client: self.client.clone(),
            checkpoint: self.checkpoint.clone(),
            restored: false,
            response_index: self.checkpoint.model.response_index,
            reuse: self.reuse.clone(),
        }
    }

    pub fn response_index(&self) -> usize {
        self.response_index
    }
}

impl BranchGenerator for HttpBranchGenerator {
    async fn generate<'a>(&'a mut self, messages: &'a [ChatMessage]) -> Result<String, String> {
        if !self.restored {
            return Err("restore the checkpoint before generating".to_string());
        }
        validate_prefix_extension(&self.checkpoint.messages, messages)?;
        let (text, usage) = self
            .client
            .complete_with_usage(messages)
            .await
            .map_err(|e| e.to_string())?;
        self.response_index += 1;

        let saved_tokens = self.checkpoint.model.cached_token_ids.len();
        if saved_tokens > 0 {
            self.reuse = PrefixReuse {
                reused_tokens: saved_tokens,
                layer_offsets: self.checkpoint.model.layer_offsets.clone(),
                avoided_prefill_tokens: saved_tokens,
            };
        } else if let Some(u) = usage {
            // When the checkpoint was taken over HTTP without local token IDs, track
            // the prompt prefix count reported by the server on the first turn.
            let prefix_est = self
                .reuse
                .reused_tokens
                .max(u.prompt_tokens.min(u.prompt_tokens.saturating_sub(1)));
            self.reuse = PrefixReuse {
                reused_tokens: prefix_est,
                layer_offsets: self.checkpoint.model.layer_offsets.clone(),
                avoided_prefill_tokens: prefix_est,
            };
        }
        Ok(text)
    }

    fn reuse(&self) -> PrefixReuse {
        self.reuse.clone()
    }
}

/// Generic prefix-validating branch generator wrapping any async closure,
/// useful for deterministic unit/integration testing without an HTTP server.
pub struct PrefixTrackingGenerator<F> {
    checkpoint: AgentCheckpoint,
    restored: bool,
    response_index: usize,
    reuse: PrefixReuse,
    handler: F,
}

impl<F> PrefixTrackingGenerator<F> {
    pub fn new<Fut>(checkpoint: AgentCheckpoint, handler: F) -> Result<Self, AgentError>
    where
        F: FnMut(&[ChatMessage]) -> Fut + Send,
        Fut: Future<Output = Result<String, String>> + Send + 'static,
    {
        checkpoint.validate()?;
        let reused = checkpoint.model.cached_token_ids.len();
        let offsets = checkpoint.model.layer_offsets.clone();
        Ok(Self {
            response_index: checkpoint.model.response_index,
            reuse: PrefixReuse {
                reused_tokens: reused,
                layer_offsets: offsets,
                avoided_prefill_tokens: reused,
            },
            checkpoint,
            restored: false,
            handler,
        })
    }

    pub fn restore_checkpoint(&mut self, checkpoint: &AgentCheckpoint) -> Result<(), AgentError> {
        checkpoint.validate()?;
        if *checkpoint != self.checkpoint {
            return Err(AgentError::new(
                "model checkpoint does not match the saved prefix",
            ));
        }
        self.response_index = checkpoint.model.response_index;
        self.restored = true;
        Ok(())
    }

    pub fn fork_with<G, Fut>(&self, handler: G) -> PrefixTrackingGenerator<G>
    where
        G: FnMut(&[ChatMessage]) -> Fut + Send,
        Fut: Future<Output = Result<String, String>> + Send + 'static,
    {
        PrefixTrackingGenerator {
            checkpoint: self.checkpoint.clone(),
            restored: false,
            response_index: self.checkpoint.model.response_index,
            reuse: self.reuse.clone(),
            handler,
        }
    }

    pub fn response_index(&self) -> usize {
        self.response_index
    }
}

impl<F, Fut> BranchGenerator for PrefixTrackingGenerator<F>
where
    F: FnMut(&[ChatMessage]) -> Fut + Send,
    Fut: Future<Output = Result<String, String>> + Send + 'static,
{
    async fn generate<'a>(&'a mut self, messages: &'a [ChatMessage]) -> Result<String, String> {
        if !self.restored {
            return Err("restore the checkpoint before generating".to_string());
        }
        validate_prefix_extension(&self.checkpoint.messages, messages)?;
        let out = (self.handler)(messages).await?;
        self.response_index += 1;
        let saved_tokens = self.checkpoint.model.cached_token_ids.len();
        self.reuse = PrefixReuse {
            reused_tokens: saved_tokens,
            layer_offsets: self.checkpoint.model.layer_offsets.clone(),
            avoided_prefill_tokens: saved_tokens,
        };
        Ok(out)
    }

    fn reuse(&self) -> PrefixReuse {
        self.reuse.clone()
    }
}

/// Deep-copy regular files and subdirectories from `src_root` into a fresh `dst_root`
/// so forked branches execute with isolated filesystem and receipt-log state.
///
/// Rejects symlinks to preserve workspace sandbox invariants.
pub fn fork_workspace_dir(src_root: &Path, dst_root: &Path) -> Result<(), AgentError> {
    let src_meta = fs::symlink_metadata(src_root)
        .map_err(|e| AgentError::new(format!("cannot inspect source workspace: {e}")))?;
    if src_meta.file_type().is_symlink() || !src_meta.is_dir() {
        return Err(AgentError::new(
            "source workspace must be a regular directory",
        ));
    }
    if dst_root.exists() {
        return Err(AgentError::new(
            "destination branch directory must not already exist",
        ));
    }
    fs::create_dir_all(dst_root)
        .map_err(|e| AgentError::new(format!("cannot create branch workspace: {e}")))?;
    copy_dir_recursive(src_root, dst_root)
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), AgentError> {
    let entries = fs::read_dir(src)
        .map_err(|e| AgentError::new(format!("cannot read workspace directory: {e}")))?;
    for entry in entries {
        let entry = entry.map_err(|e| AgentError::new(format!("directory entry error: {e}")))?;
        let src_path = entry.path();
        let meta = fs::symlink_metadata(&src_path)
            .map_err(|e| AgentError::new(format!("cannot stat {}: {e}", src_path.display())))?;
        if meta.file_type().is_symlink() {
            continue;
        }
        let dst_path = dst.join(entry.file_name());
        if meta.is_dir() {
            fs::create_dir_all(&dst_path).map_err(|e| {
                AgentError::new(format!("cannot create dir {}: {e}", dst_path.display()))
            })?;
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if meta.is_file() {
            fs::copy(&src_path, &dst_path).map_err(|e| {
                AgentError::new(format!("cannot copy file {}: {e}", src_path.display()))
            })?;
        }
    }
    Ok(())
}

struct BranchStepAdapter<'g, G>(&'g mut G);

impl<G: BranchGenerator> StepGenerator for BranchStepAdapter<'_, G> {
    async fn next_response(&mut self, messages: &[ChatMessage]) -> Result<String, String> {
        self.0.generate(messages).await
    }
}

/// Resume, evaluate, and retain prefix-reuse facts for one isolated steered branch.
///
/// Evaluates the completed branch run against `workspace` and `workspace.receipt_store`
/// (reloading strictly from disk when `receipt_store` is file-backed).
pub async fn run_branch<G: BranchGenerator>(
    name: &str,
    steering: &str,
    checkpoint: &AgentCheckpoint,
    generator: &mut G,
    workspace: &mut Workspace,
    case: &EvaluationCase,
    limits: AgentLimits,
) -> Result<BranchOutcome, AgentError> {
    let spec = BranchSpec::new(name, steering)?;
    case.validate()?;
    let mut adapter = BranchStepAdapter(generator);
    let run = resume_agent_with_step_gen(
        checkpoint,
        &mut adapter,
        workspace,
        limits,
        Some(&spec.steering),
    )
    .await?;
    let report = evaluate_run(&run, workspace, &workspace.receipt_store, case)?;
    let reuse = generator.reuse();
    Ok(BranchOutcome {
        name: spec.name,
        steering: spec.steering,
        run,
        report,
        reuse,
    })
}

/// Return the single explicitly named passing branch, rejecting blank, missing,
/// duplicate, or failing candidates.
pub fn select_branch<'a>(
    outcomes: &'a [BranchOutcome],
    selected_name: &str,
) -> Result<&'a BranchOutcome, AgentError> {
    if selected_name.trim().is_empty() {
        return Err(AgentError::new("selected branch name must not be blank"));
    }
    let matches: Vec<&BranchOutcome> = outcomes
        .iter()
        .filter(|outcome| outcome.name == selected_name)
        .collect();
    if matches.len() != 1 {
        return Err(AgentError::new(
            "selected name must identify exactly one branch",
        ));
    }
    let selected = matches[0];
    if !selected.report.passed() {
        return Err(AgentError::new(
            "selected branch must pass its evaluation report",
        ));
    }
    Ok(selected)
}

/// Return the first passing branch in declaration order, if any.
pub fn select_first_passing(outcomes: &[BranchOutcome]) -> Option<&BranchOutcome> {
    outcomes.iter().find(|outcome| outcome.report.passed())
}
