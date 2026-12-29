//! Validated bounded agent execution loop with budget enforcement, steering, and resume.

use std::future::Future;

use super::checkpoint::AgentCheckpoint;
use super::steering::append_steering;
use crate::protocol::{
    build_system_prompt, initial_messages, parse_action, AgentAction, AgentError, ChatMessage,
    ToolExecutor,
};
use serde::Serialize;

/// Budgets guaranteeing every agent run terminates cleanly.
#[derive(Debug, Clone, Copy)]
pub struct AgentLimits {
    pub max_steps: usize,
    pub max_context_chars: usize,
    pub max_invalid_actions: usize,
    pub max_identical_actions: usize,
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self {
            max_steps: 8,
            max_context_chars: 48_000,
            max_invalid_actions: 3,
            max_identical_actions: 2,
        }
    }
}

impl AgentLimits {
    pub fn validate(&self) -> Result<(), AgentError> {
        if self.max_steps == 0
            || self.max_context_chars == 0
            || self.max_invalid_actions == 0
            || self.max_identical_actions == 0
        {
            return Err(AgentError::new("agent limits must be positive"));
        }
        Ok(())
    }
}

/// One auditable model/action/observation step.
#[derive(Debug, Clone, Serialize)]
pub struct AgentEvent {
    pub step: usize,
    pub response: String,
    pub tool: Option<String>,
    pub result: Option<String>,
}

/// Structured outcome of one bounded agent run.
#[derive(Debug, Clone, Serialize)]
pub struct AgentRun {
    pub completed: bool,
    pub reason: String,
    pub final_answer: Option<String>,
    pub events: Vec<AgentEvent>,
    pub modified_files: Vec<String>,
    #[serde(skip)]
    pub messages: Vec<ChatMessage>,
}

/// Run a bounded validated agent loop from a fresh task.
pub async fn run_agent<F, Fut, W>(
    task: &str,
    generate: F,
    workspace: &mut W,
    limits: AgentLimits,
    steer: Option<&str>,
) -> Result<AgentRun, AgentError>
where
    F: FnMut(&[ChatMessage]) -> Fut,
    Fut: std::future::Future<Output = Result<String, String>>,
    W: ToolExecutor,
{
    if task.trim().is_empty() {
        return Err(AgentError::new("task must not be empty"));
    }
    limits.validate()?;
    let sys = build_system_prompt(&workspace.available_tools(), workspace.allowed_commands());
    let mut messages = initial_messages(task, sys);
    append_steering(&mut messages, steer);
    let mut gen = FnStepGenerator(generate);
    run_from_messages(messages, &mut gen, workspace, limits, None).await
}

/// Resume a validated [`AgentCheckpoint`] with optional operator steering.
///
/// Side-effecting steps that were already persisted to the workspace's receipt store
/// before a crash are deduplicated by deterministic call index (`call-N`) so resuming
/// returns the cached receipt without re-executing side effects.
pub async fn resume_agent<F, Fut, W>(
    checkpoint: &AgentCheckpoint,
    generate: F,
    workspace: &mut W,
    limits: AgentLimits,
    steer: Option<&str>,
) -> Result<AgentRun, AgentError>
where
    F: FnMut(&[ChatMessage]) -> Fut,
    Fut: std::future::Future<Output = Result<String, String>>,
    W: ToolExecutor,
{
    let mut gen = FnStepGenerator(generate);
    resume_agent_with_step_gen(checkpoint, &mut gen, workspace, limits, steer).await
}

pub(crate) trait StepGenerator {
    fn next_response(
        &mut self,
        messages: &[ChatMessage],
    ) -> impl Future<Output = Result<String, String>>;
}

struct FnStepGenerator<F>(F);

impl<F, Fut> StepGenerator for FnStepGenerator<F>
where
    F: FnMut(&[ChatMessage]) -> Fut,
    Fut: Future<Output = Result<String, String>>,
{
    async fn next_response(&mut self, messages: &[ChatMessage]) -> Result<String, String> {
        (self.0)(messages).await
    }
}

pub(crate) async fn resume_agent_with_step_gen<G, W>(
    checkpoint: &AgentCheckpoint,
    generate: &mut G,
    workspace: &mut W,
    limits: AgentLimits,
    steer: Option<&str>,
) -> Result<AgentRun, AgentError>
where
    G: StepGenerator,
    W: ToolExecutor,
{
    checkpoint.validate()?;
    limits.validate()?;
    let mut messages: Vec<ChatMessage> = checkpoint
        .messages
        .iter()
        .map(|(role, content)| ChatMessage {
            role: role.clone(),
            content: content.clone(),
        })
        .collect();
    let prior_side_effects = count_completed_side_effects(&messages);
    append_steering(&mut messages, steer);
    run_from_messages(
        messages,
        generate,
        workspace,
        limits,
        Some(prior_side_effects),
    )
    .await
}

fn is_side_effect_tool(tool: &str) -> bool {
    matches!(tool, "write_file" | "edit_file" | "run_command")
}

/// Count completed side-effecting tool interactions already recorded in a conversation prefix.
fn count_completed_side_effects(messages: &[ChatMessage]) -> usize {
    let mut count = 0usize;
    let mut idx = 0usize;
    while idx + 1 < messages.len() {
        let msg = &messages[idx];
        let next = &messages[idx + 1];
        if msg.role == "assistant" && next.role == "user" {
            if let Some(obs) = next.content.strip_prefix("Tool result:\n") {
                if !obs.starts_with("error:") {
                    if let Ok(AgentAction::Tool(tool_act)) = parse_action(&msg.content, None) {
                        if is_side_effect_tool(&tool_act.tool) {
                            count += 1;
                        }
                    }
                }
                idx += 2;
                continue;
            }
        }
        idx += 1;
    }
    count
}

async fn run_from_messages<G, W>(
    mut messages: Vec<ChatMessage>,
    generate: &mut G,
    workspace: &mut W,
    limits: AgentLimits,
    mut resume_side_effect_seq: Option<usize>,
) -> Result<AgentRun, AgentError>
where
    G: StepGenerator,
    W: ToolExecutor,
{
    let mut events = Vec::new();
    let mut invalid_actions = 0usize;
    let mut prev_signature: Option<String> = None;
    let mut identical_actions = 0usize;
    let tools = workspace.available_tools();

    for step in 1..=limits.max_steps {
        let total_chars: usize = messages.iter().map(|m| m.content.chars().count()).sum();
        if total_chars > limits.max_context_chars {
            return Ok(AgentRun {
                completed: false,
                reason: "context_limit".into(),
                final_answer: None,
                events,
                modified_files: workspace.modified_files(),
                messages,
            });
        }

        let response = match generate.next_response(&messages).await {
            Ok(text) => text,
            Err(err) => {
                return Ok(AgentRun {
                    completed: false,
                    reason: format!("model_error: {err}"),
                    final_answer: None,
                    events,
                    modified_files: workspace.modified_files(),
                    messages,
                });
            }
        };

        let action = match parse_action(&response, Some(&tools)) {
            Ok(a) => a,
            Err(err) => {
                invalid_actions += 1;
                prev_signature = None;
                identical_actions = 0;
                let result = format!("error: {err}");
                events.push(AgentEvent {
                    step,
                    response: response.clone(),
                    tool: None,
                    result: Some(result.clone()),
                });
                if invalid_actions >= limits.max_invalid_actions {
                    return Ok(AgentRun {
                        completed: false,
                        reason: "invalid_action_limit".into(),
                        final_answer: None,
                        events,
                        modified_files: workspace.modified_files(),
                        messages,
                    });
                }
                messages.push(ChatMessage {
                    role: "assistant".into(),
                    content: response,
                });
                messages.push(ChatMessage {
                    role: "user".into(),
                    content: format!("Tool result:\n{result}"),
                });
                continue;
            }
        };

        match action {
            AgentAction::Final(summary) => {
                events.push(AgentEvent {
                    step,
                    response,
                    tool: None,
                    result: None,
                });
                return Ok(AgentRun {
                    completed: true,
                    reason: "completed".into(),
                    final_answer: Some(summary),
                    events,
                    modified_files: workspace.modified_files(),
                    messages,
                });
            }
            AgentAction::Tool(tool_act) => {
                let sig = tool_act.signature();
                if prev_signature.as_deref() == Some(sig.as_str()) {
                    identical_actions += 1;
                } else {
                    prev_signature = Some(sig);
                    identical_actions = 1;
                }
                if identical_actions > limits.max_identical_actions {
                    let result = "error: identical action loop detected".to_string();
                    events.push(AgentEvent {
                        step,
                        response,
                        tool: Some(tool_act.tool),
                        result: Some(result),
                    });
                    return Ok(AgentRun {
                        completed: false,
                        reason: "repeated_action_limit".into(),
                        final_answer: None,
                        events,
                        modified_files: workspace.modified_files(),
                        messages,
                    });
                }

                let result = if let Some(ref mut seq) = resume_side_effect_seq {
                    if is_side_effect_tool(&tool_act.tool) {
                        let replay_id = format!("call-{}", *seq + 1);
                        let out = workspace.execute_for_resume(&tool_act, Some(&replay_id));
                        if !out.starts_with("error:") {
                            *seq += 1;
                        }
                        out
                    } else {
                        workspace.execute(&tool_act)
                    }
                } else {
                    workspace.execute(&tool_act)
                };
                events.push(AgentEvent {
                    step,
                    response: response.clone(),
                    tool: Some(tool_act.tool),
                    result: Some(result.clone()),
                });
                messages.push(ChatMessage {
                    role: "assistant".into(),
                    content: response,
                });
                messages.push(ChatMessage {
                    role: "user".into(),
                    content: format!("Tool result:\n{result}"),
                });
            }
        }
    }

    Ok(AgentRun {
        completed: false,
        reason: "step_limit".into(),
        final_answer: None,
        events,
        modified_files: workspace.modified_files(),
        messages,
    })
}
