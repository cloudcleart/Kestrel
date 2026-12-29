//! Context compaction for completed receipt-backed tool observations.

use crate::protocol::{canonical_json, parse_action, AgentAction, ChatMessage};
use crate::tools::receipts::EffectReceipt;
use serde_json::json;

/// Result of compacting older receipt-backed tool interactions.
#[derive(Debug, Clone)]
pub struct CompactionResult {
    pub messages: Vec<ChatMessage>,
    pub compacted_interactions: usize,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub receipt_ids: Vec<String>,
}

/// Compact older completed tool observations whose exact [`EffectReceipt`] matches,
/// keeping the most recent `keep_recent` interactions verbatim and only applying
/// compaction when total token count strictly decreases.
pub fn compact_completed_interactions<F>(
    messages: &[ChatMessage],
    receipts: &[EffectReceipt],
    count_tokens: F,
    keep_recent: usize,
    result_preview_chars: usize,
) -> CompactionResult
where
    F: Fn(&[ChatMessage]) -> usize,
{
    let mut view = messages.to_vec();
    let tokens_before = count_tokens(&view);
    let mut tokens_after = tokens_before;

    let mut eligible: Vec<(usize, &EffectReceipt)> = Vec::new();
    for idx in 0..view.len().saturating_sub(1) {
        let action_msg = &view[idx];
        let obs_msg = &view[idx + 1];
        if action_msg.role != "assistant" || obs_msg.role != "user" {
            continue;
        }
        let Some(result_text) = obs_msg.content.strip_prefix("Tool result:\n") else {
            continue;
        };
        let Ok(AgentAction::Tool(action)) = parse_action(&action_msg.content, None) else {
            continue;
        };
        if let Some(receipt) = receipts.iter().find(|r| {
            r.tool == action.tool && r.arguments == action.arguments && r.result == result_text
        }) {
            eligible.push((idx + 1, receipt));
        }
    }

    let compact_count = eligible.len().saturating_sub(keep_recent);
    let mut candidate = view.clone();
    let mut receipt_ids = Vec::new();

    for &(obs_idx, receipt) in &eligible[..compact_count] {
        let preview_chars: String = receipt.result.chars().take(result_preview_chars).collect();
        let total_chars = receipt.result.chars().count();
        let preview = if total_chars > result_preview_chars {
            format!(
                "{preview_chars}\n... ({} chars omitted)",
                total_chars - result_preview_chars
            )
        } else {
            preview_chars
        };
        let rid = receipt.receipt_id();
        let record = json!({
            "tool": receipt.tool,
            "arguments": receipt.arguments,
            "exit_state": receipt.exit_state,
            "changed_artifacts": receipt.changed_artifacts,
            "result_preview": preview,
            "receipt_id": rid,
        });
        candidate[obs_idx].content = format!(
            "Completed tool interaction (compacted evidence):\n{}",
            canonical_json(&record)
        );
        receipt_ids.push(rid);
    }

    if !receipt_ids.is_empty() {
        let candidate_tokens = count_tokens(&candidate);
        if candidate_tokens < tokens_before {
            view = candidate;
            tokens_after = candidate_tokens;
        } else {
            receipt_ids.clear();
        }
    }

    CompactionResult {
        messages: view,
        compacted_interactions: receipt_ids.len(),
        tokens_before,
        tokens_after,
        receipt_ids,
    }
}
