//! Operator guidance for new and resumed conversations.

use crate::protocol::ChatMessage;

/// Append a nonblank steering note as a single user message.
pub fn append_steering(messages: &mut Vec<ChatMessage>, steer: Option<&str>) {
    if let Some(note) = steer.filter(|note| !note.trim().is_empty()) {
        messages.push(ChatMessage {
            role: "user".into(),
            content: format!("Operator steering:\n{note}"),
        });
    }
}
