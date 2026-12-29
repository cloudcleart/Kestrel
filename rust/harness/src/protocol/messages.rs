//! Conversation messages shared by the agent and the model client.

pub use kestrel_proto::ChatMessage;

/// Build the initial `[system, user]` conversation for a task.
pub fn initial_messages(task: &str, system_prompt: String) -> Vec<ChatMessage> {
    vec![
        ChatMessage {
            role: "system".into(),
            content: system_prompt,
        },
        ChatMessage {
            role: "user".into(),
            content: task.to_string(),
        },
    ]
}
