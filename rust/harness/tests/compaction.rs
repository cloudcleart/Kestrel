use kestrel_agent::context::compact_completed_interactions;
use kestrel_agent::protocol::{initial_messages, ChatMessage};
use kestrel_agent::tools::EffectReceipt;

#[test]
fn compaction_requires_a_matching_receipt_and_preserves_the_original_messages() {
    let result = "x".repeat(1024);
    let receipt = EffectReceipt::new(
        "call-1",
        "read_file",
        [("path".into(), "notes.txt".into())].into(),
        "ok",
        &result,
        vec![],
    )
    .unwrap();
    let mut messages = initial_messages("read notes", "system".into());
    messages.push(ChatMessage {
        role: "assistant".into(),
        content: r#"{"tool":"read_file","path":"notes.txt"}"#.into(),
    });
    messages.push(ChatMessage {
        role: "user".into(),
        content: format!("Tool result:\n{result}"),
    });
    let count = |view: &[ChatMessage]| view.iter().map(|m| m.content.len()).sum();
    let original = compact_completed_interactions(&messages, &[], count, 0, 10);
    assert_eq!(original.messages, messages);

    let id = receipt.receipt_id();
    let compact = compact_completed_interactions(&messages, &[receipt], count, 0, 10);
    assert_eq!(compact.receipt_ids, [id]);
    assert_eq!(compact.compacted_interactions, 1);
    assert!(compact.tokens_after < compact.tokens_before);
    assert_eq!(&compact.messages[..3], &messages[..3]);
    assert_eq!(messages[3].content, format!("Tool result:\n{result}"));
}
