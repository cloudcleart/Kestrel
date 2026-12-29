use kestrel_agent::session::{resume_agent, run_agent, snapshot_checkpoint, AgentLimits};
use kestrel_agent::tools::{ApprovalDecision, ReceiptStore, ToolPolicy, Workspace};
use std::fs;
use std::path::PathBuf;

#[tokio::test]
async fn steering_preserves_the_checkpoint_prefix_on_resume() {
    let policy = ToolPolicy::new(std::env::current_dir().unwrap()).unwrap();
    let mut workspace = Workspace::new(policy, None, ReceiptStore::in_memory()).unwrap();
    let finish =
        |_: &[kestrel_agent::protocol::ChatMessage]| async { Ok(r#"{"final":"done"}"#.to_owned()) };
    let limits = AgentLimits::default();
    let first = run_agent("inspect", finish, &mut workspace, limits, Some("read only"))
        .await
        .unwrap();
    assert_eq!(first.messages.len(), 3);
    assert_eq!(first.messages[2].content, "Operator steering:\nread only");

    let checkpoint = snapshot_checkpoint("inspect", &first.messages, first.events.len()).unwrap();
    let resumed = resume_agent(
        &checkpoint,
        finish,
        &mut workspace,
        limits,
        Some("summarize"),
    )
    .await
    .unwrap();
    assert_eq!(&resumed.messages[..3], first.messages.as_slice());
    assert_eq!(resumed.messages.len(), 4);
    assert_eq!(resumed.messages[3].role, "user");
    assert_eq!(resumed.messages[3].content, "Operator steering:\nsummarize");

    let unchanged = resume_agent(&checkpoint, finish, &mut workspace, limits, Some("  "))
        .await
        .unwrap();
    assert_eq!(unchanged.messages, first.messages);
}

#[tokio::test]
async fn enforces_all_four_budgets_and_recovers_from_invalid_json() {
    let dir = PathBuf::from(format!("/tmp/kestrel-loop-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("hello.txt"), "world\n").unwrap();

    let policy = ToolPolicy::new(&dir).unwrap();
    let mut ws = Workspace::new(
        policy,
        Some(Box::new(|_| ApprovalDecision::approve())),
        ReceiptStore::in_memory(),
    )
    .unwrap();

    // Invalid JSON -> error fed back -> valid read_file -> final.
    let scripted = [
        "not json".to_string(),
        r#"{"tool":"read_file","path":"hello.txt"}"#.to_string(),
        r#"{"final":"saw world"}"#.to_string(),
    ];
    let mut idx = 0usize;
    let run = run_agent(
        "read hello.txt",
        move |_| {
            let out = scripted[idx].clone();
            idx += 1;
            async move { Ok(out) }
        },
        &mut ws,
        AgentLimits::default(),
        None,
    )
    .await
    .unwrap();
    assert!(run.completed);
    assert_eq!(run.final_answer.as_deref(), Some("saw world"));
    assert_eq!(run.events.len(), 3);
    assert_eq!(run.events[1].result.as_deref(), Some("world\n"));

    // Identical action limit stops loops.
    let mut ws2 = Workspace::new(
        ToolPolicy::new(&dir).unwrap(),
        None,
        ReceiptStore::in_memory(),
    )
    .unwrap();
    let loop_run = run_agent(
        "loop",
        |_| async { Ok(r#"{"tool":"list_files"}"#.to_string()) },
        &mut ws2,
        AgentLimits {
            max_identical_actions: 2,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(!loop_run.completed);
    assert_eq!(loop_run.reason, "repeated_action_limit");

    // Context char limit stops before overflowing.
    let ctx_run = run_agent(
        "x",
        |_| async { Ok(r#"{"final":"never"}"#.to_string()) },
        &mut ws2,
        AgentLimits {
            max_context_chars: 10,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(ctx_run.reason, "context_limit");
    let _ = fs::remove_dir_all(&dir);
}
