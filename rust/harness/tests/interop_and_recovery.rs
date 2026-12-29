use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use kestrel_agent::protocol::{ChatMessage, ToolAction};
use kestrel_agent::session::{
    resume_agent, snapshot_checkpoint, AgentCheckpoint, AgentLimits, ModelCheckpoint,
};
use kestrel_agent::tools::{
    ApprovalDecision, ApprovalFn, EffectReceipt, ReceiptStore, ToolPolicy, Workspace,
};
use serde_json::{json, Value};

static TEST_SEQ: AtomicUsize = AtomicUsize::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!(
            "/tmp/kestrel-interop-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_receipt(call_id: &str, path: &str, result: &str) -> EffectReceipt {
    let mut args = BTreeMap::new();
    args.insert("path".into(), Value::String(path.into()));
    args.insert("content".into(), Value::String("payload\n".into()));
    EffectReceipt::new(
        call_id,
        "write_file",
        args,
        "ok",
        result,
        vec![path.into()],
    )
    .unwrap()
}

#[test]
fn truncated_tail_recovery_truncates_disk_immediately_and_supports_append_after_reopen() {
    let tmp = TempDir::new("trunc");
    let log_path = tmp.0.join("receipts.jsonl");

    let r1 = make_receipt("call-1", "a.txt", "wrote a.txt");
    let r2 = make_receipt("call-2", "b.txt", "wrote b.txt");
    let r3 = make_receipt("call-3", "c.txt", "wrote c.txt");

    // Partial JSON tails that can occur from a mid-write crash (all lack trailing '\n').
    let partial_tails: &[&[u8]] = &[
        b"{",
        b"{\"tool_call_id\":\"partial",
        b"{\"arguments\":{\"path\":\"x.txt\"},\"exit_state\":",
        b"{\"arguments\":{\"n\":123",
        b"{\"arguments\":{\"flag\":tru",
        // Truncated in the middle of a 3-byte UTF-8 Chinese character ("结果" = E7 BB 93 E6 9E 9C).
        b"{\"result\":\"\xe7\xbb",
    ];

    for tail in partial_tails {
        let mut bytes = format!("{}\n", r1.to_canonical_json()).into_bytes();
        bytes.extend_from_slice(tail);
        fs::write(&log_path, &bytes).unwrap();

        // Strict open must reject truncated tail without modifying the file.
        assert!(
            ReceiptStore::open(&log_path, false).is_err(),
            "strict open should reject tail {:?}",
            String::from_utf8_lossy(tail)
        );
        assert_eq!(fs::read(&log_path).unwrap(), bytes);

        // Recovery open must recover r1 and cleanly truncate the partial tail on disk right away.
        let recovered = ReceiptStore::open(&log_path, true).unwrap();
        assert!(recovered.truncated_tail_recovered);
        assert_eq!(recovered.all(), std::slice::from_ref(&r1));

        // Immediate strict reopen (even before any put) must succeed cleanly!
        let strict_reopened = ReceiptStore::open(&log_path, false).unwrap();
        assert!(!strict_reopened.truncated_tail_recovered);
        assert_eq!(strict_reopened.all(), std::slice::from_ref(&r1));
    }

    // Truncated single partial line at offset 0 recovers to an empty valid log.
    fs::write(&log_path, r#"{"tool_call_id":"call-1"#).unwrap();
    let mut empty_recovered = ReceiptStore::open(&log_path, true).unwrap();
    assert!(empty_recovered.truncated_tail_recovered);
    assert!(empty_recovered.all().is_empty());
    assert!(fs::read(&log_path).unwrap().is_empty());

    // Append-after-reopen chain across multiple reopens and another crash tail.
    empty_recovered.put(r1.clone()).unwrap();
    let mut store2 = ReceiptStore::open(&log_path, false).unwrap();
    store2.put(r2.clone()).unwrap();

    // Simulate crash mid-write after r2.
    let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
    write!(f, "{{\"tool_call_id\":\"call-3\",\"tool\":\"write_").unwrap();
    drop(f);

    let mut store3 = ReceiptStore::open(&log_path, true).unwrap();
    assert!(store3.truncated_tail_recovered);
    assert_eq!(store3.all(), &[r1.clone(), r2.clone()]);
    store3.put(r3.clone()).unwrap();

    // Strict reopen verifies every record, order, and SHA-256 digest.
    let final_store = ReceiptStore::open(&log_path, false).unwrap();
    assert_eq!(final_store.all(), &[r1.clone(), r2.clone(), r3.clone()]);
    assert_eq!(final_store.get("call-1").unwrap().receipt_id(), r1.receipt_id());
    assert_eq!(final_store.get("call-2").unwrap().receipt_id(), r2.receipt_id());
    assert_eq!(final_store.get("call-3").unwrap().receipt_id(), r3.receipt_id());

    // Workspace auto-numbering must skip call-1..call-3 and assign call-4.
    let policy = ToolPolicy::new(&tmp.0).unwrap().with_writes(true);
    let approve: ApprovalFn = Box::new(|_| ApprovalDecision::approve());
    let mut ws = Workspace::new(policy, Some(approve), final_store).unwrap();
    let mut args = BTreeMap::new();
    args.insert("path".into(), Value::String("d.txt".into()));
    args.insert("content".into(), Value::String("ok\n".into()));
    assert_eq!(
        ws.execute(&ToolAction::new("write_file", args), None),
        "wrote d.txt"
    );
    assert!(ws.receipt_store.get("call-4").is_some());
}

#[test]
fn valid_last_line_without_trailing_newline_appends_cleanly() {
    let tmp = TempDir::new("nonl");
    let log_path = tmp.0.join("receipts.jsonl");
    let r1 = make_receipt("call-1", "a.txt", "wrote a.txt");
    let r2 = make_receipt("call-2", "b.txt", "wrote b.txt");

    // Write valid complete receipt without trailing '\n'.
    fs::write(&log_path, r1.to_canonical_json()).unwrap();
    let mut store = ReceiptStore::open(&log_path, false).unwrap();
    assert!(!store.truncated_tail_recovered);
    store.put(r2.clone()).unwrap();

    let reopened = ReceiptStore::open(&log_path, false).unwrap();
    assert_eq!(reopened.all(), &[r1, r2]);
}

#[test]
fn corrupted_complete_records_are_always_rejected_even_in_recovery_mode() {
    let tmp = TempDir::new("corrupt");
    let log_path = tmp.0.join("receipts.jsonl");

    let r1 = make_receipt("call-1", "a.txt", "wrote a.txt");
    let r2 = make_receipt("call-2", "b.txt", "wrote b.txt");
    let valid_line = r1.to_canonical_json();
    let valid_r2 = r2.to_canonical_json();

    // 1. Tampered payload / SHA-256 mismatch (last line WITH newline AND WITHOUT newline).
    let tampered = valid_r2.replace("wrote b.txt", "wrote evil.txt");
    // 2. Unknown schema field (WITH and WITHOUT newline).
    let mut unknown_val: Value = serde_json::from_str(&valid_r2).unwrap();
    unknown_val
        .as_object_mut()
        .unwrap()
        .insert("extra_field".into(), json!("unexpected"));
    let unknown_field = serde_json::to_string(&unknown_val).unwrap();
    // 3. Missing required field (WITH and WITHOUT newline).
    let mut missing_val: Value = serde_json::from_str(&valid_r2).unwrap();
    missing_val.as_object_mut().unwrap().remove("exit_state");
    let missing_field = serde_json::to_string(&missing_val).unwrap();
    // 4. Conflicting call_id reuse on valid record.
    let r1_conflict = make_receipt("call-1", "other.txt", "wrote other.txt").to_canonical_json();

    let bad_contents: Vec<(&str, Vec<u8>)> = vec![
        ("tampered_last_with_nl", format!("{valid_line}\n{tampered}\n").into_bytes()),
        ("tampered_last_no_nl", format!("{valid_line}\n{tampered}").into_bytes()),
        ("tampered_middle", format!("{tampered}\n{valid_line}\n").into_bytes()),
        ("unknown_field_with_nl", format!("{valid_line}\n{unknown_field}\n").into_bytes()),
        ("unknown_field_no_nl", format!("{valid_line}\n{unknown_field}").into_bytes()),
        ("missing_field_with_nl", format!("{valid_line}\n{missing_field}\n").into_bytes()),
        ("missing_field_no_nl", format!("{valid_line}\n{missing_field}").into_bytes()),
        ("malformed_complete_line_with_nl", format!("{valid_line}\n{{bad json}}\n").into_bytes()),
        ("partial_with_newline_is_complete_corrupt", format!("{valid_line}\n{{\"tool_call_id\":\"partial\n").into_bytes()),
        ("syntax_corrupt_no_nl", format!("{valid_line}\n{{not_a_string_key").into_bytes()),
        ("non_object_garbage_no_nl", format!("{valid_line}\ngarbage").into_bytes()),
        ("trailing_brace_no_nl", format!("{valid_line}\n{{\"a\":1}}}}").into_bytes()),
        ("blank_line_in_jsonl", format!("{valid_line}\n\n{valid_r2}\n").into_bytes()),
        ("conflicting_call_id", format!("{valid_line}\n{r1_conflict}\n").into_bytes()),
        ("invalid_utf8_byte_with_nl", {
            let mut b = format!("{valid_line}\n").into_bytes();
            b.extend_from_slice(b"{\"a\":\"\xff\"}\n");
            b
        }),
        ("invalid_utf8_byte_no_nl", {
            let mut b = format!("{valid_line}\n").into_bytes();
            b.extend_from_slice(b"{\"a\":\"\xff");
            b
        }),
    ];

    for (name, bytes) in bad_contents {
        fs::write(&log_path, &bytes).unwrap();
        assert!(
            ReceiptStore::open(&log_path, false).is_err(),
            "strict open must reject case `{name}`"
        );
        assert!(
            ReceiptStore::open(&log_path, true).is_err(),
            "recovery open must reject corrupted complete record `{name}`"
        );
        // Rejecting a corrupted log must not silently truncate/mutate the file.
        assert_eq!(
            fs::read(&log_path).unwrap(),
            bytes,
            "rejected case `{name}` must not modify file"
        );
    }
}

#[test]
fn checkpoint_rejects_unknown_fields_malformed_json_and_tampering() {
    let msgs = vec![
        ChatMessage {
            role: "system".into(),
            content: "sys".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "检查中文内容 \"quoted\"\nline2".into(),
        },
    ];
    let cp = snapshot_checkpoint("检查任务", &msgs, 1).unwrap();
    let canonical = cp.to_canonical_json().unwrap();
    let parsed = AgentCheckpoint::from_json_str(&canonical).unwrap();
    assert_eq!(parsed, cp);

    // Unknown top-level field must be rejected.
    let mut top_extra: Value = serde_json::from_str(&canonical).unwrap();
    top_extra
        .as_object_mut()
        .unwrap()
        .insert("unknown_top".into(), json!(123));
    assert!(AgentCheckpoint::from_json_str(&serde_json::to_string(&top_extra).unwrap()).is_err());

    // Unknown nested `model` field must be rejected.
    let mut model_extra: Value = serde_json::from_str(&canonical).unwrap();
    model_extra["model"]
        .as_object_mut()
        .unwrap()
        .insert("unknown_model".into(), json!(true));
    assert!(
        AgentCheckpoint::from_json_str(&serde_json::to_string(&model_extra).unwrap()).is_err()
    );

    // Tampered task (SHA-256 mismatch) must be rejected.
    let mut tampered_task: Value = serde_json::from_str(&canonical).unwrap();
    tampered_task["task"] = json!("tampered");
    assert!(
        AgentCheckpoint::from_json_str(&serde_json::to_string(&tampered_task).unwrap()).is_err()
    );

    // Tampered checkpoint_id must be rejected.
    let mut bad_id: Value = serde_json::from_str(&canonical).unwrap();
    bad_id["checkpoint_id"] = json!("0".repeat(64));
    assert!(AgentCheckpoint::from_json_str(&serde_json::to_string(&bad_id).unwrap()).is_err());

    // Malformed JSON must be rejected.
    assert!(AgentCheckpoint::from_json_str("{not json").is_err());

    // Invalid model layer_offsets must be rejected.
    let bad_model = ModelCheckpoint {
        conversation_position: 2,
        response_index: 0,
        cached_token_ids: vec![1, 2],
        layer_offsets: vec![1],
    };
    assert!(AgentCheckpoint::create(
        "task",
        vec![("system".into(), "s".into()), ("user".into(), "u".into())],
        bad_model
    )
    .is_err());
}

#[tokio::test]
async fn crash_recovery_resume_deduplicates_already_receipted_side_effects() {
    let tmp = TempDir::new("dedup");
    fs::write(tmp.0.join("app.txt"), "v1\n").unwrap();
    let log_path = tmp.0.join("receipts.jsonl");
    let marker_cmd = vec![
        "/bin/sh".to_string(),
        "-c".to_string(),
        "echo ran >> runs.log && echo done".to_string(),
    ];

    // Step 1: Run initial tool actions: read_file -> edit_file (call-1) -> checkpoint ->
    // run_command (call-2) -> simulate crash with partial JSONL tail!
    let policy1 = ToolPolicy::new(&tmp.0)
        .unwrap()
        .with_writes(true)
        .with_allowed_commands(vec![marker_cmd.clone()])
        .unwrap();
    let approvals1 = Arc::new(AtomicUsize::new(0));
    let approvals1_cb = Arc::clone(&approvals1);
    let mut ws1 = Workspace::new(
        policy1,
        Some(Box::new(move |_| {
            approvals1_cb.fetch_add(1, Ordering::SeqCst);
            ApprovalDecision::approve()
        })),
        ReceiptStore::open(&log_path, true).unwrap(),
    )
    .unwrap();

    let read_act = ToolAction::new("read_file", [("path".into(), json!("app.txt"))].into());
    let edit_act = ToolAction::new(
        "edit_file",
        [
            ("path".into(), json!("app.txt")),
            ("old".into(), json!("v1")),
            ("new".into(), json!("v2")),
        ]
        .into(),
    );
    let cmd_act = ToolAction::new("run_command", [("argv".into(), json!(marker_cmd))].into());

    assert_eq!(ws1.execute(&read_act, None), "v1\n");
    assert_eq!(ws1.execute(&edit_act, None), "edited app.txt");

    // Save checkpoint after edit_file (1 completed side effect in conversation).
    let cp_messages = vec![
        ChatMessage {
            role: "system".into(),
            content: "sys".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "edit app.txt and run marker".into(),
        },
        ChatMessage {
            role: "assistant".into(),
            content: r#"{"tool":"read_file","path":"app.txt"}"#.into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Tool result:\nv1\n".into(),
        },
        ChatMessage {
            role: "assistant".into(),
            content: r#"{"tool":"edit_file","path":"app.txt","old":"v1","new":"v2"}"#.into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Tool result:\nedited app.txt".into(),
        },
    ];
    let checkpoint = snapshot_checkpoint("edit app.txt and run marker", &cp_messages, 2).unwrap();

    // Now run_command executes and persists receipt call-2, then process crashes with partial tail!
    let cmd_out = ws1.execute(&cmd_act, None);
    assert_eq!(cmd_out, "status: 0\noutput:\ndone\n");
    assert_eq!(approvals1.load(Ordering::SeqCst), 2);
    assert_eq!(fs::read_to_string(tmp.0.join("runs.log")).unwrap().lines().count(), 1);
    drop(ws1);

    // Append crash-truncated tail for an interrupted call-3.
    let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
    write!(f, "{{\"tool_call_id\":\"call-3\",\"tool\":\"write_file\"").unwrap();
    drop(f);

    // Step 2: Recover receipt store and resume from the pre-crash checkpoint.
    let recovered_store = ReceiptStore::open(&log_path, true).unwrap();
    assert!(recovered_store.truncated_tail_recovered);
    assert_eq!(recovered_store.all().len(), 2);

    let policy2 = ToolPolicy::new(&tmp.0)
        .unwrap()
        .with_writes(true)
        .with_allowed_commands(vec![marker_cmd.clone()])
        .unwrap();
    let approvals2 = Arc::new(AtomicUsize::new(0));
    let approvals2_cb = Arc::clone(&approvals2);
    let mut ws2 = Workspace::new(
        policy2,
        Some(Box::new(move |_| {
            approvals2_cb.fetch_add(1, Ordering::SeqCst);
            ApprovalDecision::approve()
        })),
        recovered_store,
    )
    .unwrap();

    let scripted = [
        serde_json::to_string(&json!({"tool": "run_command", "argv": marker_cmd})).unwrap(),
        r#"{"final":"resumed without duplicate side effect"}"#.to_string(),
    ];
    let mut idx = 0usize;
    let resumed = resume_agent(
        &checkpoint,
        move |_| {
            let out = scripted[idx].clone();
            idx += 1;
            async move { Ok(out) }
        },
        &mut ws2,
        AgentLimits::default(),
        None,
    )
    .await
    .unwrap();

    assert!(resumed.completed);
    assert_eq!(
        resumed.final_answer.as_deref(),
        Some("resumed without duplicate side effect")
    );
    assert_eq!(
        resumed.events[0].result.as_deref(),
        Some("status: 0\noutput:\ndone\n")
    );
    // Side effect ran ONLY ONCE across crash+resume, and approval was NOT re-requested!
    assert_eq!(approvals2.load(Ordering::SeqCst), 0);
    assert_eq!(
        fs::read_to_string(tmp.0.join("runs.log")).unwrap().lines().count(),
        1
    );
    // Strict reopen of receipt log succeeds cleanly with exact 2 receipts.
    assert_eq!(ReceiptStore::open(&log_path, false).unwrap().all().len(), 2);
}

#[tokio::test]
async fn resume_deduplicates_already_applied_edit_file_and_handles_steered_divergence() {
    let tmp = TempDir::new("dedup-edit");
    fs::write(tmp.0.join("note.txt"), "before\n").unwrap();
    let log_path = tmp.0.join("receipts.jsonl");

    // Checkpoint taken right after read_file (0 side effects recorded in checkpoint).
    let cp_messages = vec![
        ChatMessage {
            role: "system".into(),
            content: "sys".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "update note".into(),
        },
        ChatMessage {
            role: "assistant".into(),
            content: r#"{"tool":"read_file","path":"note.txt"}"#.into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Tool result:\nbefore\n".into(),
        },
    ];
    let checkpoint = snapshot_checkpoint("update note", &cp_messages, 1).unwrap();

    // Execute edit_file (call-1) before crash.
    {
        let policy = ToolPolicy::new(&tmp.0).unwrap().with_writes(true);
        let mut ws = Workspace::new(
            policy,
            Some(Box::new(|_| ApprovalDecision::approve())),
            ReceiptStore::open(&log_path, true).unwrap(),
        )
        .unwrap();
        assert_eq!(ws.read_file("note.txt").unwrap(), "before\n");
        let edit_act = ToolAction::new(
            "edit_file",
            [
                ("path".into(), json!("note.txt")),
                ("old".into(), json!("before")),
                ("new".into(), json!("after")),
            ]
            .into(),
        );
        assert_eq!(ws.execute(&edit_act, None), "edited note.txt");
    }
    assert_eq!(fs::read_to_string(tmp.0.join("note.txt")).unwrap(), "after\n");

    // Resume: model repeats edit_file (call-1) -> deduplicated even though file is now "after\n",
    // then creates a brand new file (call-2) -> executed normally.
    let approvals = Arc::new(AtomicUsize::new(0));
    let approvals_cb = Arc::clone(&approvals);
    let mut ws2 = Workspace::new(
        ToolPolicy::new(&tmp.0).unwrap().with_writes(true),
        Some(Box::new(move |_| {
            approvals_cb.fetch_add(1, Ordering::SeqCst);
            ApprovalDecision::approve()
        })),
        ReceiptStore::open(&log_path, true).unwrap(),
    )
    .unwrap();

    let scripted = [
        r#"{"tool":"edit_file","path":"note.txt","old":"before","new":"after"}"#.to_string(),
        r#"{"tool":"write_file","path":"extra.txt","content":"hello\n"}"#.to_string(),
        r#"{"final":"all done"}"#.to_string(),
    ];
    let mut idx = 0usize;
    let run = resume_agent(
        &checkpoint,
        move |_| {
            let out = scripted[idx].clone();
            idx += 1;
            async move { Ok(out) }
        },
        &mut ws2,
        AgentLimits::default(),
        None,
    )
    .await
    .unwrap();

    assert!(run.completed);
    assert_eq!(run.events[0].result.as_deref(), Some("edited note.txt"));
    assert_eq!(run.events[1].result.as_deref(), Some("wrote extra.txt"));
    // Approval was only requested for write_file (call-2), NOT replayed edit_file (call-1).
    assert_eq!(approvals.load(Ordering::SeqCst), 1);
    assert_eq!(run.modified_files, vec!["extra.txt", "note.txt"]);
    assert_eq!(fs::read_to_string(tmp.0.join("extra.txt")).unwrap(), "hello\n");
    assert_eq!(ReceiptStore::open(&log_path, false).unwrap().all().len(), 2);

    // Also verify operator-steered resume that chooses a DIFFERENT action at call-1 allocates call-3.
    let mut ws3 = Workspace::new(
        ToolPolicy::new(&tmp.0).unwrap().with_writes(true),
        Some(Box::new(|_| ApprovalDecision::approve())),
        ReceiptStore::open(&log_path, true).unwrap(),
    )
    .unwrap();
    let steered = [
        r#"{"tool":"write_file","path":"steered.txt","content":"new\n"}"#.to_string(),
        r#"{"final":"steered done"}"#.to_string(),
    ];
    let mut s_idx = 0usize;
    let run2 = resume_agent(
        &checkpoint,
        move |_| {
            let out = steered[s_idx].clone();
            s_idx += 1;
            async move { Ok(out) }
        },
        &mut ws3,
        AgentLimits::default(),
        Some("write steered.txt instead"),
    )
    .await
    .unwrap();
    assert!(run2.completed);
    assert_eq!(run2.events[0].result.as_deref(), Some("wrote steered.txt"));
    let final_store = ReceiptStore::open(&log_path, false).unwrap();
    assert_eq!(final_store.all().len(), 3);
    assert!(final_store.get("call-3").is_some());
}
