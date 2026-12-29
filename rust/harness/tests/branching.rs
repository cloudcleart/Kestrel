use std::collections::VecDeque;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kestrel_agent::eval::{EvaluationCase, FileExpectation, ReceiptExpectation};
use kestrel_agent::model_client::{OpenAiClient, OpenAiClientConfig};
use kestrel_agent::protocol::ChatMessage;
use kestrel_agent::session::{
    fork_workspace_dir, run_agent, run_branch, select_branch, select_first_passing,
    AgentCheckpoint, AgentLimits, BranchGenerator, HttpBranchGenerator, ModelCheckpoint,
    PrefixReuse, PrefixTrackingGenerator,
};
use kestrel_agent::tools::{ApprovalDecision, ReceiptStore, ToolPolicy, Workspace};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "kestrel-branch-{label}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn prefix_tracking_generator_enforces_restore_and_exact_prefix_extension() {
    let cp = AgentCheckpoint::create(
        "fix app",
        vec![
            ("system".into(), "sys".into()),
            ("user".into(), "Task: fix app".into()),
        ],
        ModelCheckpoint {
            conversation_position: 2,
            response_index: 1,
            cached_token_ids: vec![10, 20, 30, 40],
            layer_offsets: vec![4, 4],
        },
    )
    .unwrap();

    let mut gen = PrefixTrackingGenerator::new(cp.clone(), |_msgs: &[ChatMessage]| async {
        Ok(r#"{"final":"ok"}"#.to_string())
    })
    .unwrap();

    let valid_msgs = vec![
        ChatMessage {
            role: "system".into(),
            content: "sys".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Task: fix app".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: "Operator steering:\ntry path A".into(),
        },
    ];

    // Generating before restore must fail.
    assert!(gen.generate(&valid_msgs).await.is_err());

    // Restoring a mismatched checkpoint must fail.
    let other_cp = AgentCheckpoint::create(
        "other task",
        vec![("user".into(), "hi".into())],
        ModelCheckpoint {
            conversation_position: 1,
            response_index: 0,
            cached_token_ids: vec![1],
            layer_offsets: vec![1],
        },
    )
    .unwrap();
    assert!(gen.restore_checkpoint(&other_cp).is_err());

    // Restore matching checkpoint, then reject mutated prefix or empty suffix.
    gen.restore_checkpoint(&cp).unwrap();
    assert!(gen.generate(&valid_msgs[..2]).await.is_err());

    let mut mutated = valid_msgs.clone();
    mutated[0].content = "changed sys".into();
    assert!(gen.generate(&mutated).await.is_err());

    // Valid extension succeeds and reports exact prefix reuse.
    let out = gen.generate(&valid_msgs).await.unwrap();
    assert_eq!(out, r#"{"final":"ok"}"#);
    assert_eq!(gen.response_index(), 2);
    assert_eq!(
        gen.reuse(),
        PrefixReuse {
            reused_tokens: 4,
            layer_offsets: vec![4, 4],
            avoided_prefill_tokens: 4,
        }
    );
}

#[tokio::test]
async fn forked_branches_isolate_effects_and_receipts_and_select_passing_branch() {
    let base_root = temp_dir("base");
    fs::write(base_root.join("note.txt"), "v0\n").unwrap();
    let receipt_rel = "receipts.jsonl";

    // Run an initial shared step that writes call-1 and produces a checkpoint.
    let base_policy = ToolPolicy::new(&base_root).unwrap().with_writes(true);
    let base_store = ReceiptStore::open(base_root.join(receipt_rel), true).unwrap();
    let mut base_ws = Workspace::new(
        base_policy,
        Some(Box::new(|_| ApprovalDecision::approve())),
        base_store,
    )
    .unwrap();

    let mut init_replies = vec![
        r#"{"tool":"read_file","path":"note.txt"}"#.to_string(),
        r#"{"tool":"edit_file","path":"note.txt","old":"v0","new":"v1"}"#.to_string(),
        r#"{"final":"checkpoint ready"}"#.to_string(),
    ]
    .into_iter();
    let init_run = run_agent(
        "Update note.txt",
        |_msgs| {
            let reply = init_replies.next().unwrap();
            async move { Ok(reply) }
        },
        &mut base_ws,
        AgentLimits::default(),
        None,
    )
    .await
    .unwrap();
    assert!(init_run.completed);
    // Drop the final assistant turn so the checkpoint sits right after call-1's tool observation.
    let prefix_msgs: Vec<(String, String)> = init_run.messages[..init_run.messages.len() - 1]
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();
    let cp = AgentCheckpoint::create(
        "Update note.txt",
        prefix_msgs,
        ModelCheckpoint {
            conversation_position: init_run.messages.len() - 1,
            response_index: 2,
            cached_token_ids: vec![1, 2, 3, 4, 5, 6],
            layer_offsets: vec![6, 6],
        },
    )
    .unwrap();

    // Fork into two isolated directories.
    let dir_a = temp_dir("fork-a");
    let _ = fs::remove_dir_all(&dir_a);
    let dir_b = temp_dir("fork-b");
    let _ = fs::remove_dir_all(&dir_b);
    fork_workspace_dir(&base_root, &dir_a).unwrap();
    fork_workspace_dir(&base_root, &dir_b).unwrap();

    let case = EvaluationCase::new(
        "v2-verified",
        vec![FileExpectation::new("note.txt", "v2\n").unwrap()],
        vec![],
        vec![
            ReceiptExpectation::new(
                "call-1",
                "edit_file",
                "ok",
                "edited note.txt",
                vec!["note.txt".into()],
            )
            .unwrap(),
            ReceiptExpectation::new(
                "call-2",
                "edit_file",
                "ok",
                "edited note.txt",
                vec!["note.txt".into()],
            )
            .unwrap(),
        ],
    )
    .unwrap();

    let make_ws = |dir: &PathBuf| {
        let pol = ToolPolicy::new(dir).unwrap().with_writes(true);
        let st = ReceiptStore::open(dir.join(receipt_rel), true).unwrap();
        Workspace::new(pol, Some(Box::new(|_| ApprovalDecision::approve())), st).unwrap()
    };

    // Branch A writes wrong content ("wrong").
    let mut ws_a = make_ws(&dir_a);
    let mut replies_a = VecDeque::from([
        r#"{"tool":"read_file","path":"note.txt"}"#.to_string(),
        r#"{"tool":"edit_file","path":"note.txt","old":"v1","new":"wrong"}"#.to_string(),
        r#"{"final":"v2-verified"}"#.to_string(),
    ]);
    let mut gen_a = PrefixTrackingGenerator::new(cp.clone(), move |_msgs: &[ChatMessage]| {
        let r = replies_a.pop_front().unwrap();
        async move { Ok(r) }
    })
    .unwrap();
    gen_a.restore_checkpoint(&cp).unwrap();

    // Branch B writes exact target content ("v2").
    let mut ws_b = make_ws(&dir_b);
    let mut replies_b = VecDeque::from([
        r#"{"tool":"read_file","path":"note.txt"}"#.to_string(),
        r#"{"tool":"edit_file","path":"note.txt","old":"v1","new":"v2"}"#.to_string(),
        r#"{"final":"v2-verified"}"#.to_string(),
    ]);
    let mut gen_b = gen_a.fork_with(move |_msgs: &[ChatMessage]| {
        let r = replies_b.pop_front().unwrap();
        async move { Ok(r) }
    });
    gen_b.restore_checkpoint(&cp).unwrap();

    let out_a = run_branch(
        "branch-a",
        "try quick patch",
        &cp,
        &mut gen_a,
        &mut ws_a,
        &case,
        AgentLimits::default(),
    )
    .await
    .unwrap();
    let out_b = run_branch(
        "branch-b",
        "apply exact v2 patch",
        &cp,
        &mut gen_b,
        &mut ws_b,
        &case,
        AgentLimits::default(),
    )
    .await
    .unwrap();

    assert!(!out_a.report.passed());
    assert!(out_b.report.passed(), "{}", out_b.report.render());
    assert_eq!(out_b.reuse.reused_tokens, 6);

    // Base root remains untouched ("v1\n"), and branches are mutually isolated.
    assert_eq!(fs::read_to_string(base_root.join("note.txt")).unwrap(), "v1\n");
    assert_eq!(fs::read_to_string(dir_a.join("note.txt")).unwrap(), "wrong\n");
    assert_eq!(fs::read_to_string(dir_b.join("note.txt")).unwrap(), "v2\n");

    let outcomes = vec![out_a.clone(), out_b.clone()];
    assert!(select_branch(&outcomes, "   ").is_err());
    assert!(select_branch(&outcomes, "missing").is_err());
    assert!(select_branch(&outcomes, "branch-a").is_err()); // failing branch rejected
    assert!(select_branch(&[out_b.clone(), out_b.clone()], "branch-b").is_err()); // duplicate rejected

    let winner = select_branch(&outcomes, "branch-b").unwrap();
    assert_eq!(winner.name, "branch-b");
    assert_eq!(select_first_passing(&outcomes).unwrap().name, "branch-b");

    // Confirm base_ws still untouched.
    assert_eq!(base_ws.modified_files(), vec!["note.txt".to_string()]);

    let _ = fs::remove_dir_all(&base_root);
    let _ = fs::remove_dir_all(&dir_a);
    let _ = fs::remove_dir_all(&dir_b);
}

#[tokio::test]
async fn http_branch_generator_runs_concurrent_branches_against_openai_server() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let seen_steers = Arc::new(Mutex::new(Vec::<String>::new()));

    let hits_srv = Arc::clone(&hits);
    let steers_srv = Arc::clone(&seen_steers);
    let server = tokio::spawn(async move {
        for _ in 0..2 {
            let (mut sock, _) = listener.accept().await.unwrap();
            let hits_c = Arc::clone(&hits_srv);
            let steers_c = Arc::clone(&steers_srv);
            tokio::spawn(async move {
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let n = sock.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let header = String::from_utf8_lossy(&raw[..pos]);
                        let content_len = header
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                if k.eq_ignore_ascii_case("content-length") {
                                    v.trim().parse::<usize>().ok()
                                } else {
                                    None
                                }
                            })
                            .unwrap_or(0);
                        if raw.len() >= pos + 4 + content_len {
                            let body_bytes = &raw[pos + 4..pos + 4 + content_len];
                            let req_json: serde_json::Value =
                                serde_json::from_slice(body_bytes).unwrap();
                            let last_content = req_json["messages"]
                                .as_array()
                                .unwrap()
                                .last()
                                .unwrap()["content"]
                                .as_str()
                                .unwrap()
                                .to_string();
                            steers_c.lock().unwrap().push(last_content.clone());
                            hits_c.fetch_add(1, Ordering::Relaxed);

                            let reply_text = if last_content.contains("choose-good") {
                                r#"{"final":"GOOD_ANSWER"}"#
                            } else {
                                r#"{"final":"BAD_ANSWER"}"#
                            };
                            let resp_body = serde_json::json!({
                                "id": "chatcmpl-test",
                                "object": "chat.completion",
                                "created": 1,
                                "model": "mock",
                                "choices": [{
                                    "index": 0,
                                    "message": {"role": "assistant", "content": reply_text},
                                    "finish_reason": "stop"
                                }],
                                "usage": {
                                    "prompt_tokens": 24,
                                    "completion_tokens": 6,
                                    "total_tokens": 30
                                }
                            })
                            .to_string();
                            let http_resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                resp_body.len(),
                                resp_body
                            );
                            sock.write_all(http_resp.as_bytes()).await.unwrap();
                            break;
                        }
                    }
                }
            });
        }
    });

    let root = temp_dir("http-branch");
    let cp = AgentCheckpoint::create(
        "answer",
        vec![
            ("system".into(), "sys".into()),
            ("user".into(), "Task: answer".into()),
        ],
        ModelCheckpoint {
            conversation_position: 2,
            response_index: 0,
            cached_token_ids: vec![],
            layer_offsets: vec![0],
        },
    )
    .unwrap();

    let client = OpenAiClient::new(OpenAiClientConfig {
        base_url: format!("http://{addr}"),
        model: "mock".into(),
        max_tokens: 64,
        temperature: 0.0,
        enable_thinking: false,
        stream: false,
        timeout: Duration::from_secs(5),
    });
    let base_gen = HttpBranchGenerator::from_checkpoint(client, cp.clone()).unwrap();
    let case = EvaluationCase::new("GOOD_ANSWER", vec![], vec![], vec![]).unwrap();

    let mut gen1 = base_gen.fork();
    gen1.restore_checkpoint(&cp).unwrap();
    let mut gen2 = base_gen.fork();
    gen2.restore_checkpoint(&cp).unwrap();

    let mut ws1 = Workspace::new(ToolPolicy::new(&root).unwrap(), None, ReceiptStore::in_memory()).unwrap();
    let mut ws2 = Workspace::new(ToolPolicy::new(&root).unwrap(), None, ReceiptStore::in_memory()).unwrap();

    let (o1, o2) = tokio::try_join!(
        run_branch("bad", "choose-bad", &cp, &mut gen1, &mut ws1, &case, AgentLimits::default()),
        run_branch("good", "choose-good", &cp, &mut gen2, &mut ws2, &case, AgentLimits::default()),
    )
    .unwrap();

    server.await.unwrap();
    assert_eq!(hits.load(Ordering::Relaxed), 2);
    assert!(!o1.report.passed());
    assert!(o2.report.passed());
    assert_eq!(o2.reuse.reused_tokens, 23);

    let outcomes = [o1, o2];
    let winner = select_branch(&outcomes, "good").unwrap();
    assert_eq!(winner.run.final_answer.as_deref(), Some("GOOD_ANSWER"));

    let _ = fs::remove_dir_all(&root);
}
