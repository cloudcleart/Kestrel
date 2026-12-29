use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use kestrel_agent::eval::{
    evaluate_run, normalize_relative_path, EvaluationCase, EvaluationCheck, EvaluationReport,
    FileExpectation, ReceiptExpectation, ResultExpectation,
};
use kestrel_agent::protocol::ToolAction;
use kestrel_agent::session::{run_agent, AgentEvent, AgentLimits, AgentRun};
use kestrel_agent::tools::{ApprovalDecision, ReceiptStore, ToolPolicy, Workspace};
use serde_json::json;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(label: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "kestrel-eval-{label}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn declarations_validate_normalize_and_fail_closed() {
    assert_eq!(normalize_relative_path("a//b/./c.txt", "p").unwrap(), "a/b/c.txt");
    for bad in ["", "   ", "/abs.txt", "../escape.txt", "a/../b", ".", "./.", "a\0b"] {
        assert!(
            normalize_relative_path(bad, "p").is_err(),
            "expected invalid path: {bad:?}"
        );
    }

    // Empty file content is valid; whitespace in non-blank substrings is preserved.
    let f = FileExpectation::new("./sub//empty.txt", "").unwrap();
    assert_eq!(f.path, "sub/empty.txt");
    assert_eq!(f.content, "");

    let r = ResultExpectation::new("run_command", "  ok  ").unwrap();
    assert_eq!(r.contains, "  ok  ");
    assert!(ResultExpectation::new("   ", "ok").is_err());
    assert!(ResultExpectation::new("read_file", " \t\n ").is_err());

    // Receipt validation: exit_state & canonical changed_artifacts.
    assert!(ReceiptExpectation::new("call-1", "edit_file", "invalid", "ok", vec![]).is_err());
    assert!(ReceiptExpectation::new(
        "call-1",
        "edit_file",
        "ok",
        "ok",
        vec!["a//b.txt".into()]
    )
    .is_err());

    // Duplicate normalized file paths and duplicate receipt call IDs must fail.
    let dup_files = EvaluationCase::new(
        "done",
        vec![
            FileExpectation::new("a/b.txt", "x").unwrap(),
            FileExpectation::new("a//b.txt", "y").unwrap(),
        ],
        vec![],
        vec![],
    );
    assert!(dup_files.is_err());

    let dup_receipts = EvaluationCase::new(
        "done",
        vec![],
        vec![],
        vec![
            ReceiptExpectation::new("call-1", "edit_file", "ok", "ok", vec![]).unwrap(),
            ReceiptExpectation::new("call-1", "run_command", "ok", "ok", vec![]).unwrap(),
        ],
    );
    assert!(dup_receipts.is_err());

    // Strict JSON schema rejects unknown fields.
    let unknown_field = r#"{"final_contains":"ok","extra_field":1}"#;
    assert!(EvaluationCase::from_json_str(unknown_field).is_err());
}

#[test]
fn report_rendering_and_pass_semantics_match_python() {
    let empty = EvaluationReport::new(vec![]);
    assert!(empty.passed());
    assert_eq!(empty.render(), "evaluation: PASS");

    let pass_report = EvaluationReport::new(vec![
        EvaluationCheck::new("final", true, "required final observed"),
        EvaluationCheck::new("file:app.py", true, "content matches"),
    ]);
    assert!(pass_report.passed());
    assert_eq!(
        pass_report.render(),
        "evaluation: PASS\n- final: PASS (required final observed)\n- file:app.py: PASS (content matches)"
    );

    let fail_report = EvaluationReport::new(vec![
        EvaluationCheck::new("final", true, "required final observed"),
        EvaluationCheck::new("file:app.py", false, "content mismatch"),
    ]);
    assert!(!fail_report.passed());
    assert!(fail_report.render().starts_with("evaluation: FAIL\n"));
}

#[tokio::test]
async fn end_to_end_evaluation_checks_final_files_results_receipts_and_purity() {
    let root = temp_dir("e2e");
    fs::write(root.join("app.txt"), "before\n").unwrap();
    let receipt_path = root.join(".receipts.jsonl");

    let policy = ToolPolicy::new(&root)
        .unwrap()
        .with_writes(true)
        .with_allowed_commands(vec![vec!["/bin/echo".into(), "tests-green".into()]])
        .unwrap();
    let store = ReceiptStore::open(&receipt_path, false).unwrap();
    let mut ws = Workspace::new(
        policy,
        Some(Box::new(|_| ApprovalDecision::approve())),
        store,
    )
    .unwrap();

    let mut replies = vec![
        r#"{"tool":"read_file","path":"app.txt"}"#.to_string(),
        r#"{"tool":"edit_file","path":"app.txt","old":"before","new":"after"}"#.to_string(),
        r#"{"tool":"run_command","argv":["/bin/echo","tests-green"]}"#.to_string(),
        r#"{"final":"Updated app.txt and verified tests-green."}"#.to_string(),
    ]
    .into_iter();

    let run = run_agent(
        "Update app.txt",
        |_msgs| {
            let reply = replies.next().unwrap();
            async move { Ok(reply) }
        },
        &mut ws,
        AgentLimits::default(),
        None,
    )
    .await
    .unwrap();

    let case = EvaluationCase::new(
        "tests-green",
        vec![FileExpectation::new("app.txt", "after\n").unwrap()],
        vec![ResultExpectation::new("run_command", "tests-green").unwrap()],
        vec![
            ReceiptExpectation::new(
                "call-1",
                "edit_file",
                "ok",
                "edited app.txt",
                vec!["app.txt".into()],
            )
            .unwrap(),
            ReceiptExpectation::new("call-2", "run_command", "ok", "tests-green", vec![]).unwrap(),
        ],
    )
    .unwrap();

    let report = evaluate_run(&run, &ws, &ws.receipt_store, &case).unwrap();
    assert!(report.passed(), "{}", report.render());
    assert_eq!(report.checks.len(), 5);

    // Purity check: write an unread file, evaluate it, and confirm workspace did NOT mark it observed.
    fs::write(root.join("unread.txt"), "secret\n").unwrap();
    let purity_case = EvaluationCase::new(
        "tests-green",
        vec![FileExpectation::new("unread.txt", "secret\n").unwrap()],
        vec![],
        vec![],
    )
    .unwrap();
    let purity_report = evaluate_run(&run, &ws, &ws.receipt_store, &purity_case).unwrap();
    assert!(purity_report.passed());

    let mut edit_args = BTreeMap::new();
    edit_args.insert("path".into(), json!("unread.txt"));
    edit_args.insert("old".into(), json!("secret"));
    edit_args.insert("new".into(), json!("mutated"));
    let edit_res = ws.execute(
        &ToolAction {
            tool: "edit_file".into(),
            arguments: edit_args,
        },
        None,
    );
    assert!(
        edit_res.contains("read the existing file before changing it"),
        "evaluation must not mutate workspace observation state, got: {edit_res}"
    );

    // Durable receipt reload detects external on-disk tampering even if in-memory store still has old receipts.
    fs::write(&receipt_path, "{\"tampered\":true}\n").unwrap();
    let tampered_report = evaluate_run(&run, &ws, &ws.receipt_store, &case).unwrap();
    assert!(!tampered_report.passed());
    let receipt_checks: Vec<_> = tampered_report
        .checks
        .iter()
        .filter(|c| c.name.starts_with("receipt:"))
        .collect();
    assert_eq!(receipt_checks.len(), 2);
    assert!(receipt_checks.iter().all(|c| !c.passed));
    assert!(receipt_checks
        .iter()
        .all(|c| c.detail.starts_with("receipt evidence unavailable:")));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn edge_cases_crlf_invalid_utf8_symlinks_incomplete_run_and_split_results() {
    let root = temp_dir("edges");
    fs::write(root.join("crlf.txt"), b"line1\r\nline2\r\n").unwrap();
    fs::write(root.join("bad_utf8.bin"), [0xff_u8, 0xfe, 0x00]).unwrap();
    fs::create_dir(root.join("subdir")).unwrap();
    let outside = temp_dir("outside");
    fs::write(outside.join("leak.txt"), "nope").unwrap();
    symlink(outside.join("leak.txt"), root.join("link.txt")).unwrap();

    let policy = ToolPolicy::new(&root).unwrap();
    let ws = Workspace::new(policy, None, ReceiptStore::in_memory()).unwrap();

    // Incomplete run cannot pass final check even if final_answer contains the substring.
    let run = AgentRun {
        completed: false,
        reason: "step_limit".into(),
        final_answer: Some("DONE".into()),
        events: vec![
            AgentEvent {
                step: 1,
                response: "{}".into(),
                tool: Some("read_file".into()),
                result: Some("hello".into()),
            },
            AgentEvent {
                step: 2,
                response: "{}".into(),
                tool: Some("run_command".into()),
                result: Some("world".into()),
            },
        ],
        modified_files: vec![],
        messages: vec![],
    };

    let case = EvaluationCase::new(
        "DONE",
        vec![
            FileExpectation::new("crlf.txt", "line1\nline2\n").unwrap(), // LF vs CRLF must fail
            FileExpectation::new("bad_utf8.bin", "\u{FFFD}").unwrap(),   // invalid UTF-8 must fail
            FileExpectation::new("subdir", "").unwrap(),                 // directory must fail
            FileExpectation::new("link.txt", "nope").unwrap(),           // symlink must fail
            FileExpectation::new("crlf.txt", "line1\r\nline2\r\n").unwrap(),
        ],
        vec![],
        vec![],
    );
    // Duplicate crlf.txt rejected at spec construction!
    assert!(case.is_err());

    let valid_case = EvaluationCase::new(
        "DONE",
        vec![
            FileExpectation::new("crlf.txt", "line1\nline2\n").unwrap(),
            FileExpectation::new("bad_utf8.bin", "x").unwrap(),
            FileExpectation::new("subdir", "").unwrap(),
            FileExpectation::new("link.txt", "nope").unwrap(),
            FileExpectation::new("missing.txt", "").unwrap(),
        ],
        vec![
            // Tool and substring split across two events must fail!
            ResultExpectation::new("read_file", "world").unwrap(),
            // Matching same event passes even while all file checks failed above.
            ResultExpectation::new("run_command", "world").unwrap(),
        ],
        vec![],
    )
    .unwrap();

    let report = evaluate_run(&run, &ws, &ws.receipt_store, &valid_case).unwrap();
    assert!(!report.passed());
    assert_eq!(report.checks.len(), 8);
    assert!(!report.checks[0].passed); // final (incomplete run)
    assert!(!report.checks[1].passed); // crlf mismatch
    assert!(!report.checks[2].passed); // bad utf8
    assert!(!report.checks[3].passed); // subdir
    assert!(!report.checks[4].passed); // symlink
    assert!(!report.checks[5].passed); // missing
    assert!(!report.checks[6].passed); // split tool/result
    assert!(report.checks[7].passed); // matching run_command + world still evaluated!

    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&outside);
}
