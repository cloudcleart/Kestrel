use kestrel_agent::protocol::ToolAction;
use kestrel_agent::tools::{ApprovalDecision, ApprovalFn, ReceiptStore, ToolPolicy, Workspace};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn temp_workspace(tag: &str) -> PathBuf {
    let dir = PathBuf::from(format!("/tmp/kestrel-agent-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn blocks_traversal_symlinks_secrets_and_external_tampering() {
    let dir = temp_workspace("sec");
    fs::write(dir.join("note.txt"), "hello\n").unwrap();
    fs::write(dir.join(".env"), "SECRET=1\n").unwrap();
    symlink(dir.join("note.txt"), dir.join("link.txt")).unwrap();

    let policy = ToolPolicy::new(&dir).unwrap().with_writes(true);
    let dir_for_cb = dir.clone();
    let approve_and_tamper: ApprovalFn = Box::new(move |act| {
        if act.tool == "edit_file" {
            // Simulate external modification during operator approval window.
            fs::write(dir_for_cb.join("note.txt"), "tampered\n").unwrap();
        }
        ApprovalDecision::approve()
    });
    let mut ws =
        Workspace::new(policy, Some(approve_and_tamper), ReceiptStore::in_memory()).unwrap();

    assert!(ws.read_file("../etc/passwd").is_err());
    assert!(ws.read_file("/etc/passwd").is_err());
    assert!(ws.read_file(".env").is_err());
    assert!(ws.read_file("link.txt").is_err());
    assert_eq!(ws.list_files(".").unwrap(), "file note.txt");

    // Must read before editing.
    assert!(ws.edit_file("note.txt", "hello", "world").is_err());
    assert_eq!(ws.read_file("note.txt").unwrap(), "hello\n");
    // Tampering during approval must abort the write.
    let err = ws.edit_file("note.txt", "hello", "world").unwrap_err();
    assert!(err.0.contains("file changed since it was read"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn command_timeout_kills_process_group_and_receipt_replays_idempotently() {
    let dir = temp_workspace("cmd");
    let log_path = dir.join("receipts.jsonl");
    let policy = ToolPolicy::new(&dir)
        .unwrap()
        .with_allowed_commands(vec![
            vec!["/bin/echo".into(), "ok".into()],
            vec!["/bin/sleep".into(), "5".into()],
        ])
        .unwrap()
        .with_timeout(Duration::from_millis(80))
        .unwrap();
    let approve: ApprovalFn = Box::new(|_| ApprovalDecision::approve());
    let mut ws = Workspace::new(
        policy,
        Some(approve),
        ReceiptStore::open(&log_path, false).unwrap(),
    )
    .unwrap();

    // Allowlist rejects unapproved commands.
    assert!(ws.run_command(&["/bin/ls".into()]).is_err());

    // Timeout terminates process group promptly.
    let t0 = Instant::now();
    let res = ws.run_command(&["/bin/sleep".into(), "5".into()]).unwrap();
    assert!(res.starts_with("status: timeout\n"));
    assert!(t0.elapsed() < Duration::from_secs(2));

    // Receipt replay on identical call_id and rejection on conflicting call_id.
    let mut args = BTreeMap::new();
    args.insert("argv".into(), serde_json::json!(["/bin/echo", "ok"]));
    let act = ToolAction::new("run_command", args);
    let r1 = ws.execute(&act, Some("call-1"));
    assert_eq!(r1, "status: 0\noutput:\nok\n");
    let r2 = ws.execute(&act, Some("call-1"));
    assert_eq!(r2, r1);

    let mut conflict = BTreeMap::new();
    conflict.insert("argv".into(), serde_json::json!(["/bin/sleep", "5"]));
    let err = ws.execute(&ToolAction::new("run_command", conflict), Some("call-1"));
    assert!(err.contains("tool call id already used"));

    // Crash recovery: append a truncated trailing line and verify recovery preserves earlier receipt.
    let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
    write!(f, "{{\"truncated\": ").unwrap();
    let recovered = ReceiptStore::open(&log_path, true).unwrap();
    assert!(recovered.truncated_tail_recovered);
    assert!(recovered.get("call-1").is_some());
    let _ = fs::remove_dir_all(&dir);
}
