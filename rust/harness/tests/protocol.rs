use kestrel_agent::protocol::{parse_action, AgentAction};
use kestrel_agent::tools::{EffectReceipt, ReceiptStore};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

#[test]
fn rejects_unknown_fields_and_validates_actions() {
    let allowed: BTreeSet<String> = ["list_files", "read_file"]
        .into_iter()
        .map(String::from)
        .collect();
    let act = parse_action(r#"{"tool":"read_file","path":"a.txt"}"#, Some(&allowed)).unwrap();
    assert!(matches!(act, AgentAction::Tool(t) if t.tool == "read_file"));

    assert!(parse_action(
        r#"{"tool":"read_file","path":"a.txt","extra":"x"}"#,
        Some(&allowed)
    )
    .is_err());
    assert!(parse_action(
        r#"{"tool":"write_file","path":"a.txt","content":"hi"}"#,
        Some(&allowed)
    )
    .is_err());
    assert!(parse_action(r#"{"final":"ok","extra":1}"#, Some(&allowed)).is_err());
    assert_eq!(
        parse_action(r#"{"final":"done"}"#, Some(&allowed)).unwrap(),
        AgentAction::Final("done".into())
    );
}

#[test]
fn receipt_roundtrip_and_tamper_detection() {
    let mut args = BTreeMap::new();
    args.insert("path".into(), Value::String("hello.txt".into()));
    args.insert("content".into(), Value::String("hi\n".into()));
    let r = EffectReceipt::new(
        "call-1",
        "write_file",
        args,
        "ok",
        "wrote hello.txt",
        vec!["hello.txt".into()],
    )
    .unwrap();
    let line = r.to_canonical_json();
    let parsed = EffectReceipt::from_json_str(&line).unwrap();
    assert_eq!(parsed, r);

    let tampered = line.replace("wrote hello.txt", "wrote evil.txt");
    assert!(EffectReceipt::from_json_str(&tampered).is_err());
}

#[test]
fn receipt_store_truncates_partial_tail_before_next_append() {
    let path = PathBuf::from(format!(
        "/tmp/kestrel-receipt-recover-{}.jsonl",
        std::process::id()
    ));
    let _ = fs::remove_file(&path);

    let mut args1 = BTreeMap::new();
    args1.insert("path".into(), Value::String("a.txt".into()));
    let r1 = EffectReceipt::new("call-1", "write_file", args1, "ok", "wrote a.txt", vec!["a.txt".into()]).unwrap();
    fs::write(&path, format!("{}\n{{\"tool_call_id\":\"partial", r1.to_canonical_json())).unwrap();

    let mut store = ReceiptStore::open(&path, true).unwrap();
    assert!(store.truncated_tail_recovered);
    assert_eq!(store.all().len(), 1);

    let mut args2 = BTreeMap::new();
    args2.insert("path".into(), Value::String("b.txt".into()));
    let r2 = EffectReceipt::new("call-2", "write_file", args2, "ok", "wrote b.txt", vec!["b.txt".into()]).unwrap();
    store.put(r2.clone()).unwrap();

    // Re-opening strictly (without tolerating truncated tails) must succeed cleanly.
    let reopened = ReceiptStore::open(&path, false).unwrap();
    assert_eq!(reopened.all().len(), 2);
    assert_eq!(reopened.get("call-1"), Some(&r1));
    assert_eq!(reopened.get("call-2"), Some(&r2));

    let _ = fs::remove_file(&path);
}
