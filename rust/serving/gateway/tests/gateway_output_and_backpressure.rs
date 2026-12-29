//! Independent Gateway E2E tests for unified JSON/SSE output processing,
//! multi-byte UTF-8 & stop-string handling, and slow-client SSE backpressure / flow control.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::StreamExt;
use kestrel_gateway::{
    build_router, tokenizer::TokenizerEngine, worker_client::WorkerClient, AppState,
};
use kestrel_proto::{encode_frame, FrameDecoder, GatewayToWorker, WorkerToGateway};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::{watch, Notify};
use tower::ServiceExt;

static GW_TOK_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempByteLevelTokenizer {
    dir: PathBuf,
    engine: Arc<TokenizerEngine>,
}

impl TempByteLevelTokenizer {
    fn new() -> Self {
        let id = GW_TOK_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!(
            "/tmp/kestrel-gw-byte-tok-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp tokenizer dir");

        let vocab = build_byte_level_vocab();
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        let config_json = serde_json::json!({
            "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}assistant:",
            "bos_token": "",
            "eos_token": ""
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string(&tokenizer_json).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&config_json).unwrap(),
        )
        .unwrap();

        let engine = TokenizerEngine::from_dir(&dir).expect("load synthetic ByteLevel tokenizer");
        Self { dir, engine }
    }
}

impl Drop for TempByteLevelTokenizer {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn build_byte_level_vocab() -> serde_json::Map<String, serde_json::Value> {
    let mut bs: Vec<u8> = (b'!'..=b'~')
        .chain(161u8..=172u8)
        .chain(174u8..=255u8)
        .collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut vocab = serde_json::Map::new();
    for (id, &c) in cs.iter().enumerate() {
        let ch = char::from_u32(c).unwrap();
        vocab.insert(ch.to_string(), serde_json::Value::from(id));
    }
    vocab
}

#[derive(Debug, Default)]
struct ParsedSse {
    content: String,
    chunks: Vec<String>,
    finish_reason: Option<String>,
    saw_role: bool,
    saw_done: bool,
    saw_error: bool,
}

fn parse_sse_body(raw: &str) -> ParsedSse {
    let mut out = ParsedSse::default();
    for line in raw.lines() {
        if line.starts_with("event: error") {
            out.saw_error = true;
            continue;
        }
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            out.saw_done = true;
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(data) {
            if let Some(choice) = val.get("choices").and_then(|c| c.get(0)) {
                if choice["delta"]["role"].as_str() == Some("assistant") {
                    out.saw_role = true;
                }
                if let Some(piece) = choice["delta"]["content"].as_str() {
                    out.content.push_str(piece);
                    out.chunks.push(piece.to_string());
                }
                if let Some(reason) = choice["finish_reason"].as_str() {
                    out.finish_reason = Some(reason.to_string());
                }
            }
        }
    }
    out
}

#[derive(Default, Debug)]
struct ParityWorkerLog {
    submits_prompt_tokens_present: Vec<bool>,
    acks_by_req: HashMap<String, Vec<u64>>,
    cancels_by_req: HashMap<String, Vec<String>>,
}

#[derive(Clone)]
struct ScriptedReply {
    prompt_tokens: usize,
    tokens: Vec<(u32, String)>,
    finish_reason: String,
    final_text: String,
}

async fn spawn_parity_worker(
    scripts: Arc<Mutex<Vec<ScriptedReply>>>,
) -> (UnixStream, Arc<Mutex<ParityWorkerLog>>) {
    let (client_sock, mut sock) = UnixStream::pair().unwrap();
    let log = Arc::new(Mutex::new(ParityWorkerLog::default()));
    let log_bg = Arc::clone(&log);

    tokio::spawn(async move {
        let mut decoder = FrameDecoder::new();
        let mut buf = [0u8; 4096];
        let mut conn_gen = 0u64;

        loop {
            let n = match sock.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            decoder.push(&buf[..n]);
            while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                match msg {
                    GatewayToWorker::Hello {
                        protocol_version,
                        conn_gen: cg,
                    } => {
                        conn_gen = cg;
                        let ready = encode_frame(&WorkerToGateway::Ready {
                            protocol_version,
                            model_name: "qwen3-parity".into(),
                            max_seq_len: 512,
                            max_batch_size: 4,
                            unified_pages: true,
                            prefix_cache_pages: 4,
                        })
                        .unwrap();
                        let _ = sock.write_all(&ready).await;
                    }
                    GatewayToWorker::Ack {
                        request_id,
                        ack_seq,
                        ..
                    } => {
                        log_bg
                            .lock()
                            .unwrap()
                            .acks_by_req
                            .entry(request_id)
                            .or_default()
                            .push(ack_seq);
                    }
                    GatewayToWorker::Cancel {
                        request_id, reason, ..
                    } => {
                        log_bg
                            .lock()
                            .unwrap()
                            .cancels_by_req
                            .entry(request_id)
                            .or_default()
                            .push(reason);
                    }
                    GatewayToWorker::Submit {
                        request_id,
                        prompt_tokens,
                        ..
                    } => {
                        log_bg
                            .lock()
                            .unwrap()
                            .submits_prompt_tokens_present
                            .push(prompt_tokens.is_some());
                        let reply = scripts.lock().unwrap().remove(0);
                        for (idx, (token_id, text)) in reply.tokens.iter().enumerate() {
                            let tok = encode_frame(&WorkerToGateway::Token {
                                conn_gen,
                                request_id: request_id.clone(),
                                seq: (idx + 1) as u64,
                                token_id: *token_id,
                                text: text.clone(),
                                prompt_tokens: reply.prompt_tokens,
                                completion_tokens: idx + 1,
                            })
                            .unwrap();
                            let _ = sock.write_all(&tok).await;
                        }
                        let fin = encode_frame(&WorkerToGateway::Finished {
                            conn_gen,
                            request_id,
                            seq: (reply.tokens.len() + 1) as u64,
                            finish_reason: reply.finish_reason,
                            final_text: reply.final_text,
                            prompt_tokens: reply.prompt_tokens,
                            completion_tokens: reply.tokens.len(),
                        })
                        .unwrap();
                        let _ = sock.write_all(&fin).await;
                    }
                    _ => {}
                }
            }
        }
    });

    (client_sock, log)
}

fn chat_req(content: &str, stream: bool, stop: Option<serde_json::Value>) -> Request<Body> {
    let mut payload = serde_json::json!({
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 32,
        "stream": stream,
    });
    if let Some(s) = stop {
        payload["stop"] = s;
    }
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap()
}

struct GatewayParityScenario {
    name: &'static str,
    reply: ScriptedReply,
    stop: Option<serde_json::Value>,
    expected_text: &'static str,
    expected_reason: &'static str,
    expected_completion: usize,
    expect_cancel: bool,
}

#[tokio::test]
async fn json_and_sse_parity_text_mode_cross_token_and_overlapping_stops() {
    let scenarios = vec![
        GatewayParityScenario {
            name: "normal_utf8",
            reply: ScriptedReply {
                prompt_tokens: 5,
                tokens: vec![
                    (1, "你好".into()),
                    (2, "，".into()),
                    (3, "Kestrel".into()),
                    (4, "！".into()),
                ],
                finish_reason: "stop".into(),
                final_text: String::new(),
            },
            stop: None,
            expected_text: "你好，Kestrel！",
            expected_reason: "stop",
            expected_completion: 4,
            expect_cancel: false,
        },
        GatewayParityScenario {
            name: "length_limit",
            reply: ScriptedReply {
                prompt_tokens: 6,
                tokens: vec![(1, "one".into()), (2, "two".into())],
                finish_reason: "length".into(),
                final_text: String::new(),
            },
            stop: Some(serde_json::json!(["STOP"])),
            expected_text: "onetwo",
            expected_reason: "length",
            expected_completion: 2,
            expect_cancel: false,
        },
        GatewayParityScenario {
            name: "cross_token_stop",
            reply: ScriptedReply {
                prompt_tokens: 4,
                tokens: vec![
                    (1, "a".into()),
                    (2, "S".into()),
                    (3, "T".into()),
                    (4, "O".into()),
                    (5, "P".into()),
                    (6, "tail".into()),
                ],
                finish_reason: "stop".into(),
                final_text: String::new(),
            },
            stop: Some(serde_json::json!(["STOP"])),
            expected_text: "a",
            expected_reason: "stop",
            expected_completion: 4,
            expect_cancel: true,
        },
        GatewayParityScenario {
            name: "mid_token_stop",
            reply: ScriptedReply {
                prompt_tokens: 3,
                tokens: vec![(1, "helloSTOPworld".into()), (2, "more".into())],
                finish_reason: "stop".into(),
                final_text: String::new(),
            },
            stop: Some(serde_json::json!("STOP")),
            expected_text: "hello",
            expected_reason: "stop",
            expected_completion: 0,
            expect_cancel: true,
        },
        GatewayParityScenario {
            name: "overlapping_stops",
            reply: ScriptedReply {
                prompt_tokens: 8,
                tokens: vec![
                    (1, "pre-".into()),
                    (2, "结".into()),
                    (3, "束".into()),
                    (4, "吧".into()),
                    (5, "after".into()),
                ],
                finish_reason: "stop".into(),
                final_text: String::new(),
            },
            stop: Some(serde_json::json!(["结束吧", "结束"])),
            expected_text: "pre-",
            expected_reason: "stop",
            expected_completion: 2, // "pre-" and "结" confirmed; "束" triggers "结束" and is excluded
            expect_cancel: true,
        },
    ];

    for GatewayParityScenario {
        name,
        reply,
        stop,
        expected_text,
        expected_reason,
        expected_completion,
        expect_cancel,
    } in scenarios
    {
        let scripts = Arc::new(Mutex::new(vec![reply.clone(), reply.clone()]));
        let (sock, log) = spawn_parity_worker(scripts).await;
        let worker = WorkerClient::from_stream(sock, 1).await.unwrap();
        let app = build_router(AppState::new(worker, Some(4), Some(4)));

        // Run JSON
        let json_resp = app
            .clone()
            .oneshot(chat_req(name, false, stop.clone()))
            .await
            .unwrap();
        assert_eq!(json_resp.status(), StatusCode::OK, "JSON failed on {name}");
        let json_bytes = axum::body::to_bytes(json_resp.into_body(), 1024 * 64)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
        let json_req_id = json["id"]
            .as_str()
            .unwrap()
            .strip_prefix("chatcmpl-")
            .unwrap()
            .to_string();

        // Run SSE
        let sse_resp = app
            .clone()
            .oneshot(chat_req(name, true, stop.clone()))
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK, "SSE failed on {name}");
        let sse_bytes = axum::body::to_bytes(sse_resp.into_body(), 1024 * 64)
            .await
            .unwrap();
        let sse_raw = String::from_utf8(sse_bytes.to_vec()).unwrap();
        let sse = parse_sse_body(&sse_raw);

        // Extract SSE request id from first data chunk
        let sse_req_id = sse_raw
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .find(|d| *d != "[DONE]")
            .and_then(|d| serde_json::from_str::<serde_json::Value>(d).ok())
            .and_then(|v| {
                v["id"]
                    .as_str()
                    .and_then(|s| s.strip_prefix("chatcmpl-"))
                    .map(String::from)
            })
            .expect("SSE chunk id");

        tokio::time::sleep(Duration::from_millis(25)).await;

        assert_eq!(
            json["choices"][0]["message"]["content"].as_str().unwrap(),
            expected_text,
            "JSON content mismatch on {name}"
        );
        assert_eq!(sse.content, expected_text, "SSE content mismatch on {name}");
        assert_eq!(
            json["choices"][0]["finish_reason"].as_str().unwrap(),
            expected_reason,
            "JSON finish_reason mismatch on {name}"
        );
        assert_eq!(
            sse.finish_reason.as_deref(),
            Some(expected_reason),
            "SSE finish_reason mismatch on {name}"
        );
        assert!(sse.saw_role, "SSE missing initial assistant role on {name}");
        assert!(sse.saw_done, "SSE missing [DONE] on {name}");
        assert!(!sse.saw_error, "SSE unexpectedly emitted error on {name}");

        assert_eq!(
            json["usage"]["prompt_tokens"].as_u64().unwrap() as usize,
            reply.prompt_tokens,
            "prompt_tokens mismatch on {name}"
        );
        assert_eq!(
            json["usage"]["completion_tokens"].as_u64().unwrap() as usize,
            expected_completion,
            "completion_tokens mismatch on {name}"
        );
        assert_eq!(
            json["usage"]["total_tokens"].as_u64().unwrap() as usize,
            reply.prompt_tokens + expected_completion,
            "total_tokens mismatch on {name}"
        );

        let guard = log.lock().unwrap();
        assert_eq!(guard.submits_prompt_tokens_present, vec![false, false]);
        let json_acks = guard.acks_by_req.get(&json_req_id).cloned().unwrap_or_default();
        let sse_acks = guard.acks_by_req.get(&sse_req_id).cloned().unwrap_or_default();
        assert_eq!(json_acks, sse_acks, "JSON vs SSE ACK mismatch on {name}");
        assert_eq!(
            json_acks.len(),
            expected_completion,
            "ACK count must match confirmed completion_tokens on {name}"
        );
        if expect_cancel {
            assert!(
                guard
                    .cancels_by_req
                    .get(&json_req_id)
                    .is_some_and(|v| v.iter().any(|r| r == "stop_sequence")),
                "JSON missing Cancel(stop_sequence) on {name}"
            );
            assert!(
                guard
                    .cancels_by_req
                    .get(&sse_req_id)
                    .is_some_and(|v| v.iter().any(|r| r == "stop_sequence")),
                "SSE missing Cancel(stop_sequence) on {name}"
            );
        }
    }
}

#[tokio::test]
async fn json_and_sse_parity_rust_detokenizer_split_utf8_chinese_and_stop() {
    let tok = TempByteLevelTokenizer::new();
    let full_text = "中文分块测试🚀结束后面";
    let token_ids = tok.engine.encode(full_text).unwrap();
    // Every multi-byte UTF-8 character is split across multiple individual byte tokens.
    assert!(token_ids.len() > full_text.chars().count());

    // Worker sends empty `text == ""` to verify Rust detokenizer mode skips text fallback.
    let reply = ScriptedReply {
        prompt_tokens: 11,
        tokens: token_ids.into_iter().map(|id| (id, String::new())).collect(),
        finish_reason: "stop".into(),
        final_text: String::new(),
    };

    // Case 1: Full UTF-8 Chinese + emoji stream (no stop)
    let scripts = Arc::new(Mutex::new(vec![reply.clone(), reply.clone()]));
    let (sock, log) = spawn_parity_worker(scripts).await;
    let worker = WorkerClient::from_stream(sock, 1).await.unwrap();
    let app = build_router(AppState::with_tokenizer(
        worker,
        Some(Arc::clone(&tok.engine)),
        Some(4),
        Some(4),
    ));

    let json_resp = app
        .clone()
        .oneshot(chat_req("utf8-full", false, None))
        .await
        .unwrap();
    assert_eq!(json_resp.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(json_resp.into_body(), 1024 * 64)
            .await
            .unwrap(),
    )
    .unwrap();

    let sse_resp = app
        .clone()
        .oneshot(chat_req("utf8-full", true, None))
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_raw = String::from_utf8(
        axum::body::to_bytes(sse_resp.into_body(), 1024 * 64)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let sse = parse_sse_body(&sse_raw);

    assert_eq!(
        json["choices"][0]["message"]["content"].as_str().unwrap(),
        full_text
    );
    assert_eq!(sse.content, full_text);
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(sse.finish_reason.as_deref(), Some("stop"));
    assert!(sse.saw_done && !sse.saw_error);
    for chunk in &sse.chunks {
        assert!(
            !chunk.contains('\u{FFFD}'),
            "SSE leaked replacement char in split UTF-8 stream: {chunk:?}"
        );
    }
    assert_eq!(
        log.lock().unwrap().submits_prompt_tokens_present,
        vec![true, true]
    );

    // Case 2: Overlapping Chinese stop strings split across byte-level UTF-8 tokens
    let scripts = Arc::new(Mutex::new(vec![reply.clone(), reply]));
    let (sock, log) = spawn_parity_worker(scripts).await;
    let worker = WorkerClient::from_stream(sock, 1).await.unwrap();
    let app = build_router(AppState::with_tokenizer(
        worker,
        Some(Arc::clone(&tok.engine)),
        Some(4),
        Some(4),
    ));
    let stop = Some(serde_json::json!(["结束后面", "结束"]));

    let json_resp = app
        .clone()
        .oneshot(chat_req("utf8-stop", false, stop.clone()))
        .await
        .unwrap();
    assert_eq!(json_resp.status(), StatusCode::OK);
    let json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(json_resp.into_body(), 1024 * 64)
            .await
            .unwrap(),
    )
    .unwrap();
    let json_req_id = json["id"]
        .as_str()
        .unwrap()
        .strip_prefix("chatcmpl-")
        .unwrap()
        .to_string();

    let sse_resp = app
        .clone()
        .oneshot(chat_req("utf8-stop", true, stop))
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_raw = String::from_utf8(
        axum::body::to_bytes(sse_resp.into_body(), 1024 * 64)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let sse = parse_sse_body(&sse_raw);
    let sse_req_id = sse_raw
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .find(|d| *d != "[DONE]")
        .and_then(|d| serde_json::from_str::<serde_json::Value>(d).ok())
        .and_then(|v| {
            v["id"]
                .as_str()
                .and_then(|s| s.strip_prefix("chatcmpl-"))
                .map(String::from)
        })
        .unwrap();

    tokio::time::sleep(Duration::from_millis(25)).await;

    assert_eq!(
        json["choices"][0]["message"]["content"].as_str().unwrap(),
        "中文分块测试🚀"
    );
    assert_eq!(sse.content, "中文分块测试🚀");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(sse.finish_reason.as_deref(), Some("stop"));
    for chunk in &sse.chunks {
        assert!(!chunk.contains('\u{FFFD}'));
        assert!(!chunk.contains('结'));
        assert!(!chunk.contains('束'));
    }

    let guard = log.lock().unwrap();
    let json_acks = guard.acks_by_req.get(&json_req_id).cloned().unwrap_or_default();
    let sse_acks = guard.acks_by_req.get(&sse_req_id).cloned().unwrap_or_default();
    assert_eq!(json_acks, sse_acks);
    assert_eq!(
        json["usage"]["completion_tokens"].as_u64().unwrap() as usize,
        json_acks.len()
    );
    assert!(guard
        .cancels_by_req
        .get(&json_req_id)
        .is_some_and(|v| v.iter().any(|r| r == "stop_sequence")));
    assert!(guard
        .cancels_by_req
        .get(&sse_req_id)
        .is_some_and(|v| v.iter().any(|r| r == "stop_sequence")));
}

#[derive(Default)]
struct BackpressureWorkerState {
    sent_tokens: AtomicUsize,
    highest_acked: AtomicU64,
    max_observed_unacked: AtomicUsize,
    cancels: Mutex<Vec<(String, String)>>,
    ack_notify: Notify,
    cancel_notify: Notify,
}

/// Spawn a mock worker that enforces strict sliding-window ACK flow control (`unacked <= window`)
/// on `"slow_stream"` requests while answering `"fast_ping"` requests immediately.
async fn spawn_windowed_worker(
    total_slow_tokens: usize,
) -> (UnixStream, Arc<BackpressureWorkerState>, watch::Sender<bool>) {
    let (client_sock, sock) = UnixStream::pair().unwrap();
    let (mut reader, writer) = sock.into_split();
    let writer = Arc::new(tokio::sync::Mutex::new(writer));
    let state = Arc::new(BackpressureWorkerState::default());
    let state_bg = Arc::clone(&state);
    let (stop_tx, mut stop_rx) = watch::channel(false);

    tokio::spawn(async move {
        let mut decoder = FrameDecoder::new();
        let mut buf = [0u8; 4096];
        let mut conn_gen = 0u64;
        let cancelled_slow = Arc::new(tokio::sync::watch::channel(false).0);

        loop {
            let n = tokio::select! {
                biased;
                _ = stop_rx.changed() => {
                    if *stop_rx.borrow() {
                        break;
                    }
                    continue;
                }
                res = reader.read(&mut buf) => match res {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                },
            };
            decoder.push(&buf[..n]);
            while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                match msg {
                    GatewayToWorker::Hello {
                        protocol_version,
                        conn_gen: cg,
                    } => {
                        conn_gen = cg;
                        let ready = encode_frame(&WorkerToGateway::Ready {
                            protocol_version,
                            model_name: "qwen3-windowed".into(),
                            max_seq_len: 512,
                            max_batch_size: 4,
                            unified_pages: true,
                            prefix_cache_pages: 4,
                        })
                        .unwrap();
                        let _ = writer.lock().await.write_all(&ready).await;
                    }
                    GatewayToWorker::Ack { ack_seq, .. } => {
                        let mut cur = state_bg.highest_acked.load(Ordering::Acquire);
                        while ack_seq > cur {
                            match state_bg.highest_acked.compare_exchange(
                                cur,
                                ack_seq,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            ) {
                                Ok(_) => break,
                                Err(actual) => cur = actual,
                            }
                        }
                        state_bg.ack_notify.notify_waiters();
                    }
                    GatewayToWorker::Cancel {
                        request_id, reason, ..
                    } => {
                        state_bg
                            .cancels
                            .lock()
                            .unwrap()
                            .push((request_id, reason));
                        let _ = cancelled_slow.send_replace(true);
                        state_bg.cancel_notify.notify_waiters();
                        state_bg.ack_notify.notify_waiters();
                    }
                    GatewayToWorker::Submit {
                        request_id,
                        messages,
                        stream_window,
                        ..
                    } => {
                        let content = messages
                            .as_ref()
                            .and_then(|m| m.last())
                            .map(|m| m.content.as_str())
                            .unwrap_or("");
                        if content == "fast_ping" {
                            let tok = encode_frame(&WorkerToGateway::Token {
                                conn_gen,
                                request_id: request_id.clone(),
                                seq: 1,
                                token_id: 1,
                                text: "fast-ok".into(),
                                prompt_tokens: 2,
                                completion_tokens: 1,
                            })
                            .unwrap();
                            let fin = encode_frame(&WorkerToGateway::Finished {
                                conn_gen,
                                request_id,
                                seq: 2,
                                finish_reason: "stop".into(),
                                final_text: String::new(),
                                prompt_tokens: 2,
                                completion_tokens: 1,
                            })
                            .unwrap();
                            let mut w = writer.lock().await;
                            let _ = w.write_all(&tok).await;
                            let _ = w.write_all(&fin).await;
                        } else {
                            let window = stream_window.unwrap_or(2).max(1) as u64;
                            let writer_c = Arc::clone(&writer);
                            let state_c = Arc::clone(&state_bg);
                            let mut cancel_rx = cancelled_slow.subscribe();
                            let mut stop_sub = stop_rx.clone();
                            tokio::spawn(async move {
                                for seq in 1..=(total_slow_tokens as u64) {
                                    // Enforce strict sliding window: wait while unacked >= window.
                                    loop {
                                        if *cancel_rx.borrow() || *stop_sub.borrow() {
                                            return;
                                        }
                                        let acked = state_c.highest_acked.load(Ordering::Acquire);
                                        let unacked = (seq - 1).saturating_sub(acked);
                                        if unacked < window {
                                            break;
                                        }
                                        let notified = state_c.ack_notify.notified();
                                        tokio::select! {
                                            biased;
                                            _ = cancel_rx.changed() => {
                                                if *cancel_rx.borrow() {
                                                    return;
                                                }
                                            }
                                            _ = stop_sub.changed() => {
                                                if *stop_sub.borrow() {
                                                    return;
                                                }
                                            }
                                            _ = notified => {}
                                        }
                                    }

                                    let tok = encode_frame(&WorkerToGateway::Token {
                                        conn_gen,
                                        request_id: request_id.clone(),
                                        seq,
                                        token_id: seq as u32,
                                        text: format!("t{seq}-"),
                                        prompt_tokens: 3,
                                        completion_tokens: seq as usize,
                                    })
                                    .unwrap();
                                    if writer_c.lock().await.write_all(&tok).await.is_err() {
                                        return;
                                    }
                                    state_c.sent_tokens.store(seq as usize, Ordering::Release);
                                    let acked = state_c.highest_acked.load(Ordering::Acquire);
                                    let unacked_now = seq.saturating_sub(acked) as usize;
                                    state_c
                                        .max_observed_unacked
                                        .fetch_max(unacked_now, Ordering::AcqRel);
                                }

                                if *cancel_rx.borrow() || *stop_sub.borrow() {
                                    return;
                                }
                                let fin = encode_frame(&WorkerToGateway::Finished {
                                    conn_gen,
                                    request_id,
                                    seq: (total_slow_tokens + 1) as u64,
                                    finish_reason: "stop".into(),
                                    final_text: String::new(),
                                    prompt_tokens: 3,
                                    completion_tokens: total_slow_tokens,
                                })
                                .unwrap();
                                let _ = writer_c.lock().await.write_all(&fin).await;
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
    });

    (client_sock, state, stop_tx)
}

#[tokio::test]
async fn slow_sse_client_backpressure_pauses_worker_at_window_and_resumes_on_drain() {
    let total_tokens = 12usize;
    let stream_window = 2usize;
    let (sock, wstate, stop_tx) = spawn_windowed_worker(total_tokens).await;
    let worker = WorkerClient::from_stream(sock, 1).await.unwrap();
    let app_state = AppState::new(worker, Some(stream_window), Some(4));
    let app = build_router(app_state.clone());

    // 1. Open SSE stream and pause without reading the body yet.
    let sse_resp = app
        .clone()
        .oneshot(chat_req("slow_stream", true, None))
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut data_stream = sse_resp.into_body().into_data_stream();

    // Wait long enough for worker to fill bounded SSE buffer + ACK window, then pause.
    tokio::time::sleep(Duration::from_millis(120)).await;
    let paused_sent = wstate.sent_tokens.load(Ordering::Acquire);
    // Bounded SSE buffer capacity == stream_window (2) + unacked window (2) => at most 4 tokens sent.
    assert!(
        (stream_window..=stream_window * 2).contains(&paused_sent),
        "expected worker to pause between {stream_window} and {} tokens while SSE client stalled, got {paused_sent}",
        stream_window * 2
    );
    assert!(
        paused_sent < total_tokens,
        "worker must pause before completing all {total_tokens} tokens"
    );
    assert!(
        wstate.max_observed_unacked.load(Ordering::Acquire) <= stream_window,
        "worker unacked window violated"
    );

    // 2. While the slow SSE client is stalled, a concurrent fast request must NOT be blocked.
    let fast_resp = tokio::time::timeout(
        Duration::from_secs(2),
        app.clone().oneshot(chat_req("fast_ping", false, None)),
    )
    .await
    .expect("fast request must not be head-of-line blocked by slow SSE client")
    .unwrap();
    assert_eq!(fast_resp.status(), StatusCode::OK);
    let fast_json: serde_json::Value = serde_json::from_slice(
        &axum::body::to_bytes(fast_resp.into_body(), 1024 * 64)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(fast_json["choices"][0]["message"]["content"], "fast-ok");

    // Worker for slow stream should still be paused at the same point.
    assert_eq!(wstate.sent_tokens.load(Ordering::Acquire), paused_sent);

    // 3. Slowly drain SSE chunks one by one; worker must resume and complete cleanly.
    let mut collected = String::new();
    while let Some(frame) = tokio::time::timeout(Duration::from_secs(2), data_stream.next())
        .await
        .expect("timed out draining resumed SSE stream")
    {
        let bytes = frame.unwrap();
        collected.push_str(std::str::from_utf8(&bytes).unwrap());
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    let parsed = parse_sse_body(&collected);
    let expected: String = (1..=total_tokens).map(|i| format!("t{i}-")).collect();
    assert_eq!(parsed.content, expected);
    assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
    assert!(parsed.saw_done && !parsed.saw_error);
    assert_eq!(wstate.sent_tokens.load(Ordering::Acquire), total_tokens);
    assert!(wstate.max_observed_unacked.load(Ordering::Acquire) <= stream_window);

    // Allow background task drop guard to update counters.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(app_state.counters.active_requests.load(Ordering::Relaxed), 0);
    assert_eq!(
        app_state.counters.completed_requests.load(Ordering::Relaxed),
        2
    );

    let _ = stop_tx.send_replace(true);
}

#[tokio::test]
async fn early_sse_drop_under_backpressure_sends_timely_cancel_and_releases_counters() {
    let stream_window = 2usize;
    let (sock, wstate, stop_tx) = spawn_windowed_worker(20).await;
    let worker = WorkerClient::from_stream(sock, 1).await.unwrap();
    // max_in_flight = 1 strictly verifies semaphore permit release on early drop!
    let app_state = AppState::new(worker, Some(stream_window), Some(1));
    let app = build_router(app_state.clone());

    let sse_resp = app
        .clone()
        .oneshot(chat_req("slow_stream", true, None))
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let mut data_stream = sse_resp.into_body().into_data_stream();

    // Let worker hit the ACK window pause, read 1 SSE frame, then drop the client stream early.
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(wstate.sent_tokens.load(Ordering::Acquire) >= stream_window);
    assert!(wstate.sent_tokens.load(Ordering::Acquire) < 20);
    let first = tokio::time::timeout(Duration::from_secs(1), data_stream.next())
        .await
        .expect("expected first SSE chunk")
        .unwrap()
        .unwrap();
    assert!(!first.is_empty());
    drop(data_stream);

    // Worker must receive Cancel("client_disconnected") promptly without deadlocking.
    let cancel_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        if wstate
            .cancels
            .lock()
            .unwrap()
            .iter()
            .any(|(_, reason)| reason == "client_disconnected")
        {
            break;
        }
        assert!(
            tokio::time::Instant::now() < cancel_deadline,
            "timed out waiting for Cancel(client_disconnected) after early SSE drop"
        );
        let _ = tokio::time::timeout(
            Duration::from_millis(50),
            wstate.cancel_notify.notified(),
        )
        .await;
    }

    // Active counter and admission permit (max_in_flight = 1) must be released promptly.
    let counter_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while app_state.counters.active_requests.load(Ordering::Relaxed) != 0 {
        assert!(
            tokio::time::Instant::now() < counter_deadline,
            "active_requests counter leaked after early SSE drop"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        app_state.counters.cancelled_requests.load(Ordering::Relaxed),
        1
    );

    // Because max_in_flight = 1, a subsequent request succeeding proves zero permit leak.
    let next_resp = tokio::time::timeout(
        Duration::from_secs(2),
        app.oneshot(chat_req("fast_ping", false, None)),
    )
    .await
    .expect("follow-up request hung or starved")
    .unwrap();
    assert_eq!(next_resp.status(), StatusCode::OK);
    assert_eq!(app_state.counters.active_requests.load(Ordering::Relaxed), 0);

    let _ = stop_tx.send_replace(true);
}
