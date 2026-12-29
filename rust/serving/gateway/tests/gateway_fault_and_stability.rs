//! M3 Fault-Injection & Concurrency Stability test suite for `kestrel-gateway`.
//!
//! Covers:
//! 1. Worker disconnect / restart storm (rapid crashes + UDS unlink/rebind cycles
//!    under live JSON + SSE + `/health` traffic, verifying 200->503->200 transitions,
//!    zero hung futures, zero auto-replayed requests, strictly monotonic `conn_gen`,
//!    and full post-storm recovery).
//! 2. Wire framing & protocol fault injection end-to-end through Gateway
//!    (truncated header/payload, zero-length, oversized `u32::MAX`, invalid UTF-8,
//!    malformed JSON, sticky `Ready` + malformed frame, unexpected EOF, byte-by-byte
//!    fragmentation, sticky multi-frame writes, stale `conn_gen`, unknown `request_id`).
//! 3. Mixed slow/fast SSE & JSON fairness + cancel chaos (per-request `stream_window`
//!    and `2*W` in-flight bound, zero head-of-line blocking for fast clients, prefill &
//!    decode early drops, mid-stream worker crash, zero counter/permit drift).
//! 4. High-concurrency multi-wave stability (64+ concurrent bursts across multiple waves
//!    in both Python text-mode and Rust ByteLevel detokenizer mode, mixing normal `stop`,
//!    `length`, cross-token/overlapping stops, worker errors, client cancels, and 429
//!    admission backpressure).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::StreamExt;
use kestrel_gateway::{
    build_router, tokenizer::TokenizerEngine, worker_client::WorkerClient, AppState,
    ConnectionState, ReconnectConfig, WorkerConnectionManager,
};
use kestrel_proto::{
    encode_frame, FrameDecoder, GatewayToWorker, PageStats, WorkerToGateway, MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{watch, Notify};
use tower::ServiceExt;

static GW_FI_SOCK_SEQ: AtomicU64 = AtomicU64::new(1);
static GW_FI_TOK_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempSocket {
    path: PathBuf,
}

impl TempSocket {
    fn new(tag: &str) -> Self {
        let id = GW_FI_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(format!("/tmp/kgw-fi-{tag}-{pid}-{id}.sock"));
        let _ = std::fs::remove_file(&path);
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempSocket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

struct TempByteLevelTokenizer {
    dir: PathBuf,
    engine: Arc<TokenizerEngine>,
}

impl TempByteLevelTokenizer {
    fn new() -> Self {
        let id = GW_FI_TOK_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from(format!(
            "/tmp/kestrel-gw-fi-tok-{}-{id}",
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

async fn wait_true(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow_and_update() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow_and_update() {
            return;
        }
    }
}

fn raw_frame(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

fn ready_bytes(model: &str) -> Vec<u8> {
    encode_frame(&WorkerToGateway::Ready {
        protocol_version: PROTOCOL_VERSION,
        model_name: model.to_string(),
        max_seq_len: 512,
        max_batch_size: 32,
        unified_pages: true,
        prefix_cache_pages: 8,
    })
    .unwrap()
}

fn stats_bytes() -> Vec<u8> {
    encode_frame(&WorkerToGateway::Stats {
        queued: 0,
        prefilling: 0,
        decoding: 0,
        page_stats: Some(PageStats {
            total_pages: 32,
            active_pages: 0,
            pending_pages: 0,
            cached_pages: 4,
            free_pages: 28,
            in_flight_refs: 0,
        }),
    })
    .unwrap()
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

#[derive(Debug, Default)]
struct ParsedSse {
    content: String,
    chunks: Vec<String>,
    finish_reason: Option<String>,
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

async fn get_metrics_json(app: &axum::Router) -> serde_json::Value {
    let resp = tokio::time::timeout(
        Duration::from_secs(2),
        app.clone().oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        ),
    )
    .await
    .expect("/metrics request timed out")
    .unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "/metrics expected 200 OK");
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    serde_json::from_slice(&body).unwrap()
}

async fn wait_for_zero_active_and_full_permits(
    app: &axum::Router,
    state: &AppState,
    expected_permits: usize,
) -> serde_json::Value {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    loop {
        let active = state.counters.active_requests.load(Ordering::Relaxed);
        let permits = state
            .admission
            .as_ref()
            .map(|s| s.available_permits())
            .unwrap_or(expected_permits);
        if active == 0 && permits == expected_permits {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "counter/permit drift detected: active_requests={active}, available_permits={permits}/{expected_permits}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let metrics = get_metrics_json(app).await;
    assert_eq!(metrics["gateway"]["active_requests"], 0);
    let total = metrics["gateway"]["total_requests"].as_u64().unwrap();
    let completed = metrics["gateway"]["completed_requests"].as_u64().unwrap();
    let cancelled = metrics["gateway"]["cancelled_requests"].as_u64().unwrap();
    assert_eq!(
        total,
        completed + cancelled,
        "gateway counter conservation violated: total={total}, completed={completed}, cancelled={cancelled}"
    );
    metrics
}

// ============================================================================
// 1. Worker Disconnect / Restart Storm (HTTP + SSE + /health)
// ============================================================================

#[derive(Default)]
struct StormGatewayWorkerLog {
    handshakes: Vec<u64>,
    submits: Vec<(u64, String)>,
}

struct StormGatewayWorker {
    log: Arc<Mutex<StormGatewayWorkerLog>>,
    stop_tx: watch::Sender<bool>,
    join: tokio::task::JoinHandle<()>,
}

impl StormGatewayWorker {
    fn spawn(socket_path: &Path, model: &str, emit_delay_ms: u64) -> Self {
        let _ = std::fs::remove_file(socket_path);
        let listener = UnixListener::bind(socket_path).expect("bind storm gateway worker");
        let log = Arc::new(Mutex::new(StormGatewayWorkerLog::default()));
        let log_bg = Arc::clone(&log);
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let model = model.to_string();

        let join = tokio::spawn(async move {
            let mut conn_tasks = Vec::new();
            loop {
                let accepted = tokio::select! {
                    biased;
                    _ = wait_true(&mut stop_rx) => break,
                    res = listener.accept() => res,
                };
                let Ok((sock, _)) = accepted else {
                    break;
                };
                let (mut reader, writer) = sock.into_split();
                let writer = Arc::new(tokio::sync::Mutex::new(writer));
                let log_c = Arc::clone(&log_bg);
                let mut conn_stop = stop_rx.clone();
                let model_c = model.clone();

                conn_tasks.push(tokio::spawn(async move {
                    let mut decoder = FrameDecoder::new();
                    let mut buf = [0u8; 4096];
                    let mut conn_gen = 0u64;
                    let mut req_tasks = Vec::new();
                    loop {
                        let n = tokio::select! {
                            biased;
                            _ = wait_true(&mut conn_stop) => break,
                            res = reader.read(&mut buf) => match res {
                                Ok(0) | Err(_) => break,
                                Ok(n) => n,
                            },
                        };
                        decoder.push(&buf[..n]);
                        while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                            match msg {
                                GatewayToWorker::Hello { conn_gen: cg, .. } => {
                                    conn_gen = cg;
                                    log_c.lock().unwrap().handshakes.push(cg);
                                    if writer
                                        .lock()
                                        .await
                                        .write_all(&ready_bytes(&model_c))
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                                GatewayToWorker::GetStats {} => {
                                    let _ = writer.lock().await.write_all(&stats_bytes()).await;
                                }
                                GatewayToWorker::Ping { nonce } => {
                                    let pong =
                                        encode_frame(&WorkerToGateway::Pong { nonce }).unwrap();
                                    let _ = writer.lock().await.write_all(&pong).await;
                                }
                                GatewayToWorker::Submit {
                                    conn_gen: cg,
                                    request_id,
                                    ..
                                } => {
                                    log_c
                                        .lock()
                                        .unwrap()
                                        .submits
                                        .push((cg, request_id.clone()));
                                    let w = Arc::clone(&writer);
                                    let mut stop_sub = conn_stop.clone();
                                    let cg_local = conn_gen;
                                    req_tasks.push(tokio::spawn(async move {
                                        for seq in 1..=3u64 {
                                            if emit_delay_ms > 0 {
                                                tokio::select! {
                                                    biased;
                                                    _ = wait_true(&mut stop_sub) => return,
                                                    _ = tokio::time::sleep(Duration::from_millis(emit_delay_ms)) => {}
                                                }
                                            }
                                            let tok = encode_frame(&WorkerToGateway::Token {
                                                conn_gen: cg_local,
                                                request_id: request_id.clone(),
                                                seq,
                                                token_id: seq as u32,
                                                text: format!("g{cg_local}-{seq}|"),
                                                prompt_tokens: 2,
                                                completion_tokens: seq as usize,
                                            })
                                            .unwrap();
                                            if w.lock().await.write_all(&tok).await.is_err() {
                                                return;
                                            }
                                        }
                                        let fin = encode_frame(&WorkerToGateway::Finished {
                                            conn_gen: cg_local,
                                            request_id,
                                            seq: 4,
                                            finish_reason: "stop".into(),
                                            final_text: String::new(),
                                            prompt_tokens: 2,
                                            completion_tokens: 3,
                                        })
                                        .unwrap();
                                        let _ = w.lock().await.write_all(&fin).await;
                                    }));
                                }
                                GatewayToWorker::Ack { .. } | GatewayToWorker::Cancel { .. } => {}
                            }
                        }
                    }
                    for t in req_tasks {
                        t.abort();
                    }
                }));
            }
            for t in conn_tasks {
                let _ = t.await;
            }
        });

        Self { log, stop_tx, join }
    }

    async fn crash_and_unlink(self, socket_path: &Path) -> Arc<Mutex<StormGatewayWorkerLog>> {
        let _ = self.stop_tx.send_replace(true);
        let _ = self.join.await;
        let _ = std::fs::remove_file(socket_path);
        self.log
    }
}

#[tokio::test]
async fn worker_disconnect_restart_storm_http_sse_health_and_zero_replay() {
    const MAX_IN_FLIGHT: usize = 16;
    let sock = TempSocket::new("storm-http");
    let worker0 = StormGatewayWorker::spawn(sock.path(), "storm-w0", 4);

    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(10),
        max_backoff: Duration::from_millis(30),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(200),
        initial_conn_gen: 1,
    };
    let manager = WorkerConnectionManager::connect(sock.path(), cfg, Duration::from_secs(2))
        .await
        .expect("initial connect");
    let state = AppState::from_manager(Arc::clone(&manager), Some(2), Some(MAX_IN_FLIGHT));
    let app = build_router(state.clone());

    let storm_done = Arc::new(AtomicBool::new(false));
    let mut client_handles = Vec::new();

    // 4 concurrent JSON clients + 4 concurrent SSE clients hammering Gateway during the storm.
    for idx in 0..8usize {
        let app_c = app.clone();
        let done = Arc::clone(&storm_done);
        let is_sse = idx % 2 == 1;
        client_handles.push(tokio::spawn(async move {
            let mut ok_count = 0usize;
            let mut err_count = 0usize;
            let mut iter = 0usize;
            while !done.load(Ordering::Acquire) {
                iter += 1;
                let resp = tokio::time::timeout(
                    Duration::from_secs(3),
                    app_c
                        .clone()
                        .oneshot(chat_req(&format!("c{idx}-{iter}"), is_sse, None)),
                )
                .await
                .expect("HTTP request hung during restart storm")
                .unwrap();

                let status = resp.status();
                if status == StatusCode::SERVICE_UNAVAILABLE
                    || status == StatusCode::BAD_GATEWAY
                    || status == StatusCode::TOO_MANY_REQUESTS
                {
                    err_count += 1;
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    continue;
                }
                assert_eq!(status, StatusCode::OK, "unexpected HTTP status {status}");
                let bytes = tokio::time::timeout(
                    Duration::from_secs(3),
                    axum::body::to_bytes(resp.into_body(), 1024 * 64),
                )
                .await
                .expect("response body hung during restart storm")
                .unwrap();
                if is_sse {
                    let raw = String::from_utf8(bytes.to_vec()).unwrap();
                    let parsed = parse_sse_body(&raw);
                    if parsed.saw_error {
                        assert!(
                            !parsed.saw_done,
                            "disconnected SSE stream must never forge [DONE]: {raw}"
                        );
                        err_count += 1;
                    } else {
                        assert!(parsed.saw_done, "healthy SSE missing [DONE]: {raw}");
                        assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
                        ok_count += 1;
                    }
                } else {
                    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                    assert_eq!(json["choices"][0]["finish_reason"], "stop");
                    ok_count += 1;
                }
            }
            (ok_count, err_count)
        }));
    }

    // Track explicit /health transitions (200 -> 503 -> 200) across 5 rapid crash/rebind cycles.
    let mut worker_logs = Vec::new();
    let mut current_worker = worker0;
    let mut prev_gen = 1u64;
    let mut observed_200_to_503_to_200 = 0usize;

    for cycle in 1..=5u64 {
        // Verify /health is 200 before crash.
        let h_up = app
            .clone()
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(h_up.status(), StatusCode::OK);

        tokio::time::sleep(Duration::from_millis(45)).await;
        let crashed_log = current_worker.crash_and_unlink(sock.path()).await;
        worker_logs.push(crashed_log);

        tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
            .await
            .expect("manager failed to detect worker crash");

        // Verify /health transitions to 503 during outage.
        let h_down = app
            .clone()
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(h_down.status(), StatusCode::SERVICE_UNAVAILABLE);

        tokio::time::sleep(Duration::from_millis(20)).await;

        current_worker = StormGatewayWorker::spawn(sock.path(), &format!("storm-w{cycle}"), 4);
        let next_gen = tokio::time::timeout(
            Duration::from_secs(3),
            manager.wait_until_connected(prev_gen + 1),
        )
        .await
        .expect("gateway did not auto-reconnect after rebind")
        .expect("reconnected");
        assert!(next_gen > prev_gen);
        prev_gen = next_gen;

        // Verify /health transitions back to 200 with updated model name.
        let h_rec = app
            .clone()
            .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(h_rec.status(), StatusCode::OK);
        let h_body = axum::body::to_bytes(h_rec.into_body(), 1024 * 16)
            .await
            .unwrap();
        let h_json: serde_json::Value = serde_json::from_slice(&h_body).unwrap();
        assert_eq!(h_json["model"], format!("storm-w{cycle}"));
        observed_200_to_503_to_200 += 1;
    }
    assert_eq!(observed_200_to_503_to_200, 5);

    storm_done.store(true, Ordering::Release);
    let mut total_ok = 0usize;
    let mut total_err = 0usize;
    for h in client_handles {
        let (ok, err) = tokio::time::timeout(Duration::from_secs(4), h)
            .await
            .expect("client task hung after storm")
            .expect("client task panicked");
        total_ok += ok;
        total_err += err;
    }
    assert!(total_ok > 0, "expected completed requests during storm");
    assert!(total_err > 0, "expected outage/disconnect errors during storm");

    // Verify zero active requests & full permit recovery after storm settles.
    let metrics = wait_for_zero_active_and_full_permits(&app, &state, MAX_IN_FLIGHT).await;
    assert_eq!(metrics["connection"]["state"], "connected");
    assert!(metrics["connection"]["reconnect_count"].as_u64().unwrap() >= 5);

    // Run a full-capacity wave (16 concurrent JSON + SSE) to prove zero permit leak.
    let settled_gen = manager.active_conn_gen().unwrap();
    let mut post_wave = Vec::new();
    for i in 0..MAX_IN_FLIGHT {
        let app_c = app.clone();
        let is_sse = i % 2 == 1;
        post_wave.push(tokio::spawn(async move {
            let resp = tokio::time::timeout(
                Duration::from_secs(3),
                app_c
                    .oneshot(chat_req(&format!("post-{i}"), is_sse, None)),
            )
            .await
            .expect("post-storm request hung")
            .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                .await
                .unwrap();
            let expected = format!("g{settled_gen}-1|g{settled_gen}-2|g{settled_gen}-3|");
            if is_sse {
                let parsed = parse_sse_body(std::str::from_utf8(&bytes).unwrap());
                assert_eq!(parsed.content, expected);
                assert!(parsed.saw_done && !parsed.saw_error);
            } else {
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(json["choices"][0]["message"]["content"], expected);
            }
        }));
    }
    for t in post_wave {
        t.await.unwrap();
    }
    wait_for_zero_active_and_full_permits(&app, &state, MAX_IN_FLIGHT).await;

    let final_log = current_worker.crash_and_unlink(sock.path()).await;
    worker_logs.push(final_log);
    manager.shutdown();

    // Verify strictly monotonic conn_gen and ZERO auto-replayed request_ids across all workers.
    let mut all_handshakes = Vec::new();
    let mut seen_rids: HashMap<String, usize> = HashMap::new();
    for (w_idx, log_arc) in worker_logs.iter().enumerate() {
        let guard = log_arc.lock().unwrap();
        let gen_set: HashSet<u64> = guard.handshakes.iter().copied().collect();
        all_handshakes.extend(guard.handshakes.iter().copied());
        for (cg, rid) in &guard.submits {
            assert!(gen_set.contains(cg));
            if let Some(prev) = seen_rids.insert(rid.clone(), w_idx) {
                panic!("request_id {rid} was replayed across workers ({prev} -> {w_idx})");
            }
        }
    }
    for pair in all_handshakes.windows(2) {
        assert!(pair[1] > pair[0], "non-monotonic conn_gen: {all_handshakes:?}");
    }
}

// ============================================================================
// 2. Wire Framing & Protocol Fault Injection (End-to-End through Gateway)
// ============================================================================

#[tokio::test]
async fn gateway_wire_framing_and_protocol_fault_injection_recovers_cleanly() {
    const MAX_IN_FLIGHT: usize = 8;
    let sock = TempSocket::new("wire-gw");
    let listener = UnixListener::bind(sock.path()).expect("bind wire fault listener");
    let (stop_tx, mut stop_rx) = watch::channel(false);

    // 3 handshake faults + 1 sticky Ready+malformed + 7 active-stream faults -> gen 12 healthy.
    const HANDSHAKE_FAULTS: usize = 3;
    const ACTIVE_FAULTS: usize = 7;
    const HEALTHY_GEN: u64 = (HANDSHAKE_FAULTS + 1 + ACTIVE_FAULTS + 1) as u64; // 12

    let server = tokio::spawn(async move {
        let mut attempt = 0usize;
        loop {
            let accepted = tokio::select! {
                biased;
                _ = wait_true(&mut stop_rx) => break,
                res = listener.accept() => res,
            };
            let Ok((mut stream, _)) = accepted else {
                break;
            };
            // Read Hello.
            let mut decoder = FrameDecoder::new();
            let mut buf = [0u8; 4096];
            let mut conn_gen = 0u64;
            while let Ok(n) = stream.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                decoder.push(&buf[..n]);
                if let Ok(Some(GatewayToWorker::Hello { conn_gen: cg, .. })) =
                    decoder.next_frame::<GatewayToWorker>()
                {
                    conn_gen = cg;
                    break;
                }
            }
            if conn_gen == 0 {
                continue;
            }
            attempt += 1;

            match attempt {
                1 => {
                    // Handshake fault: zero-length prefix.
                    let _ = stream.write_all(&0u32.to_be_bytes()).await;
                    continue;
                }
                2 => {
                    // Handshake fault: oversized length prefix.
                    let _ = stream
                        .write_all(&((MAX_FRAME_BYTES + 1) as u32).to_be_bytes())
                        .await;
                    continue;
                }
                3 => {
                    // Handshake fault: invalid UTF-8 bytes.
                    let _ = stream.write_all(&raw_frame(&[0xff, 0xfe, 0xfd])).await;
                    continue;
                }
                4 => {
                    // Sticky Ready + malformed JSON in one write!
                    let mut combined = ready_bytes("sticky-bad");
                    combined.extend_from_slice(&raw_frame(b"{broken-json"));
                    let _ = stream.write_all(&combined).await;
                    tokio::time::sleep(Duration::from_millis(30)).await;
                    continue;
                }
                5..=11 => {
                    // Active-stream faults: complete handshake, wait for 2 Submits (JSON + SSE),
                    // then inject the wire fault.
                    if stream
                        .write_all(&ready_bytes(&format!("active-fault-{attempt}")))
                        .await
                        .is_err()
                    {
                        continue;
                    }
                    let mut req_ids = Vec::new();
                    let read_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
                    while req_ids.len() < 2 && tokio::time::Instant::now() < read_deadline {
                        while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                            if let GatewayToWorker::Submit { request_id, .. } = msg {
                                req_ids.push(request_id);
                            }
                        }
                        if req_ids.len() >= 2 {
                            break;
                        }
                        match tokio::time::timeout(
                            Duration::from_millis(200),
                            stream.read(&mut buf),
                        )
                        .await
                        {
                            Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
                            Ok(Ok(n)) => decoder.push(&buf[..n]),
                        }
                    }

                    match attempt {
                        5 => {
                            // Truncated 2-byte header + EOF.
                            let _ = stream.write_all(&[0u8, 0u8]).await;
                        }
                        6 => {
                            // Truncated payload + EOF.
                            let mut bad = Vec::new();
                            bad.extend_from_slice(&128u32.to_be_bytes());
                            bad.extend_from_slice(br#"{"type":"token","seq":1"#);
                            let _ = stream.write_all(&bad).await;
                        }
                        7 => {
                            // Zero-length prefix mid-stream.
                            let _ = stream.write_all(&0u32.to_be_bytes()).await;
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        }
                        8 => {
                            // Oversized u32::MAX length prefix mid-stream.
                            let _ = stream.write_all(&u32::MAX.to_be_bytes()).await;
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        }
                        9 => {
                            // Invalid UTF-8 mid-stream.
                            let _ = stream
                                .write_all(&raw_frame(&[b'{', 0xff, 0x80, b'}']))
                                .await;
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        }
                        10 => {
                            // Malformed JSON mid-stream.
                            let _ = stream
                                .write_all(&raw_frame(br#"{"type":"token","bad":true}"#))
                                .await;
                            tokio::time::sleep(Duration::from_millis(25)).await;
                        }
                        11 => {
                            // Emit 1 valid token for each request, then unexpected EOF.
                            for rid in &req_ids {
                                let tok = encode_frame(&WorkerToGateway::Token {
                                    conn_gen,
                                    request_id: rid.clone(),
                                    seq: 1,
                                    token_id: 1,
                                    text: "half-".into(),
                                    prompt_tokens: 2,
                                    completion_tokens: 1,
                                })
                                .unwrap();
                                let _ = stream.write_all(&tok).await;
                            }
                        }
                        _ => unreachable!(),
                    }
                    drop(stream);
                    continue;
                }
                _ => {
                    // Healthy recovery generation: byte-by-byte fragmented Ready +
                    // interleaved stale-conn_gen / unknown-request_id noise + sticky/fragmented replies.
                    for byte in ready_bytes("gw-wire-recovered").chunks(1) {
                        if stream.write_all(byte).await.is_err() {
                            return;
                        }
                    }
                    loop {
                        let n = tokio::select! {
                            biased;
                            _ = wait_true(&mut stop_rx) => return,
                            res = stream.read(&mut buf) => match res {
                                Ok(0) | Err(_) => return,
                                Ok(n) => n,
                            },
                        };
                        decoder.push(&buf[..n]);
                        while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                            match msg {
                                GatewayToWorker::GetStats {} => {
                                    let _ = stream.write_all(&stats_bytes()).await;
                                }
                                GatewayToWorker::Submit {
                                    request_id,
                                    messages,
                                    ..
                                } => {
                                    let prompt = messages
                                        .as_ref()
                                        .and_then(|m| m.last())
                                        .map(|m| m.content.as_str())
                                        .unwrap_or("");
                                    // Interleave stale conn_gen + unknown request_id noise.
                                    let noise = [
                                        WorkerToGateway::Token {
                                            conn_gen: conn_gen - 1,
                                            request_id: request_id.clone(),
                                            seq: 1,
                                            token_id: 99,
                                            text: "STALE_OLD".into(),
                                            prompt_tokens: 1,
                                            completion_tokens: 1,
                                        },
                                        WorkerToGateway::Error {
                                            conn_gen: conn_gen + 7,
                                            request_id: Some(request_id.clone()),
                                            code: "stale_future".into(),
                                            message: "ignore".into(),
                                        },
                                        WorkerToGateway::Token {
                                            conn_gen,
                                            request_id: "ghost-request".into(),
                                            seq: 1,
                                            token_id: 98,
                                            text: "GHOST".into(),
                                            prompt_tokens: 1,
                                            completion_tokens: 1,
                                        },
                                        WorkerToGateway::Error {
                                            conn_gen,
                                            request_id: None,
                                            code: "info".into(),
                                            message: "ignored".into(),
                                        },
                                    ];
                                    for f in noise {
                                        let _ = stream.write_all(&encode_frame(&f).unwrap()).await;
                                    }

                                    let mut wire = Vec::new();
                                    wire.extend_from_slice(
                                        &encode_frame(&WorkerToGateway::Token {
                                            conn_gen,
                                            request_id: request_id.clone(),
                                            seq: 1,
                                            token_id: 1,
                                            text: format!("clean-{prompt}-"),
                                            prompt_tokens: 3,
                                            completion_tokens: 1,
                                        })
                                        .unwrap(),
                                    );
                                    wire.extend_from_slice(
                                        &encode_frame(&WorkerToGateway::Token {
                                            conn_gen,
                                            request_id: request_id.clone(),
                                            seq: 2,
                                            token_id: 2,
                                            text: "ok".into(),
                                            prompt_tokens: 3,
                                            completion_tokens: 2,
                                        })
                                        .unwrap(),
                                    );
                                    wire.extend_from_slice(
                                        &encode_frame(&WorkerToGateway::Finished {
                                            conn_gen,
                                            request_id,
                                            seq: 3,
                                            finish_reason: "stop".into(),
                                            final_text: String::new(),
                                            prompt_tokens: 3,
                                            completion_tokens: 2,
                                        })
                                        .unwrap(),
                                    );
                                    if prompt.starts_with("frag") {
                                        for b in wire.chunks(1) {
                                            let _ = stream.write_all(b).await;
                                        }
                                    } else {
                                        let _ = stream.write_all(&wire).await;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    });

    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(8),
        max_backoff: Duration::from_millis(25),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(200),
        initial_conn_gen: 1,
    };
    let manager = WorkerConnectionManager::start(sock.path(), cfg);
    let state = AppState::from_manager(Arc::clone(&manager), Some(2), Some(MAX_IN_FLIGHT));
    let app = build_router(state.clone());

    // Drive active-stream faults (gens 5..=11) with live JSON + SSE requests on each generation.
    for fault_gen in 5..HEALTHY_GEN {
        let g = tokio::time::timeout(
            Duration::from_secs(4),
            manager.wait_until_connected(fault_gen),
        )
        .await
        .expect("timed out waiting for fault gen")
        .expect("manager closed");
        assert_eq!(g, fault_gen);

        let app_j = app.clone();
        let json_task = tokio::spawn(async move {
            app_j
                .oneshot(chat_req(&format!("fault-j-{g}"), false, None))
                .await
                .unwrap()
        });
        let sse_resp = app
            .clone()
            .oneshot(chat_req(&format!("fault-s-{g}"), true, None))
            .await
            .unwrap();
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let sse_task = tokio::spawn(async move {
            let bytes = axum::body::to_bytes(sse_resp.into_body(), 1024 * 64)
                .await
                .unwrap();
            String::from_utf8(bytes.to_vec()).unwrap()
        });

        let json_resp = tokio::time::timeout(Duration::from_secs(3), json_task)
            .await
            .expect("JSON request hung on wire fault")
            .unwrap();
        assert!(
            json_resp.status() == StatusCode::BAD_GATEWAY
                || json_resp.status() == StatusCode::SERVICE_UNAVAILABLE,
            "expected 502/503 on wire fault gen {g}, got {}",
            json_resp.status()
        );

        let sse_raw = tokio::time::timeout(Duration::from_secs(3), sse_task)
            .await
            .expect("SSE stream hung on wire fault")
            .unwrap();
        let parsed = parse_sse_body(&sse_raw);
        assert!(
            parsed.saw_error,
            "SSE missing error event on wire fault gen {g}: {sse_raw}"
        );
        assert!(
            !parsed.saw_done,
            "SSE forged [DONE] on wire fault gen {g}: {sse_raw}"
        );

        tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
            .await
            .expect("manager failed to drop bad wire connection");
    }

    // Wait for healthy recovery on gen 12.
    let rec_gen = tokio::time::timeout(
        Duration::from_secs(4),
        manager.wait_until_connected(HEALTHY_GEN),
    )
    .await
    .expect("timed out waiting for wire recovery")
    .expect("connected");
    assert_eq!(rec_gen, HEALTHY_GEN);
    assert_eq!(manager.state(), ConnectionState::Connected);

    // Run fragmented + sticky JSON and SSE requests on recovered connection.
    for (tag, is_sse) in [
        ("frag-json", false),
        ("frag-sse", true),
        ("sticky-json", false),
        ("sticky-sse", true),
    ] {
        let resp = app
            .clone()
            .oneshot(chat_req(tag, is_sse, None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
            .await
            .unwrap();
        let expected = format!("clean-{tag}-ok");
        if is_sse {
            let parsed = parse_sse_body(std::str::from_utf8(&bytes).unwrap());
            assert_eq!(parsed.content, expected);
            assert!(parsed.saw_done && !parsed.saw_error);
            assert!(!parsed.content.contains("STALE"));
            assert!(!parsed.content.contains("GHOST"));
        } else {
            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(json["choices"][0]["message"]["content"], expected);
            assert_eq!(json["usage"]["completion_tokens"], 2);
        }
    }

    let metrics = wait_for_zero_active_and_full_permits(&app, &state, MAX_IN_FLIGHT).await;
    assert_eq!(metrics["connection"]["conn_gen"], HEALTHY_GEN);
    assert_eq!(metrics["connection"]["failed_attempts"], HANDSHAKE_FAULTS);
    // 4 recovered requests * 2 stale conn_gen frames each = 8 stale frames dropped.
    assert_eq!(metrics["connection"]["stale_messages_dropped"], 8);

    manager.shutdown();
    let _ = stop_tx.send_replace(true);
    let _ = server.await;
}

// ============================================================================
// 3. Mixed Slow/Fast SSE & JSON Fairness + Cancel Chaos + Mid-Stream Crash
// ============================================================================

struct PerReqWindowState {
    sent: AtomicUsize,
    highest_acked: AtomicU64,
    max_unacked: AtomicUsize,
    cancelled: watch::Sender<bool>,
    ack_notify: Notify,
}

impl PerReqWindowState {
    fn new() -> Self {
        Self {
            sent: AtomicUsize::new(0),
            highest_acked: AtomicU64::new(0),
            max_unacked: AtomicUsize::new(0),
            cancelled: watch::channel(false).0,
            ack_notify: Notify::new(),
        }
    }
}

#[derive(Default)]
struct FairnessWorkerState {
    reqs_by_tag: Mutex<HashMap<String, Arc<PerReqWindowState>>>,
    reqs_by_id: Mutex<HashMap<String, Arc<PerReqWindowState>>>,
    cancels_by_tag: Mutex<HashMap<String, Vec<String>>>,
    id_to_tag: Mutex<HashMap<String, String>>,
    submit_notify: Notify,
    cancel_notify: Notify,
}

struct FairnessWorker {
    state: Arc<FairnessWorkerState>,
    stop_tx: watch::Sender<bool>,
    join: tokio::task::JoinHandle<()>,
}

impl FairnessWorker {
    fn spawn(socket_path: &Path, model: &str, slow_total_tokens: usize) -> Self {
        let _ = std::fs::remove_file(socket_path);
        let listener = UnixListener::bind(socket_path).expect("bind fairness worker");
        let state = Arc::new(FairnessWorkerState::default());
        let state_bg = Arc::clone(&state);
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let model = model.to_string();

        let join = tokio::spawn(async move {
            let mut conn_tasks = Vec::new();
            loop {
                let accepted = tokio::select! {
                    biased;
                    _ = wait_true(&mut stop_rx) => break,
                    res = listener.accept() => res,
                };
                let Ok((sock, _)) = accepted else {
                    break;
                };
                let (mut reader, writer) = sock.into_split();
                let writer = Arc::new(tokio::sync::Mutex::new(writer));
                let st = Arc::clone(&state_bg);
                let mut conn_stop = stop_rx.clone();
                let model_c = model.clone();

                conn_tasks.push(tokio::spawn(async move {
                    let mut decoder = FrameDecoder::new();
                    let mut buf = [0u8; 4096];
                    let mut conn_gen = 0u64;
                    let mut gen_tasks = Vec::new();

                    loop {
                        let n = tokio::select! {
                            biased;
                            _ = wait_true(&mut conn_stop) => break,
                            res = reader.read(&mut buf) => match res {
                                Ok(0) | Err(_) => break,
                                Ok(n) => n,
                            },
                        };
                        decoder.push(&buf[..n]);
                        while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                            match msg {
                                GatewayToWorker::Hello { conn_gen: cg, .. } => {
                                    conn_gen = cg;
                                    if writer
                                        .lock()
                                        .await
                                        .write_all(&ready_bytes(&model_c))
                                        .await
                                        .is_err()
                                    {
                                        return;
                                    }
                                }
                                GatewayToWorker::GetStats {} => {
                                    let _ = writer.lock().await.write_all(&stats_bytes()).await;
                                }
                                GatewayToWorker::Ack {
                                    request_id,
                                    ack_seq,
                                    ..
                                } => {
                                    let maybe = st.reqs_by_id.lock().unwrap().get(&request_id).cloned();
                                    if let Some(req_st) = maybe {
                                        let mut cur = req_st.highest_acked.load(Ordering::Acquire);
                                        while ack_seq > cur {
                                            match req_st.highest_acked.compare_exchange(
                                                cur,
                                                ack_seq,
                                                Ordering::AcqRel,
                                                Ordering::Acquire,
                                            ) {
                                                Ok(_) => break,
                                                Err(actual) => cur = actual,
                                            }
                                        }
                                        req_st.ack_notify.notify_waiters();
                                    }
                                }
                                GatewayToWorker::Cancel {
                                    request_id, reason, ..
                                } => {
                                    let tag = st.id_to_tag.lock().unwrap().get(&request_id).cloned();
                                    if let Some(tag) = tag {
                                        st.cancels_by_tag
                                            .lock()
                                            .unwrap()
                                            .entry(tag)
                                            .or_default()
                                            .push(reason);
                                    }
                                    if let Some(req_st) =
                                        st.reqs_by_id.lock().unwrap().get(&request_id).cloned()
                                    {
                                        let _ = req_st.cancelled.send_replace(true);
                                        req_st.ack_notify.notify_waiters();
                                    }
                                    st.cancel_notify.notify_waiters();
                                }
                                GatewayToWorker::Submit {
                                    request_id,
                                    messages,
                                    stream_window,
                                    ..
                                } => {
                                    let tag = messages
                                        .as_ref()
                                        .and_then(|m| m.last())
                                        .map(|m| m.content.clone())
                                        .unwrap_or_default();
                                    let req_st = Arc::new(PerReqWindowState::new());
                                    st.id_to_tag
                                        .lock()
                                        .unwrap()
                                        .insert(request_id.clone(), tag.clone());
                                    st.reqs_by_tag
                                        .lock()
                                        .unwrap()
                                        .insert(tag.clone(), Arc::clone(&req_st));
                                    st.reqs_by_id
                                        .lock()
                                        .unwrap()
                                        .insert(request_id.clone(), Arc::clone(&req_st));
                                    st.submit_notify.notify_waiters();

                                    if tag.starts_with("prefill_stall") {
                                        // Hold indefinitely until cancelled or worker crashes.
                                        continue;
                                    }
                                    if tag.starts_with("fast") {
                                        let w = Arc::clone(&writer);
                                        let cg_local = conn_gen;
                                        gen_tasks.push(tokio::spawn(async move {
                                            let tok = encode_frame(&WorkerToGateway::Token {
                                                conn_gen: cg_local,
                                                request_id: request_id.clone(),
                                                seq: 1,
                                                token_id: 1,
                                                text: format!("ok-{tag}"),
                                                prompt_tokens: 2,
                                                completion_tokens: 1,
                                            })
                                            .unwrap();
                                            let fin = encode_frame(&WorkerToGateway::Finished {
                                                conn_gen: cg_local,
                                                request_id,
                                                seq: 2,
                                                finish_reason: "stop".into(),
                                                final_text: String::new(),
                                                prompt_tokens: 2,
                                                completion_tokens: 1,
                                            })
                                            .unwrap();
                                            let mut guard = w.lock().await;
                                            let _ = guard.write_all(&tok).await;
                                            let _ = guard.write_all(&fin).await;
                                        }));
                                    } else {
                                        // Windowed slow stream enforcing strict `unacked <= stream_window`.
                                        let window = stream_window.unwrap_or(2).max(1) as u64;
                                        let w = Arc::clone(&writer);
                                        let mut cancel_rx = req_st.cancelled.subscribe();
                                        let mut stop_sub = conn_stop.clone();
                                        let cg_local = conn_gen;
                                        gen_tasks.push(tokio::spawn(async move {
                                            for seq in 1..=(slow_total_tokens as u64) {
                                                loop {
                                                    if *cancel_rx.borrow() || *stop_sub.borrow() {
                                                        return;
                                                    }
                                                    let acked =
                                                        req_st.highest_acked.load(Ordering::Acquire);
                                                    let unacked = (seq - 1).saturating_sub(acked);
                                                    if unacked < window {
                                                        break;
                                                    }
                                                    let notified = req_st.ack_notify.notified();
                                                    tokio::select! {
                                                        biased;
                                                        _ = wait_true(&mut cancel_rx) => return,
                                                        _ = wait_true(&mut stop_sub) => return,
                                                        _ = notified => {}
                                                    }
                                                }
                                                let tok = encode_frame(&WorkerToGateway::Token {
                                                    conn_gen: cg_local,
                                                    request_id: request_id.clone(),
                                                    seq,
                                                    token_id: seq as u32,
                                                    text: format!("s{seq}."),
                                                    prompt_tokens: 3,
                                                    completion_tokens: seq as usize,
                                                })
                                                .unwrap();
                                                if w.lock().await.write_all(&tok).await.is_err() {
                                                    return;
                                                }
                                                req_st.sent.store(seq as usize, Ordering::Release);
                                                let acked =
                                                    req_st.highest_acked.load(Ordering::Acquire);
                                                let unacked_now = seq.saturating_sub(acked) as usize;
                                                req_st
                                                    .max_unacked
                                                    .fetch_max(unacked_now, Ordering::AcqRel);
                                            }
                                            if *cancel_rx.borrow() || *stop_sub.borrow() {
                                                return;
                                            }
                                            let fin = encode_frame(&WorkerToGateway::Finished {
                                                conn_gen: cg_local,
                                                request_id,
                                                seq: (slow_total_tokens + 1) as u64,
                                                finish_reason: "stop".into(),
                                                final_text: String::new(),
                                                prompt_tokens: 3,
                                                completion_tokens: slow_total_tokens,
                                            })
                                            .unwrap();
                                            let _ = w.lock().await.write_all(&fin).await;
                                        }));
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    for t in gen_tasks {
                        t.abort();
                    }
                }));
            }
            for t in conn_tasks {
                let _ = t.await;
            }
        });

        Self {
            state,
            stop_tx,
            join,
        }
    }

    async fn wait_for_cancel(&self, tag: &str, expected_reason: &str) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            if self
                .state
                .cancels_by_tag
                .lock()
                .unwrap()
                .get(tag)
                .is_some_and(|v| v.iter().any(|r| r == expected_reason))
            {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for Cancel({expected_reason}) on {tag}"
            );
            let _ = tokio::time::timeout(
                Duration::from_millis(30),
                self.state.cancel_notify.notified(),
            )
            .await;
        }
    }

    async fn wait_for_submit(&self, tag: &str) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            if self.state.reqs_by_tag.lock().unwrap().contains_key(tag) {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for Submit({tag})"
            );
            let _ = tokio::time::timeout(
                Duration::from_millis(30),
                self.state.submit_notify.notified(),
            )
            .await;
        }
    }

    async fn stop(self) {
        let _ = self.stop_tx.send_replace(true);
        let _ = self.join.await;
    }
}

#[tokio::test]
async fn mixed_slow_fast_sse_json_fairness_cancel_chaos_and_crash_recovery() {
    const STREAM_WINDOW: usize = 2;
    const MAX_IN_FLIGHT: usize = 16;
    const SLOW_TOKENS: usize = 14;

    let sock = TempSocket::new("fairness");
    let worker1 = FairnessWorker::spawn(sock.path(), "fair-w1", SLOW_TOKENS);
    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(10),
        max_backoff: Duration::from_millis(30),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(200),
        initial_conn_gen: 1,
    };
    let manager = WorkerConnectionManager::connect(sock.path(), cfg, Duration::from_secs(2))
        .await
        .expect("initial connect");
    let state = AppState::from_manager(
        Arc::clone(&manager),
        Some(STREAM_WINDOW),
        Some(MAX_IN_FLIGHT),
    );
    let app = build_router(state.clone());

    // === Wave 1: 3 stalled slow SSE + prefill/decode/JSON cancel chaos + 8 fast SSE/JSON ===
    let mut slow_streams = Vec::new();
    for i in 0..3 {
        let tag = format!("slow_keep_{i}");
        let resp = app
            .clone()
            .oneshot(chat_req(&tag, true, None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        slow_streams.push((tag, resp.into_body().into_data_stream()));
    }

    // 2 prefill-stall SSE clients dropped BEFORE first token.
    for i in 0..2 {
        let tag = format!("prefill_stall_sse_{i}");
        let resp = app
            .clone()
            .oneshot(chat_req(&tag, true, None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        worker1.wait_for_submit(&tag).await;
        drop(resp);
        worker1.wait_for_cancel(&tag, "client_disconnected").await;
    }

    // 2 prefill-stall JSON clients whose HTTP handler futures are aborted mid-flight.
    for i in 0..2 {
        let tag = format!("prefill_stall_json_{i}");
        let app_c = app.clone();
        let tag_c = tag.clone();
        let handle = tokio::spawn(async move {
            let _ = app_c.oneshot(chat_req(&tag_c, false, None)).await;
        });
        worker1.wait_for_submit(&tag).await;
        handle.abort();
        let _ = handle.await;
        worker1.wait_for_cancel(&tag, "client_disconnected").await;
    }

    // 2 decode-stall SSE clients dropped AFTER backpressure pause and reading 1 frame.
    for i in 0..2 {
        let tag = format!("slow_drop_decode_{i}");
        let resp = app
            .clone()
            .oneshot(chat_req(&tag, true, None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut ds = resp.into_body().into_data_stream();
        tokio::time::sleep(Duration::from_millis(40)).await;
        let _ = tokio::time::timeout(Duration::from_secs(1), ds.next())
            .await
            .expect("first frame")
            .unwrap()
            .unwrap();
        drop(ds);
        worker1.wait_for_cancel(&tag, "client_disconnected").await;
    }

    // Allow the 3 kept slow SSE streams to saturate bounded SSE buffer + ACK window (`<= 2*W`).
    tokio::time::sleep(Duration::from_millis(90)).await;
    let mut paused_counts = Vec::new();
    for (tag, _) in &slow_streams {
        let req_st = worker1
            .state
            .reqs_by_tag
            .lock()
            .unwrap()
            .get(tag)
            .cloned()
            .expect("slow req registered");
        let sent = req_st.sent.load(Ordering::Acquire);
        assert!(
            (STREAM_WINDOW..=STREAM_WINDOW * 2).contains(&sent),
            "{tag}: expected paused sent in [{STREAM_WINDOW}, {}], got {sent}",
            STREAM_WINDOW * 2
        );
        assert!(
            req_st.max_unacked.load(Ordering::Acquire) <= STREAM_WINDOW,
            "{tag}: unacked window exceeded"
        );
        paused_counts.push(sent);
    }

    // While all 3 slow SSE clients stay completely stalled, run 4 fast SSE + 4 fast JSON clients!
    let mut fast_tasks = Vec::new();
    for i in 0..8 {
        let app_c = app.clone();
        let is_sse = i % 2 == 1;
        let tag = format!("fast_w1_{i}");
        fast_tasks.push(tokio::spawn(async move {
            let resp = tokio::time::timeout(
                Duration::from_secs(2),
                app_c.oneshot(chat_req(&tag, is_sse, None)),
            )
            .await
            .expect("fast client head-of-line blocked by slow SSE clients!")
            .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = tokio::time::timeout(
                Duration::from_secs(2),
                axum::body::to_bytes(resp.into_body(), 1024 * 64),
            )
            .await
            .expect("fast body blocked by slow SSE clients")
            .unwrap();
            let expected = format!("ok-{tag}");
            if is_sse {
                let parsed = parse_sse_body(std::str::from_utf8(&bytes).unwrap());
                assert_eq!(parsed.content, expected);
                assert!(parsed.saw_done && !parsed.saw_error);
            } else {
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(json["choices"][0]["message"]["content"], expected);
            }
        }));
    }
    for t in fast_tasks {
        t.await.unwrap();
    }

    // Confirm the 3 slow streams stayed paused throughout the entire fast wave.
    for ((tag, _), expected_sent) in slow_streams.iter().zip(paused_counts.iter()) {
        let req_st = worker1
            .state
            .reqs_by_tag
            .lock()
            .unwrap()
            .get(tag)
            .cloned()
            .unwrap();
        assert_eq!(req_st.sent.load(Ordering::Acquire), *expected_sent);
    }

    // Now drain all 3 slow SSE streams concurrently and verify full exact output & window invariant.
    let expected_slow: String = (1..=SLOW_TOKENS).map(|s| format!("s{s}.")).collect();
    let mut drain_tasks = Vec::new();
    for (tag, mut ds) in slow_streams {
        let exp = expected_slow.clone();
        drain_tasks.push(tokio::spawn(async move {
            let mut raw = String::new();
            while let Some(chunk) = tokio::time::timeout(Duration::from_secs(2), ds.next())
                .await
                .expect("slow SSE drain timed out")
            {
                let bytes = chunk.unwrap();
                raw.push_str(std::str::from_utf8(&bytes).unwrap());
                tokio::time::sleep(Duration::from_millis(3)).await;
            }
            let parsed = parse_sse_body(&raw);
            assert_eq!(parsed.content, exp, "slow stream {tag} content mismatch");
            assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
            assert!(parsed.saw_done && !parsed.saw_error);
            tag
        }));
    }
    for t in drain_tasks {
        let tag = t.await.unwrap();
        let req_st = worker1
            .state
            .reqs_by_tag
            .lock()
            .unwrap()
            .get(&tag)
            .cloned()
            .unwrap();
        assert_eq!(req_st.sent.load(Ordering::Acquire), SLOW_TOKENS);
        assert!(req_st.max_unacked.load(Ordering::Acquire) <= STREAM_WINDOW);
    }

    // Verify exact counter/permit convergence after Wave 1!
    wait_for_zero_active_and_full_permits(&app, &state, MAX_IN_FLIGHT).await;

    // === Wave 2: Mid-stream worker crash with mixed slow SSE + prefill SSE + JSON ===
    let mut crash_sse_streams = Vec::new();
    for tag in [
        "slow_crash_0",
        "slow_crash_1",
        "prefill_stall_crash_0",
        "prefill_stall_crash_1",
    ] {
        let resp = app
            .clone()
            .oneshot(chat_req(tag, true, None))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        worker1.wait_for_submit(tag).await;
        crash_sse_streams.push((tag, resp.into_body().into_data_stream()));
    }
    let mut crash_json_tasks = Vec::new();
    for tag in ["prefill_stall_json_crash_0", "prefill_stall_json_crash_1"] {
        let app_c = app.clone();
        crash_json_tasks.push(tokio::spawn(async move {
            app_c.oneshot(chat_req(tag, false, None)).await.unwrap()
        }));
        worker1.wait_for_submit(tag).await;
    }

    // Let slow crash SSE streams fill their backpressure buffer before crashing worker 1.
    tokio::time::sleep(Duration::from_millis(60)).await;
    worker1.stop().await;

    // Every JSON request must fail cleanly with 502 BAD_GATEWAY.
    for t in crash_json_tasks {
        let resp = tokio::time::timeout(Duration::from_secs(2), t)
            .await
            .expect("JSON request hung on mid-stream worker crash")
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    // Every SSE stream (including previously stalled slow ones) must drain to `event: error`
    // without `[DONE]` once the client reads.
    for (tag, mut ds) in crash_sse_streams {
        let mut raw = String::new();
        while let Some(chunk) = tokio::time::timeout(Duration::from_secs(2), ds.next())
            .await
            .expect("SSE stream hung on mid-stream worker crash")
        {
            raw.push_str(std::str::from_utf8(&chunk.unwrap()).unwrap());
        }
        let parsed = parse_sse_body(&raw);
        assert!(parsed.saw_error, "{tag} missing error event: {raw}");
        assert!(!parsed.saw_done, "{tag} forged [DONE] on crash: {raw}");
    }

    // Restart worker 2, wait for reconnect, verify zero drift + full capacity wave succeeds!
    tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
        .await
        .expect("manager disconnected");
    let worker2 = FairnessWorker::spawn(sock.path(), "fair-w2", SLOW_TOKENS);
    let gen2 = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
        .await
        .expect("reconnect timed out")
        .expect("reconnected");
    assert_eq!(gen2, 2);

    wait_for_zero_active_and_full_permits(&app, &state, MAX_IN_FLIGHT).await;

    // Prove full admission capacity (16 concurrent requests, zero spurious 429s).
    let mut cap_tasks = Vec::new();
    for i in 0..MAX_IN_FLIGHT {
        let app_c = app.clone();
        let is_sse = i % 2 == 1;
        let tag = format!("fast_cap_{i}");
        cap_tasks.push(tokio::spawn(async move {
            let resp = app_c
                .oneshot(chat_req(&tag, is_sse, None))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let _ = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                .await
                .unwrap();
        }));
    }
    for t in cap_tasks {
        t.await.unwrap();
    }
    wait_for_zero_active_and_full_permits(&app, &state, MAX_IN_FLIGHT).await;

    manager.shutdown();
    worker2.stop().await;
}

// ============================================================================
// 4. High-Concurrency Multi-Wave Stability (Text Mode + Rust Tokenizer Mode)
// ============================================================================

#[derive(Default)]
struct MultiWaveWorkerLog {
    stop_cancels: AtomicUsize,
    disconnect_cancels: AtomicUsize,
}

async fn spawn_multi_wave_worker(
    tokenizer: Option<Arc<TokenizerEngine>>,
) -> (UnixStream, Arc<MultiWaveWorkerLog>, watch::Sender<bool>) {
    let (client_sock, sock) = UnixStream::pair().unwrap();
    let (mut reader, writer) = sock.into_split();
    let writer = Arc::new(tokio::sync::Mutex::new(writer));
    let log = Arc::new(MultiWaveWorkerLog::default());
    let log_bg = Arc::clone(&log);
    let (stop_tx, mut stop_rx) = watch::channel(false);

    tokio::spawn(async move {
        let mut decoder = FrameDecoder::new();
        let mut buf = [0u8; 8192];
        let mut conn_gen = 0u64;
        let cancelled_map: Arc<Mutex<HashMap<String, watch::Sender<bool>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let mut tasks = Vec::new();

        loop {
            let n = tokio::select! {
                biased;
                _ = wait_true(&mut stop_rx) => break,
                res = reader.read(&mut buf) => match res {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                },
            };
            decoder.push(&buf[..n]);
            while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                match msg {
                    GatewayToWorker::Hello { conn_gen: cg, .. } => {
                        conn_gen = cg;
                        let _ = writer
                            .lock()
                            .await
                            .write_all(&ready_bytes("multi-wave-worker"))
                            .await;
                    }
                    GatewayToWorker::GetStats {} => {
                        let _ = writer.lock().await.write_all(&stats_bytes()).await;
                    }
                    GatewayToWorker::Cancel {
                        request_id, reason, ..
                    } => {
                        if reason == "stop_sequence" {
                            log_bg.stop_cancels.fetch_add(1, Ordering::Relaxed);
                        } else if reason == "client_disconnected" {
                            log_bg.disconnect_cancels.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(tx) = cancelled_map.lock().unwrap().get(&request_id) {
                            let _ = tx.send_replace(true);
                        }
                    }
                    GatewayToWorker::Submit {
                        request_id,
                        messages,
                        prompt_tokens,
                        ..
                    } => {
                        let (cancel_tx, mut cancel_rx) = watch::channel(false);
                        cancelled_map
                            .lock()
                            .unwrap()
                            .insert(request_id.clone(), cancel_tx);

                        let w = Arc::clone(&writer);
                        let tok_opt = tokenizer.clone();
                        let cg_local = conn_gen;
                        let prompt = messages
                            .as_ref()
                            .and_then(|m| m.last())
                            .map(|m| m.content.clone());

                        tasks.push(tokio::spawn(async move {
                            // Token-ID mode (Rust TokenizerEngine enabled): decode prompt back
                            // from prompt_tokens to route the deterministic test scenario!
                            let content = if let Some(p) = prompt {
                                p
                            } else if let (Some(tok), Some(ids)) = (tok_opt.as_ref(), prompt_tokens)
                            {
                                let mut detok = tok.streaming_detokenizer();
                                let mut rendered = String::new();
                                for id in ids {
                                    rendered.push_str(&detok.add_token(id));
                                }
                                rendered.push_str(&detok.finalize());
                                // Extract `user:<content>\nassistant:` payload.
                                rendered
                                    .strip_prefix("user:")
                                    .and_then(|s| s.strip_suffix("\nassistant:"))
                                    .unwrap_or(&rendered)
                                    .to_string()
                            } else {
                                String::new()
                            };

                            if content.starts_with("err_invalid:") {
                                let err = encode_frame(&WorkerToGateway::Error {
                                    conn_gen: cg_local,
                                    request_id: Some(request_id),
                                    code: "invalid_request".into(),
                                    message: "bad prompt".into(),
                                })
                                .unwrap();
                                let _ = w.lock().await.write_all(&err).await;
                                return;
                            }
                            if content.starts_with("err_capacity:") {
                                let err = encode_frame(&WorkerToGateway::Error {
                                    conn_gen: cg_local,
                                    request_id: Some(request_id),
                                    code: "capacity_exhausted".into(),
                                    message: "kv full".into(),
                                })
                                .unwrap();
                                let _ = w.lock().await.write_all(&err).await;
                                return;
                            }
                            if content.starts_with("err_internal:") {
                                let err = encode_frame(&WorkerToGateway::Error {
                                    conn_gen: cg_local,
                                    request_id: Some(request_id),
                                    code: "internal_error".into(),
                                    message: "metal fault".into(),
                                })
                                .unwrap();
                                let _ = w.lock().await.write_all(&err).await;
                                return;
                            }
                            if content.starts_with("cancel_prefill:") {
                                let _ = wait_true(&mut cancel_rx).await;
                                return;
                            }
                            if content.starts_with("cancel_decode:") {
                                for seq in 1..=20u64 {
                                    if *cancel_rx.borrow() {
                                        return;
                                    }
                                    let tok = encode_frame(&WorkerToGateway::Token {
                                        conn_gen: cg_local,
                                        request_id: request_id.clone(),
                                        seq,
                                        token_id: seq as u32,
                                        text: format!("d{seq}-"),
                                        prompt_tokens: 3,
                                        completion_tokens: seq as usize,
                                    })
                                    .unwrap();
                                    if w.lock().await.write_all(&tok).await.is_err() {
                                        return;
                                    }
                                    tokio::select! {
                                        biased;
                                        _ = wait_true(&mut cancel_rx) => return,
                                        _ = tokio::time::sleep(Duration::from_millis(5)) => {}
                                    }
                                }
                                return;
                            }

                            if let Some(tok_engine) = tok_opt {
                                // Rust ByteLevel detokenizer path: emit byte-level token IDs with empty text!
                                let (full_text, reason) =
                                    if let Some(id) = content.strip_prefix("tok_utf8:") {
                                        (format!("并发验证🚀完成-{id}"), "stop")
                                    } else if let Some(id) = content.strip_prefix("tok_stop:") {
                                        (format!("前缀{id}缓存！尾部"), "stop")
                                    } else if let Some(id) = content.strip_prefix("tok_len:") {
                                        (format!("定长-{id}"), "length")
                                    } else {
                                        (format!("echo-{content}"), "stop")
                                    };
                                let ids = tok_engine.encode(&full_text).unwrap();
                                let count = ids.len();
                                for (idx, token_id) in ids.into_iter().enumerate() {
                                    if *cancel_rx.borrow() {
                                        return;
                                    }
                                    let frame = encode_frame(&WorkerToGateway::Token {
                                        conn_gen: cg_local,
                                        request_id: request_id.clone(),
                                        seq: (idx + 1) as u64,
                                        token_id,
                                        text: String::new(),
                                        prompt_tokens: 5,
                                        completion_tokens: idx + 1,
                                    })
                                    .unwrap();
                                    if w.lock().await.write_all(&frame).await.is_err() {
                                        return;
                                    }
                                }
                                if *cancel_rx.borrow() {
                                    return;
                                }
                                let fin = encode_frame(&WorkerToGateway::Finished {
                                    conn_gen: cg_local,
                                    request_id,
                                    seq: (count + 1) as u64,
                                    finish_reason: reason.into(),
                                    final_text: String::new(),
                                    prompt_tokens: 5,
                                    completion_tokens: count,
                                })
                                .unwrap();
                                let _ = w.lock().await.write_all(&fin).await;
                                return;
                            }

                            // Python text-mode scenarios.
                            let (pieces, finish_reason): (Vec<String>, &str) =
                                if let Some(id) = content.strip_prefix("normal:") {
                                    (
                                        vec!["你好".into(), "🚀-".into(), format!("req-{id}")],
                                        "stop",
                                    )
                                } else if let Some(id) = content.strip_prefix("length:") {
                                    (vec!["L1-".into(), "L2-".into(), id.to_string()], "length")
                                } else if let Some(id) = content.strip_prefix("stop_cross:") {
                                    (
                                        vec![
                                            format!("ok-{id}-"),
                                            "S".into(),
                                            "T".into(),
                                            "O".into(),
                                            "P".into(),
                                            "LEAK".into(),
                                        ],
                                        "stop",
                                    )
                                } else if let Some(id) = content.strip_prefix("stop_overlap:") {
                                    (
                                        vec![
                                            format!("ov-{id}-"),
                                            "结".into(),
                                            "束".into(),
                                            "吧".into(),
                                            "LEAK".into(),
                                        ],
                                        "stop",
                                    )
                                } else {
                                    (vec![format!("default-{content}")], "stop")
                                };

                            let total = pieces.len();
                            for (idx, piece) in pieces.into_iter().enumerate() {
                                if *cancel_rx.borrow() {
                                    return;
                                }
                                let frame = encode_frame(&WorkerToGateway::Token {
                                    conn_gen: cg_local,
                                    request_id: request_id.clone(),
                                    seq: (idx + 1) as u64,
                                    token_id: (idx + 1) as u32,
                                    text: piece,
                                    prompt_tokens: 4,
                                    completion_tokens: idx + 1,
                                })
                                .unwrap();
                                if w.lock().await.write_all(&frame).await.is_err() {
                                    return;
                                }
                            }
                            if *cancel_rx.borrow() {
                                return;
                            }
                            let fin = encode_frame(&WorkerToGateway::Finished {
                                conn_gen: cg_local,
                                request_id,
                                seq: (total + 1) as u64,
                                finish_reason: finish_reason.into(),
                                final_text: String::new(),
                                prompt_tokens: 4,
                                completion_tokens: total,
                            })
                            .unwrap();
                            let _ = w.lock().await.write_all(&fin).await;
                        }));
                    }
                    _ => {}
                }
            }
        }
        for t in tasks {
            t.abort();
        }
    });

    (client_sock, log, stop_tx)
}

#[tokio::test]
async fn high_concurrency_multi_wave_stability_text_and_rust_tokenizer_modes() {
    // === Phase A: Python text-mode fallback across 4 waves (24 + 24 + 24 + 64 = 136 requests) ===
    const MAX_IN_FLIGHT: usize = 32;
    let (sock_a, log_a, stop_a) = spawn_multi_wave_worker(None).await;
    let client_a = WorkerClient::from_stream(sock_a, 1).await.unwrap();
    let state_a = AppState::new(client_a, Some(3), Some(MAX_IN_FLIGHT));
    let app_a = build_router(state_a.clone());

    let wave_sizes = [24usize, 24, 24, 64];
    let mut expected_stop_cancels_min = 0usize;

    for (wave_idx, &wave_size) in wave_sizes.iter().enumerate() {
        let mut handles = Vec::with_capacity(wave_size);
        let allow_429_overload = wave_size > MAX_IN_FLIGHT;

        for i in 0..wave_size {
            let app_c = app_a.clone();
            let id = format!("w{wave_idx}r{i}");
            let scenario = i % 9;
            let is_sse = (i + wave_idx) % 2 == 1;
            if !allow_429_overload && (scenario == 2 || scenario == 3) {
                expected_stop_cancels_min += 1;
            }

            handles.push(tokio::spawn(async move {
                let (prompt, stop) = match scenario {
                    0 => (format!("normal:{id}"), None),
                    1 => (format!("length:{id}"), Some(serde_json::json!(["NEVER"]))),
                    2 => (format!("stop_cross:{id}"), Some(serde_json::json!(["STOP"]))),
                    3 => (
                        format!("stop_overlap:{id}"),
                        Some(serde_json::json!(["结束吧", "结束"])),
                    ),
                    4 => (format!("err_invalid:{id}"), None),
                    5 => (format!("err_capacity:{id}"), None),
                    6 => (format!("err_internal:{id}"), None),
                    7 => (format!("cancel_prefill:{id}"), None),
                    _ => (format!("cancel_decode:{id}"), None),
                };

                // Early client cancel scenarios (SSE drop during prefill/decode, or JSON abort).
                if scenario == 7 || scenario == 8 {
                    if is_sse {
                        let resp = tokio::time::timeout(
                            Duration::from_secs(3),
                            app_c.oneshot(chat_req(&prompt, true, stop)),
                        )
                        .await
                        .expect("cancel SSE timed out")
                        .unwrap();
                        if resp.status() == StatusCode::TOO_MANY_REQUESTS && allow_429_overload {
                            return;
                        }
                        assert_eq!(resp.status(), StatusCode::OK);
                        if scenario == 8 {
                            let mut ds = resp.into_body().into_data_stream();
                            let _ = tokio::time::timeout(Duration::from_secs(2), ds.next()).await;
                            drop(ds);
                        } else {
                            drop(resp);
                        }
                    } else {
                        let fut = app_c.oneshot(chat_req(&prompt, false, stop));
                        let _ = tokio::time::timeout(Duration::from_millis(15), fut).await;
                    }
                    return;
                }

                let resp = tokio::time::timeout(
                    Duration::from_secs(3),
                    app_c.oneshot(chat_req(&prompt, is_sse, stop)),
                )
                .await
                .expect("request timed out")
                .unwrap();

                if allow_429_overload && resp.status() == StatusCode::TOO_MANY_REQUESTS {
                    // Acceptable when 64-req burst exceeds max_in_flight=32.
                    return;
                }

                // Error scenarios for non-streaming JSON.
                if !is_sse && (4..=6).contains(&scenario) {
                    let expected_status = match scenario {
                        4 => StatusCode::BAD_REQUEST,
                        5 => StatusCode::TOO_MANY_REQUESTS,
                        6 => StatusCode::INTERNAL_SERVER_ERROR,
                        _ => unreachable!(),
                    };
                    assert_eq!(
                        resp.status(),
                        expected_status,
                        "wrong JSON error status on {id} scenario={scenario}"
                    );
                    return;
                }

                assert_eq!(
                    resp.status(),
                    StatusCode::OK,
                    "unexpected status {} on {id} scenario={scenario} sse={is_sse}",
                    resp.status()
                );
                let bytes = tokio::time::timeout(
                    Duration::from_secs(3),
                    axum::body::to_bytes(resp.into_body(), 1024 * 64),
                )
                .await
                .expect("body timed out")
                .unwrap();

                if is_sse {
                    let raw = String::from_utf8(bytes.to_vec()).unwrap();
                    let parsed = parse_sse_body(&raw);
                    if (4..=6).contains(&scenario) {
                        assert!(parsed.saw_error, "SSE error scenario missing error: {raw}");
                        assert!(!parsed.saw_done, "SSE error scenario forged [DONE]: {raw}");
                        return;
                    }
                    assert!(parsed.saw_done && !parsed.saw_error, "SSE failed on {id}: {raw}");
                    match scenario {
                        0 => {
                            assert_eq!(parsed.content, format!("你好🚀-req-{id}"));
                            assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
                        }
                        1 => {
                            assert_eq!(parsed.content, format!("L1-L2-{id}"));
                            assert_eq!(parsed.finish_reason.as_deref(), Some("length"));
                        }
                        2 => {
                            assert_eq!(parsed.content, format!("ok-{id}-"));
                            assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
                            assert!(!raw.contains("LEAK"));
                        }
                        3 => {
                            assert_eq!(parsed.content, format!("ov-{id}-"));
                            assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
                            assert!(!raw.contains("LEAK"));
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                    let content = json["choices"][0]["message"]["content"].as_str().unwrap();
                    let reason = json["choices"][0]["finish_reason"].as_str().unwrap();
                    let comp = json["usage"]["completion_tokens"].as_u64().unwrap();
                    match scenario {
                        0 => {
                            assert_eq!(content, format!("你好🚀-req-{id}"));
                            assert_eq!(reason, "stop");
                            assert_eq!(comp, 3);
                        }
                        1 => {
                            assert_eq!(content, format!("L1-L2-{id}"));
                            assert_eq!(reason, "length");
                            assert_eq!(comp, 3);
                        }
                        2 => {
                            assert_eq!(content, format!("ok-{id}-"));
                            assert_eq!(reason, "stop");
                            assert_eq!(comp, 4); // ok-{id}-, S, T, O confirmed; P excluded
                        }
                        3 => {
                            assert_eq!(content, format!("ov-{id}-"));
                            assert_eq!(reason, "stop");
                            assert_eq!(comp, 2); // ov-{id}-, 结 confirmed; 束 excluded
                        }
                        _ => unreachable!(),
                    }
                }
            }));
        }

        for h in handles {
            tokio::time::timeout(Duration::from_secs(5), h)
                .await
                .expect("wave task hung")
                .expect("wave task panicked");
        }

        // Strict zero-drift check after EVERY wave!
        wait_for_zero_active_and_full_permits(&app_a, &state_a, MAX_IN_FLIGHT).await;
    }

    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        log_a.stop_cancels.load(Ordering::Relaxed) >= expected_stop_cancels_min,
        "expected >= {expected_stop_cancels_min} stop_sequence cancels, got {}",
        log_a.stop_cancels.load(Ordering::Relaxed)
    );
    assert!(
        log_a.disconnect_cancels.load(Ordering::Relaxed) > 0,
        "expected client_disconnected cancels to reach worker"
    );
    let _ = stop_a.send_replace(true);

    // === Phase B: Rust ByteLevel TokenizerEngine streaming detokenizer across 2 waves x 32 ===
    let tok = TempByteLevelTokenizer::new();
    let (sock_b, log_b, stop_b) = spawn_multi_wave_worker(Some(Arc::clone(&tok.engine))).await;
    let client_b = WorkerClient::from_stream(sock_b, 1).await.unwrap();
    let state_b = AppState::with_tokenizer(
        client_b,
        Some(Arc::clone(&tok.engine)),
        Some(4),
        Some(MAX_IN_FLIGHT),
    );
    let app_b = build_router(state_b.clone());

    for wave in 0..2usize {
        let mut handles = Vec::with_capacity(32);
        for i in 0..32usize {
            let app_c = app_b.clone();
            let id = format!("b{wave}r{i}");
            let is_sse = (i + wave) % 2 == 1;
            let scenario = i % 4;
            handles.push(tokio::spawn(async move {
                match scenario {
                    0 => {
                        let resp = app_c
                            .oneshot(chat_req(&format!("tok_utf8:{id}"), is_sse, None))
                            .await
                            .unwrap();
                        assert_eq!(resp.status(), StatusCode::OK);
                        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                            .await
                            .unwrap();
                        let expected = format!("并发验证🚀完成-{id}");
                        if is_sse {
                            let parsed = parse_sse_body(std::str::from_utf8(&bytes).unwrap());
                            assert_eq!(parsed.content, expected);
                            assert!(parsed.saw_done && !parsed.saw_error);
                            for c in &parsed.chunks {
                                assert!(!c.contains('\u{FFFD}'), "UTF-8 replacement leak: {c:?}");
                            }
                        } else {
                            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                            assert_eq!(json["choices"][0]["message"]["content"], expected);
                        }
                    }
                    1 => {
                        let resp = app_c
                            .oneshot(chat_req(
                                &format!("tok_stop:{id}"),
                                is_sse,
                                Some(serde_json::json!(["缓存！", "缓存"])),
                            ))
                            .await
                            .unwrap();
                        assert_eq!(resp.status(), StatusCode::OK);
                        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                            .await
                            .unwrap();
                        let expected = format!("前缀{id}");
                        if is_sse {
                            let parsed = parse_sse_body(std::str::from_utf8(&bytes).unwrap());
                            assert_eq!(parsed.content, expected);
                            assert_eq!(parsed.finish_reason.as_deref(), Some("stop"));
                            assert!(parsed.saw_done && !parsed.saw_error);
                            for c in &parsed.chunks {
                                assert!(!c.contains('\u{FFFD}'));
                                assert!(!c.contains('缓'));
                                assert!(!c.contains('存'));
                            }
                        } else {
                            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                            assert_eq!(json["choices"][0]["message"]["content"], expected);
                            assert_eq!(json["choices"][0]["finish_reason"], "stop");
                        }
                    }
                    2 => {
                        let resp = app_c
                            .oneshot(chat_req(&format!("tok_len:{id}"), is_sse, None))
                            .await
                            .unwrap();
                        assert_eq!(resp.status(), StatusCode::OK);
                        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                            .await
                            .unwrap();
                        let expected = format!("定长-{id}");
                        if is_sse {
                            let parsed = parse_sse_body(std::str::from_utf8(&bytes).unwrap());
                            assert_eq!(parsed.content, expected);
                            assert_eq!(parsed.finish_reason.as_deref(), Some("length"));
                            assert!(parsed.saw_done && !parsed.saw_error);
                        } else {
                            let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                            assert_eq!(json["choices"][0]["message"]["content"], expected);
                            assert_eq!(json["choices"][0]["finish_reason"], "length");
                        }
                    }
                    _ => {
                        // Early SSE prefill drop in tokenizer mode.
                        let resp = app_c
                            .oneshot(chat_req(&format!("cancel_prefill:{id}"), true, None))
                            .await
                            .unwrap();
                        assert_eq!(resp.status(), StatusCode::OK);
                        drop(resp);
                    }
                }
            }));
        }
        for h in handles {
            tokio::time::timeout(Duration::from_secs(5), h)
                .await
                .expect("tokenizer wave task hung")
                .expect("tokenizer wave task panicked");
        }
        wait_for_zero_active_and_full_permits(&app_b, &state_b, MAX_IN_FLIGHT).await;
    }

    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(log_b.stop_cancels.load(Ordering::Relaxed) >= 16);
    let _ = stop_b.send_replace(true);
}
