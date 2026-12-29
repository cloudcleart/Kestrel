//! End-to-end Gateway tests covering external Worker disconnect, bounded-backoff
//! auto-reconnect without restarting Gateway, `/health` 503->200 transitions,
//! admission recovery, stale `conn_gen` isolation, cancel races, and concurrency.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use kestrel_gateway::{
    build_router, AppState, ConnectionState, ReconnectConfig, WorkerConnectionManager,
};
use kestrel_proto::{
    encode_frame, FrameDecoder, GatewayToWorker, PageStats, WorkerToGateway, PROTOCOL_VERSION,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::watch;
use tower::ServiceExt;

static GW_SOCK_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempSocket {
    path: PathBuf,
}

impl TempSocket {
    fn new(tag: &str) -> Self {
        let id = GW_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(format!("/tmp/kgw-{tag}-{pid}-{id}.sock"));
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

#[derive(Default, Debug)]
struct GatewayMockLog {
    handshakes: Vec<u64>,
    submits: Vec<(u64, String, String)>,
    cancels: Vec<(u64, String, String)>,
}

struct MockExternalWorker {
    log: Arc<Mutex<GatewayMockLog>>,
    stop_tx: watch::Sender<bool>,
    join: tokio::task::JoinHandle<()>,
}

impl MockExternalWorker {
    async fn stop(self) {
        let _ = self.stop_tx.send_replace(true);
        let _ = self.join.await;
    }
}

fn spawn_external_worker(
    socket_path: &Path,
    model_name: &str,
    inject_stale_gen: Option<u64>,
) -> MockExternalWorker {
    let _ = std::fs::remove_file(socket_path);
    let listener = UnixListener::bind(socket_path).expect("bind external worker socket");
    let log = Arc::new(Mutex::new(GatewayMockLog::default()));
    let log_bg = Arc::clone(&log);
    let (stop_tx, mut stop_rx) = watch::channel(false);
    let model = model_name.to_string();

    let join = tokio::spawn(async move {
        let mut tasks = Vec::new();
        loop {
            let accept_res = tokio::select! {
                biased;
                _ = wait_true(&mut stop_rx) => break,
                res = listener.accept() => res,
            };
            let Ok((sock, _)) = accept_res else {
                break;
            };
            let log_conn = Arc::clone(&log_bg);
            let mut conn_stop = stop_rx.clone();
            let model_conn = model.clone();
            tasks.push(tokio::spawn(async move {
                handle_worker_conn(sock, &model_conn, inject_stale_gen, log_conn, &mut conn_stop)
                    .await;
            }));
        }
        for t in tasks {
            let _ = t.await;
        }
    });

    MockExternalWorker { log, stop_tx, join }
}

async fn handle_worker_conn(
    mut sock: UnixStream,
    model_name: &str,
    inject_stale_gen: Option<u64>,
    log: Arc<Mutex<GatewayMockLog>>,
    stop_rx: &mut watch::Receiver<bool>,
) {
    let mut decoder = FrameDecoder::new();
    let mut buf = [0u8; 4096];
    let mut conn_gen = 0u64;

    loop {
        let n = tokio::select! {
            biased;
            _ = wait_true(stop_rx) => break,
            res = sock.read(&mut buf) => match res {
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
                    log.lock().unwrap().handshakes.push(cg);
                    let ready = encode_frame(&WorkerToGateway::Ready {
                        protocol_version,
                        model_name: model_name.to_string(),
                        max_seq_len: 512,
                        max_batch_size: 8,
                        unified_pages: true,
                        prefix_cache_pages: 4,
                    })
                    .unwrap();
                    if sock.write_all(&ready).await.is_err() {
                        return;
                    }
                }
                GatewayToWorker::GetStats {} => {
                    let stats = encode_frame(&WorkerToGateway::Stats {
                        queued: 0,
                        prefilling: 0,
                        decoding: 0,
                        page_stats: Some(PageStats {
                            total_pages: 8,
                            active_pages: 0,
                            pending_pages: 0,
                            cached_pages: 0,
                            free_pages: 8,
                            in_flight_refs: 0,
                        }),
                    })
                    .unwrap();
                    if sock.write_all(&stats).await.is_err() {
                        return;
                    }
                }
                GatewayToWorker::Ping { nonce } => {
                    let pong = encode_frame(&WorkerToGateway::Pong { nonce }).unwrap();
                    if sock.write_all(&pong).await.is_err() {
                        return;
                    }
                }
                GatewayToWorker::Cancel {
                    conn_gen: cg,
                    request_id,
                    reason,
                } => {
                    log.lock().unwrap().cancels.push((cg, request_id, reason));
                }
                GatewayToWorker::Ack { .. } => {}
                GatewayToWorker::Submit {
                    conn_gen: cg,
                    request_id,
                    messages,
                    ..
                } => {
                    let content = messages
                        .as_ref()
                        .and_then(|m| m.last())
                        .map(|m| m.content.clone())
                        .unwrap_or_default();
                    log.lock()
                        .unwrap()
                        .submits
                        .push((cg, request_id.clone(), content.clone()));

                    if content == "stall_prefill" {
                        continue;
                    }
                    if content == "stall_after_one" {
                        let tok = encode_frame(&WorkerToGateway::Token {
                            conn_gen,
                            request_id,
                            seq: 1,
                            token_id: 1,
                            text: "half-".into(),
                            prompt_tokens: 2,
                            completion_tokens: 1,
                        })
                        .unwrap();
                        if sock.write_all(&tok).await.is_err() {
                            return;
                        }
                        continue;
                    }

                    if let Some(stale_gen) = inject_stale_gen {
                        let stale_frames = [
                            WorkerToGateway::Token {
                                conn_gen: stale_gen,
                                request_id: request_id.clone(),
                                seq: 1,
                                token_id: 99,
                                text: "STALE_POLLUTION".into(),
                                prompt_tokens: 2,
                                completion_tokens: 1,
                            },
                            WorkerToGateway::Finished {
                                conn_gen: stale_gen,
                                request_id: request_id.clone(),
                                seq: 2,
                                finish_reason: "stale".into(),
                                final_text: "STALE_END".into(),
                                prompt_tokens: 2,
                                completion_tokens: 2,
                            },
                            WorkerToGateway::Error {
                                conn_gen: stale_gen,
                                request_id: Some(request_id.clone()),
                                code: "stale_err".into(),
                                message: "should be dropped".into(),
                            },
                        ];
                        for frame in stale_frames {
                            let bytes = encode_frame(&frame).unwrap();
                            if sock.write_all(&bytes).await.is_err() {
                                return;
                            }
                        }
                    }

                    let reply = format!("ok-g{conn_gen}-{content}");
                    let tok = encode_frame(&WorkerToGateway::Token {
                        conn_gen,
                        request_id: request_id.clone(),
                        seq: 1,
                        token_id: 1,
                        text: reply,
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
                    if sock.write_all(&tok).await.is_err() || sock.write_all(&fin).await.is_err() {
                        return;
                    }
                }
            }
        }
    }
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

fn fast_reconnect_config() -> ReconnectConfig {
    ReconnectConfig {
        initial_backoff: Duration::from_millis(15),
        max_backoff: Duration::from_millis(60),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(150),
        initial_conn_gen: 1,
    }
}

fn completion_request(content: &str, stream: bool) -> Request<Body> {
    let payload = serde_json::json!({
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 16,
        "stream": stream,
    });
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap()
}

#[tokio::test]
async fn gateway_recovers_across_worker_restart_without_restarting_gateway() {
    let sock = TempSocket::new("restart");
    let worker1 = spawn_external_worker(sock.path(), "qwen3-w1", None);

    let manager = WorkerConnectionManager::connect(
        sock.path(),
        fast_reconnect_config(),
        Duration::from_secs(2),
    )
    .await
    .expect("initial gateway connect");
    let state = AppState::from_manager(Arc::clone(&manager), Some(2), Some(6));
    let app = build_router(state.clone());

    // 1. Initial /health is 200 OK and JSON request works on conn_gen = 1.
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["model"], "qwen3-w1");

    let resp = app
        .clone()
        .oneshot(completion_request("first", false))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "ok-g1-first");

    // 2. Launch concurrent in-flight JSON + SSE requests that stall on worker 1.
    let app_json_inflight = app.clone();
    let json_inflight = tokio::spawn(async move {
        app_json_inflight
            .oneshot(completion_request("stall_after_one", false))
            .await
            .unwrap()
    });
    let app_sse_inflight = app.clone();
    let sse_resp = app_sse_inflight
        .oneshot(completion_request("stall_after_one", true))
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_body_task = tokio::spawn(async move {
        let bytes = axum::body::to_bytes(sse_resp.into_body(), 1024 * 64)
            .await
            .unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    });

    // Wait until both stalled requests reach worker 1.
    let wait_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while worker1.log.lock().unwrap().submits.len() < 3 {
        assert!(
            tokio::time::Instant::now() < wait_deadline,
            "timed out waiting for in-flight submits to reach worker 1"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // 3. Kill external worker 1 without touching Gateway.
    worker1.stop().await;

    // Both in-flight requests must terminate cleanly with errors (no forged [DONE]).
    let json_err_resp = tokio::time::timeout(Duration::from_secs(2), json_inflight)
        .await
        .expect("in-flight JSON request hung on worker disconnect")
        .unwrap();
    assert_eq!(json_err_resp.status(), StatusCode::BAD_GATEWAY);

    let sse_text = tokio::time::timeout(Duration::from_secs(2), sse_body_task)
        .await
        .expect("in-flight SSE stream hung on worker disconnect")
        .unwrap();
    assert!(
        sse_text.contains("event: error") && sse_text.contains("worker_disconnected"),
        "expected SSE error event on disconnect, got: {sse_text}"
    );
    assert!(
        !sse_text.contains("data: [DONE]"),
        "disconnected SSE must never emit [DONE]: {sse_text}"
    );

    // 4. While worker is down: /health returns 503 and new requests are rejected with 503.
    tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
        .await
        .expect("manager disconnected");
    let health_down = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health_down.status(), StatusCode::SERVICE_UNAVAILABLE);

    let rejected = app
        .clone()
        .oneshot(completion_request("during_outage", false))
        .await
        .unwrap();
    assert_eq!(rejected.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(state.counters.active_requests.load(Ordering::Relaxed), 0);

    // 5. Restart external worker 2 on the same socket path — Gateway stays running!
    let worker2 = spawn_external_worker(sock.path(), "qwen3-w2", None);
    let new_gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
        .await
        .expect("gateway did not auto-reconnect")
        .expect("reconnected");
    assert_eq!(new_gen, 2);

    // /health flips back to 200 OK with refreshed model info.
    let health_up = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health_up.status(), StatusCode::OK);
    let body = axum::body::to_bytes(health_up.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["model"], "qwen3-w2");

    // Worker 2 must NOT have received any auto-replayed requests from gen 1.
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        worker2.log.lock().unwrap().submits.is_empty(),
        "gateway must not replay gen-1 requests after reconnect"
    );

    // 6. Run 6 concurrent JSON + SSE requests on the recovered connection (full admission capacity).
    let mut tasks = Vec::new();
    for i in 0..6 {
        let app_c = app.clone();
        let is_stream = i % 2 == 1;
        tasks.push(tokio::spawn(async move {
            let prompt = format!("req-{i}");
            let resp = app_c
                .oneshot(completion_request(&prompt, is_stream))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                .await
                .unwrap();
            if is_stream {
                let text = String::from_utf8(bytes.to_vec()).unwrap();
                assert!(text.contains(&format!("ok-g2-{prompt}")));
                assert!(text.contains("data: [DONE]"));
            } else {
                let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(
                    json["choices"][0]["message"]["content"],
                    format!("ok-g2-{prompt}")
                );
            }
        }));
    }
    for task in tasks {
        tokio::time::timeout(Duration::from_secs(3), task)
            .await
            .expect("post-reconnect request timeout")
            .unwrap();
    }

    // 7. /metrics reports recovered conn_gen=2, reconnect_count=1, active_requests=0.
    let metrics_resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(metrics_resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let metrics: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(metrics["connection"]["state"], "connected");
    assert_eq!(metrics["connection"]["conn_gen"], 2);
    assert_eq!(metrics["connection"]["reconnect_count"], 1);
    assert_eq!(metrics["connection"]["disconnect_count"], 1);
    assert_eq!(metrics["gateway"]["active_requests"], 0);

    manager.shutdown();
    worker2.stop().await;
}

#[tokio::test]
async fn gateway_handshake_failures_keep_503_until_valid_worker_recovers() {
    let sock = TempSocket::new("handshake-503");
    let listener = UnixListener::bind(sock.path()).expect("bind flaky gateway listener");
    let (stop_tx, mut stop_rx) = watch::channel(false);

    // Reject first 2 handshakes (bad version, then immediate close), then accept #3.
    let server = tokio::spawn(async move {
        let mut attempt = 0usize;
        loop {
            let accept_res = tokio::select! {
                biased;
                _ = wait_true(&mut stop_rx) => break,
                res = listener.accept() => res,
            };
            let Ok((mut stream, _)) = accept_res else {
                break;
            };
            attempt += 1;
            if attempt == 1 {
                // Read Hello, reply with mismatched protocol version.
                let mut buf = [0u8; 512];
                let _ = stream.read(&mut buf).await;
                let bad = encode_frame(&WorkerToGateway::Ready {
                    protocol_version: PROTOCOL_VERSION + 1,
                    model_name: "bad".into(),
                    max_seq_len: 128,
                    max_batch_size: 1,
                    unified_pages: false,
                    prefix_cache_pages: 0,
                })
                .unwrap();
                let _ = stream.write_all(&bad).await;
                continue;
            }
            if attempt == 2 {
                // Drop immediately before Ready.
                drop(stream);
                continue;
            }
            // Valid handshake and request serving on attempt 3.
            let log = Arc::new(Mutex::new(GatewayMockLog::default()));
            handle_worker_conn(stream, "qwen3-ready", None, log, &mut stop_rx).await;
            break;
        }
    });

    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(30),
        max_backoff: Duration::from_millis(60),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(120),
        initial_conn_gen: 1,
    };
    let manager = WorkerConnectionManager::start(sock.path(), cfg);
    let app = build_router(AppState::from_manager(Arc::clone(&manager), Some(2), Some(4)));

    // Immediately while handshakes are failing, /health and /v1/chat/completions return 503.
    let health = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::SERVICE_UNAVAILABLE);

    let comp = app
        .clone()
        .oneshot(completion_request("too-early", false))
        .await
        .unwrap();
    assert_eq!(comp.status(), StatusCode::SERVICE_UNAVAILABLE);

    // Wait for attempt 3 to recover.
    let gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(1))
        .await
        .expect("timed out waiting for handshake recovery")
        .expect("connected");
    assert_eq!(gen, 3);
    assert_eq!(manager.state(), ConnectionState::Connected);

    let health_ok = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health_ok.status(), StatusCode::OK);

    let comp_ok = app
        .clone()
        .oneshot(completion_request("recovered", false))
        .await
        .unwrap();
    assert_eq!(comp_ok.status(), StatusCode::OK);
    let body = axum::body::to_bytes(comp_ok.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "ok-g3-recovered");

    manager.shutdown();
    let _ = stop_tx.send_replace(true);
    let _ = server.await;
}

#[tokio::test]
async fn gateway_cancel_race_and_stale_conn_gen_isolation_end_to_end() {
    let sock = TempSocket::new("gw-stale");
    let worker1 = spawn_external_worker(sock.path(), "qwen3-g1", None);
    let manager = WorkerConnectionManager::connect(
        sock.path(),
        fast_reconnect_config(),
        Duration::from_secs(2),
    )
    .await
    .expect("connect gen 1");
    let app = build_router(AppState::from_manager(Arc::clone(&manager), Some(2), Some(4)));

    // Start a stalled SSE stream on gen 1 and hold onto its Response across disconnect & reconnect.
    let stale_sse_resp = app
        .clone()
        .oneshot(completion_request("stall_prefill", true))
        .await
        .unwrap();
    assert_eq!(stale_sse_resp.status(), StatusCode::OK);

    // Wait for Submit to arrive on worker 1, then stop worker 1.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while worker1.log.lock().unwrap().submits.is_empty() {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    worker1.stop().await;
    tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
        .await
        .expect("disconnected");

    // Start worker 2 which injects stale conn_gen=1 frames before valid conn_gen=2 frames.
    let worker2 = spawn_external_worker(sock.path(), "qwen3-g2", Some(1));
    let gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
        .await
        .expect("reconnected gen 2")
        .expect("connected gen 2");
    assert_eq!(gen, 2);

    // Drop the old gen-1 SSE response body AFTER reconnect; worker 2 must NOT get a stale Cancel.
    drop(stale_sse_resp);
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        worker2.log.lock().unwrap().cancels.is_empty(),
        "dropping old gen-1 SSE stream after reconnect must not send Cancel to gen-2 worker"
    );

    // New JSON and SSE requests on gen 2 must ignore all injected gen-1 stale frames.
    let json_resp = app
        .clone()
        .oneshot(completion_request("clean", false))
        .await
        .unwrap();
    assert_eq!(json_resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(json_resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "ok-g2-clean");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");

    let sse_resp = app
        .clone()
        .oneshot(completion_request("clean-sse", true))
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_bytes = axum::body::to_bytes(sse_resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let sse_text = String::from_utf8(sse_bytes.to_vec()).unwrap();
    assert!(sse_text.contains("ok-g2-clean-sse"));
    assert!(sse_text.contains("data: [DONE]"));
    assert!(!sse_text.contains("STALE_POLLUTION"));
    assert!(!sse_text.contains("event: error"));

    assert_eq!(manager.snapshot().stale_messages_dropped, 6);

    manager.shutdown();
    worker2.stop().await;
}
