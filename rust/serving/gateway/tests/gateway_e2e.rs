//! End-to-end Rust tests for `kestrel-gateway` over a real Unix domain socket.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use kestrel_gateway::{build_router, worker_client::WorkerClient, AppState};
use kestrel_proto::{
    encode_frame, FrameDecoder, GatewayToWorker, PageStats, WorkerToGateway, PROTOCOL_VERSION,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tower::ServiceExt;

#[derive(Default)]
struct MockWorkerLog {
    cancels: Vec<(String, String)>,
    acks: Vec<(String, u64)>,
}

async fn spawn_mock_worker() -> (UnixStream, Arc<Mutex<MockWorkerLog>>) {
    let (client_sock, mut sock) = UnixStream::pair().unwrap();
    let log = Arc::new(Mutex::new(MockWorkerLog::default()));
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
                            model_name: "qwen3-mock".into(),
                            max_seq_len: 512,
                            max_batch_size: 4,
                            unified_pages: true,
                            prefix_cache_pages: 8,
                        })
                        .unwrap();
                        sock.write_all(&ready).await.unwrap();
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
                                cached_pages: 2,
                                free_pages: 6,
                                in_flight_refs: 0,
                            }),
                        })
                        .unwrap();
                        sock.write_all(&stats).await.unwrap();
                    }
                    GatewayToWorker::Cancel {
                        request_id, reason, ..
                    } => {
                        log_bg.lock().unwrap().cancels.push((request_id, reason));
                    }
                    GatewayToWorker::Ack {
                        request_id,
                        ack_seq,
                        ..
                    } => {
                        log_bg.lock().unwrap().acks.push((request_id, ack_seq));
                    }
                    GatewayToWorker::Submit {
                        request_id,
                        messages,
                        ..
                    } => {
                        let content = messages
                            .as_ref()
                            .and_then(|m| m.last())
                            .map(|m| m.content.as_str())
                            .unwrap_or("");
                        if content == "stop_demo" {
                            // Emit a, S, T, O, P, x then Finished; gateway must stop at P and cancel.
                            let pieces = ["a", "S", "T", "O", "P", "x"];
                            for (idx, piece) in pieces.iter().enumerate() {
                                let tok = encode_frame(&WorkerToGateway::Token {
                                    conn_gen,
                                    request_id: request_id.clone(),
                                    seq: (idx + 1) as u64,
                                    token_id: (idx + 1) as u32,
                                    text: (*piece).to_string(),
                                    prompt_tokens: 4,
                                    completion_tokens: idx + 1,
                                })
                                .unwrap();
                                sock.write_all(&tok).await.unwrap();
                            }
                        } else {
                            // Emit stale conn_gen token first (must be ignored), then "po", "ng".
                            let stale = encode_frame(&WorkerToGateway::Token {
                                conn_gen: conn_gen + 99,
                                request_id: request_id.clone(),
                                seq: 1,
                                token_id: 99,
                                text: "STALE".into(),
                                prompt_tokens: 2,
                                completion_tokens: 1,
                            })
                            .unwrap();
                            sock.write_all(&stale).await.unwrap();

                            for (idx, piece) in ["po", "ng"].iter().enumerate() {
                                let tok = encode_frame(&WorkerToGateway::Token {
                                    conn_gen,
                                    request_id: request_id.clone(),
                                    seq: (idx + 1) as u64,
                                    token_id: (idx + 1) as u32,
                                    text: (*piece).to_string(),
                                    prompt_tokens: 2,
                                    completion_tokens: idx + 1,
                                })
                                .unwrap();
                                sock.write_all(&tok).await.unwrap();
                            }
                            let fin = encode_frame(&WorkerToGateway::Finished {
                                conn_gen,
                                request_id,
                                seq: 3,
                                finish_reason: "stop".into(),
                                final_text: String::new(),
                                prompt_tokens: 2,
                                completion_tokens: 2,
                            })
                            .unwrap();
                            sock.write_all(&fin).await.unwrap();
                        }
                    }
                    GatewayToWorker::Ping { nonce } => {
                        let pong = encode_frame(&WorkerToGateway::Pong { nonce }).unwrap();
                        sock.write_all(&pong).await.unwrap();
                    }
                }
            }
        }
    });

    (client_sock, log)
}

#[tokio::test]
async fn gateway_health_models_metrics_json_sse_stop_and_cancel() {
    let (stream, log) = spawn_mock_worker().await;
    let worker = WorkerClient::from_stream(stream, 1).await.unwrap();
    assert_eq!(worker.info().model_name, "qwen3-mock");
    assert_eq!(worker.ping().await.unwrap(), 1);
    let _ = PROTOCOL_VERSION;

    let app = build_router(AppState::new(worker, Some(2), Some(4)));

    // 1. /health
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["status"], "ok");
    assert_eq!(json["model"], "qwen3-mock");

    // 2. /metrics exposes worker page_stats
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["worker"]["page_stats"]["total_pages"], 8);
    assert_eq!(json["worker"]["page_stats"]["cached_pages"], 2);

    // 3. Non-streaming completion ignores stale conn_gen and returns exact usage.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"ping"}],"max_tokens":16}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "pong");
    assert_eq!(json["usage"]["completion_tokens"], 2);

    // 4. Stop sequence excludes triggering token from usage and sends Cancel.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"stop_demo"}],"stop":["STOP"],"max_tokens":16}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["choices"][0]["message"]["content"], "a");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["usage"]["completion_tokens"], 4);

    // Wait briefly for async Cancel frame to arrive at mock worker.
    tokio::time::sleep(Duration::from_millis(30)).await;
    {
        let guard = log.lock().unwrap();
        assert!(guard
            .cancels
            .iter()
            .any(|(_, reason)| reason == "stop_sequence"));
        assert!(!guard.acks.is_empty());
    }

    // 5. SSE streaming emits chunks and [DONE].
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"ping"}],"stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains("\"content\":\"po\""));
    assert!(text.contains("\"content\":\"ng\""));
    assert!(text.contains("data: [DONE]"));

    // 6. Invalid payload returns 400.
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"messages":[]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn gateway_reports_503_on_worker_disconnect_and_cancels_prefill_sse_drop() {
    let (client_sock, mut server_sock) = UnixStream::pair().unwrap();
    let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<String>();
    let (drop_worker_tx, drop_worker_rx) = tokio::sync::oneshot::channel::<()>();

    tokio::spawn(async move {
        let mut decoder = FrameDecoder::new();
        let mut buf = [0u8; 4096];
        let mut cancel_tx = Some(cancel_tx);
        let mut drop_rx = drop_worker_rx;

        loop {
            tokio::select! {
                _ = &mut drop_rx => break,
                res = server_sock.read(&mut buf) => {
                    let n = match res {
                        Ok(0) | Err(_) => break,
                        Ok(n) => n,
                    };
                    decoder.push(&buf[..n]);
                    while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                        match msg {
                            GatewayToWorker::Hello { protocol_version, .. } => {
                                let ready = encode_frame(&WorkerToGateway::Ready {
                                    protocol_version,
                                    model_name: "qwen3-stall".into(),
                                    max_seq_len: 128,
                                    max_batch_size: 2,
                                    unified_pages: true,
                                    prefix_cache_pages: 0,
                                })
                                .unwrap();
                                server_sock.write_all(&ready).await.unwrap();
                            }
                            GatewayToWorker::Cancel { reason, .. } => {
                                if let Some(tx) = cancel_tx.take() {
                                    let _ = tx.send(reason);
                                }
                            }
                            // Intentionally stall on Submit (simulating long prefill).
                            GatewayToWorker::Submit { .. } => {}
                            _ => {}
                        }
                    }
                }
            }
        }
    });

    let worker = WorkerClient::from_stream(client_sock, 1).await.unwrap();
    let app = build_router(AppState::new(Arc::clone(&worker), Some(2), Some(1)));

    // Open an SSE stream and drop the response body before the first token arrives.
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    r#"{"messages":[{"role":"user","content":"long prefill"}],"stream":true}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    drop(resp);

    // Worker must receive Cancel promptly even though zero tokens were emitted.
    let reason = tokio::time::timeout(Duration::from_secs(2), cancel_rx)
        .await
        .expect("timed out waiting for prefill disconnect cancel")
        .unwrap();
    assert_eq!(reason, "client_disconnected");

    // Simulate worker crash and verify /health flips to 503 Service Unavailable.
    let _ = drop_worker_tx.send(());
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!worker.is_connected());

    let health_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn gateway_metrics_times_out_cleanly_against_wedged_worker_without_leaks() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    let (client_sock, mut server_sock) = UnixStream::pair().unwrap();
    let wedged = Arc::new(AtomicBool::new(true));
    let wedged_bg = Arc::clone(&wedged);
    let stats_seen = Arc::new(AtomicUsize::new(0));
    let stats_seen_bg = Arc::clone(&stats_seen);

    tokio::spawn(async move {
        let mut decoder = FrameDecoder::new();
        let mut buf = [0u8; 4096];
        loop {
            let n = match server_sock.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => n,
            };
            decoder.push(&buf[..n]);
            while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                match msg {
                    GatewayToWorker::Hello {
                        protocol_version, ..
                    } => {
                        let ready = encode_frame(&WorkerToGateway::Ready {
                            protocol_version,
                            model_name: "qwen3-wedged".into(),
                            max_seq_len: 128,
                            max_batch_size: 2,
                            unified_pages: true,
                            prefix_cache_pages: 0,
                        })
                        .unwrap();
                        if server_sock.write_all(&ready).await.is_err() {
                            return;
                        }
                    }
                    GatewayToWorker::GetStats {} => {
                        stats_seen_bg.fetch_add(1, Ordering::SeqCst);
                        // While wedged, accept frames without replying.
                        if wedged_bg.load(Ordering::Acquire) {
                            continue;
                        }
                        let stats = encode_frame(&WorkerToGateway::Stats {
                            queued: 0,
                            prefilling: 0,
                            decoding: 0,
                            page_stats: Some(PageStats {
                                total_pages: 4,
                                active_pages: 0,
                                pending_pages: 0,
                                cached_pages: 0,
                                free_pages: 4,
                                in_flight_refs: 0,
                            }),
                        })
                        .unwrap();
                        if server_sock.write_all(&stats).await.is_err() {
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }
    });

    let worker = WorkerClient::from_stream(client_sock, 1).await.unwrap();
    let state = AppState::new(Arc::clone(&worker), Some(2), Some(4))
        .with_metrics_timeout(Duration::from_millis(120));
    let app = build_router(state.clone());

    // 1. Sequential /metrics calls against a wedged worker return 503 promptly without hanging.
    for _ in 0..3 {
        let started = Instant::now();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let elapsed = started.elapsed();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            elapsed < Duration::from_secs(1),
            "GET /metrics took too long against wedged worker: {elapsed:?}"
        );
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["worker"], serde_json::Value::Null);
        assert_eq!(json["error"]["type"], "worker_timeout");
        assert_eq!(json["connection"]["state"], "connected");
        assert_eq!(json["gateway"]["active_requests"], 0);
    }

    // 2. Concurrent /metrics burst against the wedged worker must all finish promptly and leak zero state.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let app_c = app.clone();
        handles.push(tokio::spawn(async move {
            let started = Instant::now();
            let resp = app_c
                .oneshot(
                    Request::builder()
                        .uri("/metrics")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            (resp.status(), started.elapsed())
        }));
    }
    for h in handles {
        let (status, elapsed) = h.await.unwrap();
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(elapsed < Duration::from_secs(1), "burst elapsed={elapsed:?}");
    }

    // Verify worker actually received the GetStats frames and zero waiters/counters/permits leaked.
    assert!(stats_seen.load(Ordering::SeqCst) >= 11);
    assert_eq!(state.worker.pending_stats_len(), 0);
    assert_eq!(state.counters.active_requests.load(Ordering::Relaxed), 0);
    assert_eq!(state.admission.as_ref().unwrap().available_permits(), 4);

    // 3. Once the worker unwedges, /metrics immediately recovers to 200 OK.
    wedged.store(false, Ordering::Release);
    let resp = app
        .oneshot(
            Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["worker"]["page_stats"]["total_pages"], 4);
    assert_eq!(json["worker"]["page_stats"]["free_pages"], 4);
    assert_eq!(state.worker.pending_stats_len(), 0);
}
