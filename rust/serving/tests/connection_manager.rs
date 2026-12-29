//! Integration tests for `WorkerConnectionManager` lifecycle, bounded exponential
//! backoff reconnect, `conn_gen` stale-message isolation, and cancel races.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kestrel_proto::{
    encode_frame, FrameDecoder, GatewayToWorker, PageStats, WorkerToGateway, PROTOCOL_VERSION,
};
use kestrel_serving::worker_client::{RequestEvent, WorkerError};
use kestrel_serving::{ConnectionState, ReconnectConfig, WorkerConnectionManager};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, oneshot, watch};

static SOCKET_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempSocket {
    path: PathBuf,
}

impl TempSocket {
    fn new(tag: &str) -> Self {
        let id = SOCKET_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(format!("/tmp/ks-{tag}-{pid}-{id}.sock"));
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

#[derive(Debug, Clone)]
enum SubmitBehavior {
    /// Emit two tokens ("ok", "-<conn_gen>") and Finished immediately.
    EchoGen,
    /// Emit one token then stall until connection closes or cancel arrives.
    EmitOneThenStall,
    /// Stall before emitting any tokens.
    StallBeforeFirstToken,
    /// Inject stale Token/Finished/Error frames from `stale_gen` before emitting real response.
    InjectStaleThenEcho { stale_gen: u64 },
}

#[derive(Default, Debug)]
struct MockWorkerLog {
    handshakes: Vec<u64>,
    submits: Vec<(u64, String)>,
    cancels: Vec<(u64, String, String)>,
    acks: Vec<(u64, String, u64)>,
}

struct MockWorkerHandle {
    log: Arc<Mutex<MockWorkerLog>>,
    stop_tx: watch::Sender<bool>,
    join: tokio::task::JoinHandle<()>,
}

impl MockWorkerHandle {
    async fn stop(self) {
        let _ = self.stop_tx.send_replace(true);
        let _ = self.join.await;
    }
}

fn spawn_mock_worker(
    socket_path: &Path,
    model_name: &str,
    behavior: SubmitBehavior,
) -> MockWorkerHandle {
    let _ = std::fs::remove_file(socket_path);
    let listener = UnixListener::bind(socket_path).expect("bind mock worker socket");
    let log = Arc::new(Mutex::new(MockWorkerLog::default()));
    let log_bg = Arc::clone(&log);
    let (stop_tx, mut stop_rx) = watch::channel(false);
    let model_name = model_name.to_string();

    let join = tokio::spawn(async move {
        let mut conn_tasks = Vec::new();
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
            let model = model_name.clone();
            let behavior = behavior.clone();
            conn_tasks.push(tokio::spawn(async move {
                serve_connection(sock, &model, behavior, log_conn, &mut conn_stop).await;
            }));
        }
        for handle in conn_tasks {
            let _ = handle.await;
        }
    });

    MockWorkerHandle { log, stop_tx, join }
}

async fn serve_connection(
    mut sock: UnixStream,
    model_name: &str,
    behavior: SubmitBehavior,
    log: Arc<Mutex<MockWorkerLog>>,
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
                GatewayToWorker::Ping { nonce } => {
                    let pong = encode_frame(&WorkerToGateway::Pong { nonce }).unwrap();
                    if sock.write_all(&pong).await.is_err() {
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
                            cached_pages: 1,
                            free_pages: 7,
                            in_flight_refs: 0,
                        }),
                    })
                    .unwrap();
                    if sock.write_all(&stats).await.is_err() {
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
                GatewayToWorker::Ack {
                    conn_gen: cg,
                    request_id,
                    ack_seq,
                } => {
                    log.lock().unwrap().acks.push((cg, request_id, ack_seq));
                }
                GatewayToWorker::Submit {
                    conn_gen: cg,
                    request_id,
                    ..
                } => {
                    log.lock().unwrap().submits.push((cg, request_id.clone()));
                    match &behavior {
                        SubmitBehavior::EchoGen => {
                            let frames = [
                                WorkerToGateway::Token {
                                    conn_gen,
                                    request_id: request_id.clone(),
                                    seq: 1,
                                    token_id: 1,
                                    text: format!("gen-{conn_gen}"),
                                    prompt_tokens: 2,
                                    completion_tokens: 1,
                                },
                                WorkerToGateway::Finished {
                                    conn_gen,
                                    request_id,
                                    seq: 2,
                                    finish_reason: "stop".into(),
                                    final_text: String::new(),
                                    prompt_tokens: 2,
                                    completion_tokens: 1,
                                },
                            ];
                            for frame in frames {
                                let bytes = encode_frame(&frame).unwrap();
                                if sock.write_all(&bytes).await.is_err() {
                                    return;
                                }
                            }
                        }
                        SubmitBehavior::EmitOneThenStall => {
                            let tok = encode_frame(&WorkerToGateway::Token {
                                conn_gen,
                                request_id,
                                seq: 1,
                                token_id: 10,
                                text: "partial".into(),
                                prompt_tokens: 2,
                                completion_tokens: 1,
                            })
                            .unwrap();
                            if sock.write_all(&tok).await.is_err() {
                                return;
                            }
                        }
                        SubmitBehavior::StallBeforeFirstToken => {}
                        SubmitBehavior::InjectStaleThenEcho { stale_gen } => {
                            let stale_frames = [
                                WorkerToGateway::Token {
                                    conn_gen: *stale_gen,
                                    request_id: request_id.clone(),
                                    seq: 1,
                                    token_id: 999,
                                    text: "STALE_TOK".into(),
                                    prompt_tokens: 2,
                                    completion_tokens: 1,
                                },
                                WorkerToGateway::Finished {
                                    conn_gen: *stale_gen,
                                    request_id: request_id.clone(),
                                    seq: 2,
                                    finish_reason: "stale_finish".into(),
                                    final_text: "STALE_FIN".into(),
                                    prompt_tokens: 2,
                                    completion_tokens: 2,
                                },
                                WorkerToGateway::Error {
                                    conn_gen: *stale_gen,
                                    request_id: Some(request_id.clone()),
                                    code: "stale_error".into(),
                                    message: "must be ignored".into(),
                                },
                                WorkerToGateway::Token {
                                    conn_gen: conn_gen + 42,
                                    request_id: request_id.clone(),
                                    seq: 1,
                                    token_id: 998,
                                    text: "FUTURE_STALE".into(),
                                    prompt_tokens: 2,
                                    completion_tokens: 1,
                                },
                            ];
                            for frame in stale_frames {
                                let bytes = encode_frame(&frame).unwrap();
                                if sock.write_all(&bytes).await.is_err() {
                                    return;
                                }
                            }
                            let good_frames = [
                                WorkerToGateway::Token {
                                    conn_gen,
                                    request_id: request_id.clone(),
                                    seq: 1,
                                    token_id: 7,
                                    text: format!("clean-{conn_gen}"),
                                    prompt_tokens: 2,
                                    completion_tokens: 1,
                                },
                                WorkerToGateway::Finished {
                                    conn_gen,
                                    request_id,
                                    seq: 2,
                                    finish_reason: "stop".into(),
                                    final_text: String::new(),
                                    prompt_tokens: 2,
                                    completion_tokens: 1,
                                },
                            ];
                            for frame in good_frames {
                                let bytes = encode_frame(&frame).unwrap();
                                if sock.write_all(&bytes).await.is_err() {
                                    return;
                                }
                            }
                        }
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

fn sample_submit(request_id: &str) -> GatewayToWorker {
    GatewayToWorker::Submit {
        conn_gen: 0,
        request_id: request_id.to_string(),
        messages: None,
        prompt: Some("hello".into()),
        prompt_tokens: None,
        enable_thinking: false,
        max_tokens: 16,
        temperature: 0.0,
        top_p: None,
        top_k: None,
        stop: Vec::new(),
        stream_window: Some(2),
    }
}

fn fast_config() -> ReconnectConfig {
    ReconnectConfig {
        initial_backoff: Duration::from_millis(15),
        max_backoff: Duration::from_millis(60),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(200),
        initial_conn_gen: 1,
    }
}

#[test]
fn backoff_schedule_is_exponential_and_bounded() {
    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(20),
        max_backoff: Duration::from_millis(75),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_secs(1),
        initial_conn_gen: 1,
    };

    let d0 = cfg.normalized_initial_backoff();
    assert_eq!(d0, Duration::from_millis(20));
    let d1 = cfg.next_backoff(d0);
    assert_eq!(d1, Duration::from_millis(40));
    let d2 = cfg.next_backoff(d1);
    assert_eq!(d2, Duration::from_millis(75));
    let d3 = cfg.next_backoff(d2);
    assert_eq!(d3, Duration::from_millis(75));

    // Guard against non-finite / <1.0 multipliers and initial > max.
    let weird = ReconnectConfig {
        initial_backoff: Duration::from_secs(10),
        max_backoff: Duration::from_millis(50),
        backoff_multiplier: f64::NAN,
        handshake_timeout: Duration::from_secs(1),
        initial_conn_gen: 1,
    };
    assert_eq!(weird.normalized_initial_backoff(), Duration::from_millis(50));
    assert_eq!(
        weird.next_backoff(Duration::from_millis(50)),
        Duration::from_millis(50)
    );
}

#[tokio::test]
async fn worker_disconnect_terminates_inflight_and_rejects_new_requests() {
    let sock = TempSocket::new("disc");
    let worker = spawn_mock_worker(sock.path(), "mock-v1", SubmitBehavior::EmitOneThenStall);
    let manager = WorkerConnectionManager::connect(sock.path(), fast_config(), Duration::from_secs(2))
        .await
        .expect("initial connect");

    assert!(manager.is_connected());
    assert_eq!(manager.conn_gen(), 1);
    assert_eq!(manager.state(), ConnectionState::Connected);

    let mut stream = manager
        .submit("req-inflight".into(), sample_submit("req-inflight"), 4)
        .expect("submit succeeds while connected");
    assert_eq!(stream.conn_gen(), 1);

    // Wait for first token so we know the request is actively in-flight on the worker.
    let first = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("first token timeout")
        .expect("first token event");
    assert!(matches!(first, RequestEvent::Token { ref text, .. } if text == "partial"));

    // Crash the worker and verify in-flight request terminates with disconnect error.
    worker.stop().await;

    let terminal = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .expect("disconnect error timeout")
        .expect("disconnect error event");
    assert!(matches!(
        terminal,
        RequestEvent::Error { ref code, .. } if code == "worker_disconnected"
    ));

    tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
        .await
        .expect("manager transitions to disconnected");
    assert!(!manager.is_connected());
    assert_eq!(manager.active_conn_gen(), None);
    assert_eq!(manager.state(), ConnectionState::Reconnecting);

    // New requests, ping, and stats must be rejected immediately while disconnected.
    assert!(matches!(
        manager.submit("req-rejected".into(), sample_submit("req-rejected"), 4),
        Err(WorkerError::Closed)
    ));
    assert!(matches!(manager.ping().await, Err(WorkerError::Closed)));
    assert!(matches!(
        manager.get_stats().await,
        Err(WorkerError::Closed)
    ));

    manager.shutdown();
    assert_eq!(manager.state(), ConnectionState::Closed);
}

#[tokio::test]
async fn worker_restart_auto_reconnects_increments_conn_gen_and_never_replays() {
    let sock = TempSocket::new("restart");
    let worker1 = spawn_mock_worker(
        sock.path(),
        "mock-gen1",
        SubmitBehavior::StallBeforeFirstToken,
    );
    let manager = WorkerConnectionManager::connect(sock.path(), fast_config(), Duration::from_secs(2))
        .await
        .expect("initial connect");
    assert_eq!(manager.conn_gen(), 1);
    assert_eq!(manager.info().unwrap().model_name, "mock-gen1");

    // Submit an in-flight request on gen 1.
    let mut stalled = manager
        .submit("req-never-replay".into(), sample_submit("req-never-replay"), 4)
        .expect("submit on gen 1");
    // Give writer task a moment to deliver Submit to worker 1.
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert_eq!(worker1.log.lock().unwrap().submits.len(), 1);

    // Stop worker 1 and verify stalled request fails cleanly.
    worker1.stop().await;
    let ev = tokio::time::timeout(Duration::from_secs(2), stalled.next())
        .await
        .expect("disconnect event timeout")
        .expect("disconnect event");
    assert!(matches!(ev, RequestEvent::Error { .. }));
    assert!(!manager.is_connected());

    // Start worker 2 on the same Unix socket path without recreating the manager.
    let worker2 = spawn_mock_worker(sock.path(), "mock-gen2", SubmitBehavior::EchoGen);
    let new_gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
        .await
        .expect("reconnect timeout")
        .expect("reconnected");
    assert_eq!(new_gen, 2);
    assert_eq!(manager.conn_gen(), 2);
    assert_eq!(manager.active_conn_gen(), Some(2));
    assert_eq!(manager.info().unwrap().model_name, "mock-gen2");
    assert_eq!(worker2.log.lock().unwrap().handshakes, vec![2]);

    // Ensure worker 2 NEVER received a replayed Submit from gen 1.
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert!(
        worker2.log.lock().unwrap().submits.is_empty(),
        "prior request must never be auto-replayed across reconnect"
    );

    // New request on gen 2 succeeds and returns gen-2 output.
    let mut fresh = manager
        .submit("req-after-restart".into(), sample_submit("req-after-restart"), 4)
        .expect("submit on gen 2");
    assert_eq!(fresh.conn_gen(), 2);
    let tok = tokio::time::timeout(Duration::from_secs(2), fresh.next())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(tok, RequestEvent::Token { ref text, .. } if text == "gen-2"));
    let fin = tokio::time::timeout(Duration::from_secs(2), fresh.next())
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(fin, RequestEvent::Finished { .. }));

    let snap = manager.snapshot();
    assert_eq!(snap.state, ConnectionState::Connected);
    assert_eq!(snap.conn_gen, 2);
    assert_eq!(snap.reconnect_count, 1);
    assert_eq!(snap.disconnect_count, 1);

    manager.shutdown();
    worker2.stop().await;
}

#[tokio::test]
async fn handshake_failures_trigger_bounded_backoff_then_recover() {
    let sock = TempSocket::new("backoff");
    let listener = UnixListener::bind(sock.path()).expect("bind flaky listener");
    let attempt_times = Arc::new(Mutex::new(Vec::<Instant>::new()));
    let attempt_gens = Arc::new(Mutex::new(Vec::<u64>::new()));
    let times_bg = Arc::clone(&attempt_times);
    let gens_bg = Arc::clone(&attempt_gens);
    let (stop_tx, mut stop_rx) = watch::channel(false);

    // Mock server fails first 4 handshakes (EOF, wrong version, unexpected frame, timeout)
    // and succeeds on attempt #5.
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
            times_bg.lock().unwrap().push(Instant::now());

            // Read Hello frame on all attempts except attempt 1 (immediate EOF).
            if attempt == 1 {
                drop(stream);
                continue;
            }

            let mut decoder = FrameDecoder::new();
            let mut buf = [0u8; 1024];
            let mut got_gen = 0u64;
            while let Ok(n) = stream.read(&mut buf).await {
                if n == 0 {
                    break;
                }
                decoder.push(&buf[..n]);
                if let Ok(Some(GatewayToWorker::Hello { conn_gen, .. })) =
                    decoder.next_frame::<GatewayToWorker>()
                {
                    got_gen = conn_gen;
                    break;
                }
            }
            gens_bg.lock().unwrap().push(got_gen);

            match attempt {
                2 => {
                    // Wrong protocol version.
                    let bad_ready = encode_frame(&WorkerToGateway::Ready {
                        protocol_version: PROTOCOL_VERSION + 99,
                        model_name: "bad-ver".into(),
                        max_seq_len: 128,
                        max_batch_size: 1,
                        unified_pages: false,
                        prefix_cache_pages: 0,
                    })
                    .unwrap();
                    let _ = stream.write_all(&bad_ready).await;
                }
                3 => {
                    // Unexpected handshake frame type.
                    let bad_frame = encode_frame(&WorkerToGateway::Pong { nonce: 1 }).unwrap();
                    let _ = stream.write_all(&bad_frame).await;
                }
                4 => {
                    // Stall past handshake_timeout until the client closes the timed-out socket.
                    let mut drain = [0u8; 64];
                    tokio::select! {
                        _ = wait_true(&mut stop_rx) => break,
                        _ = stream.read(&mut drain) => {}
                    }
                }
                _ => {
                    // Valid handshake on attempt 5!
                    let ok_ready = encode_frame(&WorkerToGateway::Ready {
                        protocol_version: PROTOCOL_VERSION,
                        model_name: "recovered-model".into(),
                        max_seq_len: 256,
                        max_batch_size: 4,
                        unified_pages: true,
                        prefix_cache_pages: 2,
                    })
                    .unwrap();
                    if stream.write_all(&ok_ready).await.is_ok() {
                        // Keep connection open until test stops server.
                        wait_true(&mut stop_rx).await;
                        break;
                    }
                }
            }
        }
    });

    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(25),
        max_backoff: Duration::from_millis(60),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(80),
        initial_conn_gen: 1,
    };
    let started = Instant::now();
    let manager = WorkerConnectionManager::start(sock.path(), cfg);
    assert!(!manager.is_connected());

    // Wait for recovery on attempt 5.
    let gen = tokio::time::timeout(Duration::from_secs(5), manager.wait_until_connected(1))
        .await
        .expect("timed out waiting for backoff recovery")
        .expect("connected after handshake retries");

    // Attempts 1..=5 claimed monotonic conn_gen 1..=5.
    assert_eq!(gen, 5);
    assert_eq!(manager.info().unwrap().model_name, "recovered-model");
    let snap = manager.snapshot();
    assert_eq!(snap.failed_attempts, 4);
    assert_eq!(snap.state, ConnectionState::Connected);

    // Minimum expected wait across 4 failures:
    // fail1(25ms) + fail2(50ms) + fail3(60ms cap) + fail4(80ms timeout + 60ms cap) ~= 275ms,
    // and bounded so total stays well below an unbounded 2^n growth.
    assert!(
        started.elapsed() >= Duration::from_millis(200),
        "expected backoff delays across handshake failures, elapsed={:?}",
        started.elapsed()
    );
    let times = attempt_times.lock().unwrap().clone();
    assert_eq!(times.len(), 5);
    // Gap between attempt 2 and 3 (~50ms) should exceed gap between attempt 1 and 2 (~25ms).
    let gap_1_2 = times[1].duration_since(times[0]);
    let gap_2_3 = times[2].duration_since(times[1]);
    assert!(
        gap_2_3 >= gap_1_2.saturating_sub(Duration::from_millis(5)),
        "expected exponential backoff growth: gap_1_2={gap_1_2:?}, gap_2_3={gap_2_3:?}"
    );
    // Gap between attempt 3 and 4 should be capped around max_backoff (60ms), not 100ms+.
    let gap_3_4 = times[3].duration_since(times[2]);
    assert!(
        gap_3_4 >= Duration::from_millis(45),
        "expected capped backoff >= 45ms, got {gap_3_4:?}"
    );

    manager.shutdown();
    let _ = stop_tx.send_replace(true);
    let _ = server.await;
}

#[tokio::test]
async fn stale_conn_gen_messages_are_isolated_across_generations() {
    let sock = TempSocket::new("stale");
    let worker1 = spawn_mock_worker(sock.path(), "mock-s1", SubmitBehavior::EchoGen);
    let manager = WorkerConnectionManager::connect(sock.path(), fast_config(), Duration::from_secs(2))
        .await
        .expect("connect gen 1");
    assert_eq!(manager.conn_gen(), 1);

    worker1.stop().await;
    tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
        .await
        .expect("disconnected");

    // Worker 2 injects stale conn_gen=1 Token/Finished/Error AND future conn_gen=44 Token
    // for the EXACT same request_id before emitting the real conn_gen=2 response.
    let worker2 = spawn_mock_worker(
        sock.path(),
        "mock-s2",
        SubmitBehavior::InjectStaleThenEcho { stale_gen: 1 },
    );
    let gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
        .await
        .expect("reconnect gen 2")
        .expect("connected gen 2");
    assert_eq!(gen, 2);

    let mut stream = manager
        .submit("same-req-id".into(), sample_submit("same-req-id"), 4)
        .expect("submit on gen 2");
    let ev1 = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(ev1, RequestEvent::Token { ref text, .. } if text == "clean-2"),
        "expected only gen-2 token, got {ev1:?}"
    );
    let ev2 = tokio::time::timeout(Duration::from_secs(2), stream.next())
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(ev2, RequestEvent::Finished { ref finish_reason, .. } if finish_reason == "stop"),
        "expected clean gen-2 Finished, got {ev2:?}"
    );

    // All 4 stale frames (Token, Finished, Error from gen 1 + future gen Token) were dropped.
    assert_eq!(manager.snapshot().stale_messages_dropped, 4);

    manager.shutdown();
    worker2.stop().await;
}

#[tokio::test]
async fn cancel_races_across_disconnect_and_reconnect_do_not_pollute_new_generation() {
    let sock = TempSocket::new("cancel-race");
    let worker1 = spawn_mock_worker(
        sock.path(),
        "mock-c1",
        SubmitBehavior::StallBeforeFirstToken,
    );
    let manager = WorkerConnectionManager::connect(sock.path(), fast_config(), Duration::from_secs(2))
        .await
        .expect("connect gen 1");
    assert_eq!(manager.conn_gen(), 1);

    // Submit two requests on gen 1:
    // - `race-same-id`: stays alive across disconnect & reconnect, then cancelled/dropped LATE.
    // - `race-inline`: cancelled concurrently with worker 1 disconnect.
    let mut old_stream = manager
        .submit("race-same-id".into(), sample_submit("race-same-id"), 4)
        .expect("submit race-same-id on gen 1");
    let mut racing_stream = manager
        .submit("race-inline".into(), sample_submit("race-inline"), 4)
        .expect("submit race-inline on gen 1");

    // Race cancel_now on `race-inline` concurrently with stopping worker 1.
    let stop_fut = worker1.stop();
    let cancel_fut = async move {
        racing_stream.cancel_now("client_disconnected");
        drop(racing_stream);
    };
    tokio::join!(stop_fut, cancel_fut);

    tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
        .await
        .expect("disconnected");

    // Start worker 2 and wait for conn_gen = 2.
    let worker2 = spawn_mock_worker(sock.path(), "mock-c2", SubmitBehavior::EmitOneThenStall);
    let gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
        .await
        .expect("reconnect gen 2")
        .expect("connected gen 2");
    assert_eq!(gen, 2);

    // Submit a brand-new request with the EXACT SAME request_id on gen 2!
    let mut new_stream = manager
        .submit("race-same-id".into(), sample_submit("race-same-id"), 4)
        .expect("submit race-same-id on gen 2");
    assert_eq!(new_stream.conn_gen(), 2);

    // Now fire late ack, cancel, drop on the old gen-1 RequestStream AND try stale send_cancel_for_gen(1).
    old_stream.ack(1);
    old_stream.cancel_now("late_gen1_cancel");
    drop(old_stream);
    assert!(!manager.send_cancel_for_gen(1, "race-same-id", "stale_gen1_cancel"));

    // New gen-2 stream must receive its token untouched, and worker 2 must see ZERO cancels/acks from gen 1.
    let ev = tokio::time::timeout(Duration::from_secs(2), new_stream.next())
        .await
        .expect("gen-2 token timeout")
        .expect("gen-2 token");
    assert!(matches!(ev, RequestEvent::Token { ref text, .. } if text == "partial"));

    tokio::time::sleep(Duration::from_millis(30)).await;
    {
        let guard = worker2.log.lock().unwrap();
        assert!(
            guard.cancels.is_empty(),
            "worker 2 must not receive stale gen-1 cancels: {:?}",
            guard.cancels
        );
        assert!(
            guard.acks.is_empty(),
            "worker 2 must not receive stale gen-1 acks: {:?}",
            guard.acks
        );
    }

    // Explicit cancel with matching gen 2 DOES reach worker 2.
    assert!(manager.send_cancel_for_gen(2, "race-same-id", "explicit_gen2_cancel"));
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(
        worker2.log.lock().unwrap().cancels,
        vec![(2, "race-same-id".into(), "explicit_gen2_cancel".into())]
    );

    drop(new_stream);
    manager.shutdown();
    worker2.stop().await;
}

#[tokio::test]
async fn concurrent_inflight_requests_fail_cleanly_on_disconnect_and_recover_after_reconnect() {
    let sock = TempSocket::new("concurrent");
    let worker1 = spawn_mock_worker(sock.path(), "mock-conc-1", SubmitBehavior::EmitOneThenStall);
    let manager = WorkerConnectionManager::connect(sock.path(), fast_config(), Duration::from_secs(2))
        .await
        .expect("connect gen 1");

    const CONCURRENCY: usize = 8;
    let (ready_tx, mut ready_rx) = mpsc::channel::<usize>(CONCURRENCY);
    let mut handles = Vec::with_capacity(CONCURRENCY);

    for i in 0..CONCURRENCY {
        let mgr = Arc::clone(&manager);
        let ready = ready_tx.clone();
        handles.push(tokio::spawn(async move {
            let rid = format!("conc-g1-{i}");
            let mut stream = mgr
                .submit(rid.clone(), sample_submit(&rid), 4)
                .expect("submit succeeds");
            let first = stream.next().await.expect("first token");
            assert!(matches!(first, RequestEvent::Token { .. }));
            let _ = ready.send(i).await;
            // Now block waiting for disconnect error.
            let terminal = stream.next().await.expect("disconnect error");
            assert!(matches!(
                terminal,
                RequestEvent::Error { ref code, .. } if code == "worker_disconnected"
            ));
        }));
    }
    drop(ready_tx);

    // Wait until all 8 concurrent requests have received their first token and are stalled in-flight.
    for _ in 0..CONCURRENCY {
        tokio::time::timeout(Duration::from_secs(2), ready_rx.recv())
            .await
            .expect("all concurrent requests ready")
            .expect("ready channel open");
    }

    // Kill worker 1 and ensure every single in-flight request terminates promptly.
    worker1.stop().await;
    for handle in handles {
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("in-flight task did not terminate on disconnect")
            .expect("task panicked");
    }

    // Restart worker 2 and verify 8 new concurrent requests succeed on conn_gen = 2.
    let worker2 = spawn_mock_worker(sock.path(), "mock-conc-2", SubmitBehavior::EchoGen);
    let gen = tokio::time::timeout(Duration::from_secs(3), manager.wait_until_connected(2))
        .await
        .expect("reconnect timeout")
        .expect("reconnected");
    assert_eq!(gen, 2);

    let (done_tx, mut done_rx) = oneshot::channel::<()>();
    let _ = done_tx.send(());
    let _ = done_rx.try_recv();

    let mut handles2 = Vec::with_capacity(CONCURRENCY);
    for i in 0..CONCURRENCY {
        let mgr = Arc::clone(&manager);
        handles2.push(tokio::spawn(async move {
            let rid = format!("conc-g2-{i}");
            let mut stream = mgr
                .submit(rid.clone(), sample_submit(&rid), 4)
                .expect("submit on gen 2");
            assert_eq!(stream.conn_gen(), 2);
            let tok = stream.next().await.expect("gen-2 token");
            assert!(matches!(tok, RequestEvent::Token { ref text, .. } if text == "gen-2"));
            let fin = stream.next().await.expect("gen-2 finished");
            assert!(matches!(fin, RequestEvent::Finished { .. }));
        }));
    }

    for handle in handles2 {
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("gen-2 task timeout")
            .expect("gen-2 task panicked");
    }

    assert_eq!(worker2.log.lock().unwrap().submits.len(), CONCURRENCY);
    manager.shutdown();
    worker2.stop().await;
}
