//! Fault-injection and concurrency stability tests for `kestrel-serving`
//! (`WorkerClient` and `WorkerConnectionManager`).
//!
//! Covers:
//! - Wire framing & protocol fault matrix (truncated header/payload, zero-length,
//!   oversized, invalid UTF-8, malformed JSON, sticky `Ready` + malformed frame,
//!   unexpected EOF, byte-by-byte fragmentation, sticky multi-frame writes,
//!   stale `conn_gen`, and unknown `request_id` isolation).
//! - Regression test for writer-task shutdown when a stalled peer triggers
//!   disconnect while `writer.write_all` is backpressured.
//! - Rapid worker crash / Unix socket unlink-rebind storm with concurrent
//!   `submit`, `ping`, `get_stats`, and `cancel_now` traffic.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kestrel_proto::{
    encode_frame, FrameDecoder, GatewayToWorker, PageStats, WorkerToGateway, MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
};
use kestrel_serving::worker_client::{RequestEvent, WorkerClient, WorkerError};
use kestrel_serving::{ConnectionState, ReconnectConfig, WorkerConnectionManager};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{watch, Notify};

static FI_SOCK_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempSocket {
    path: PathBuf,
}

impl TempSocket {
    fn new(tag: &str) -> Self {
        let id = FI_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = PathBuf::from(format!("/tmp/ks-fi-{tag}-{pid}-{id}.sock"));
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
        max_batch_size: 8,
        unified_pages: true,
        prefix_cache_pages: 4,
    })
    .unwrap()
}

fn sample_submit(request_id: &str, prompt: &str) -> GatewayToWorker {
    GatewayToWorker::Submit {
        conn_gen: 0,
        request_id: request_id.to_string(),
        messages: None,
        prompt: Some(prompt.to_string()),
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

async fn read_hello(stream: &mut UnixStream) -> Option<u64> {
    let mut decoder = FrameDecoder::new();
    let mut buf = [0u8; 1024];
    loop {
        let n = stream.read(&mut buf).await.ok()?;
        if n == 0 {
            return None;
        }
        decoder.push(&buf[..n]);
        if let Ok(Some(GatewayToWorker::Hello { conn_gen, .. })) =
            decoder.next_frame::<GatewayToWorker>()
        {
            return Some(conn_gen);
        }
    }
}

async fn read_one_gateway_frame(
    stream: &mut UnixStream,
    decoder: &mut FrameDecoder,
) -> Option<GatewayToWorker> {
    let mut buf = [0u8; 4096];
    loop {
        if let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
            return Some(msg);
        }
        let n = stream.read(&mut buf).await.ok()?;
        if n == 0 {
            return None;
        }
        decoder.push(&buf[..n]);
    }
}

#[derive(Debug, Clone, Copy)]
enum HandshakeFault {
    TruncatedHeaderEof,
    TruncatedPayloadEof,
    ZeroLengthPrefix,
    OversizedPrefix,
    InvalidUtf8,
    MalformedJson,
    UnknownMessageType,
}

#[derive(Debug, Clone, Copy)]
enum StreamFault {
    StickyReadyThenMalformed,
    TruncatedHeaderMidStream,
    TruncatedPayloadMidStream,
    ZeroLengthMidStream,
    OversizedU32MaxMidStream,
    InvalidUtf8MidStream,
    MalformedJsonMidStream,
    UnexpectedEofAfterFirstToken,
}

#[tokio::test]
async fn wire_framing_and_protocol_fault_matrix_triggers_bounded_reconnect_and_recovers() {
    let sock = TempSocket::new("wire-matrix");
    let listener = UnixListener::bind(sock.path()).expect("bind fault listener");
    let (stop_tx, mut stop_rx) = watch::channel(false);
    let seen_gens = Arc::new(Mutex::new(Vec::<u64>::new()));
    let seen_gens_bg = Arc::clone(&seen_gens);

    let handshake_faults = [
        HandshakeFault::TruncatedHeaderEof,
        HandshakeFault::TruncatedPayloadEof,
        HandshakeFault::ZeroLengthPrefix,
        HandshakeFault::OversizedPrefix,
        HandshakeFault::InvalidUtf8,
        HandshakeFault::MalformedJson,
        HandshakeFault::UnknownMessageType,
    ];
    let stream_faults = [
        StreamFault::StickyReadyThenMalformed,
        StreamFault::TruncatedHeaderMidStream,
        StreamFault::TruncatedPayloadMidStream,
        StreamFault::ZeroLengthMidStream,
        StreamFault::OversizedU32MaxMidStream,
        StreamFault::InvalidUtf8MidStream,
        StreamFault::MalformedJsonMidStream,
        StreamFault::UnexpectedEofAfterFirstToken,
    ];

    let total_handshake_faults = handshake_faults.len();
    let total_stream_faults = stream_faults.len();
    let healthy_expected_gen = (total_handshake_faults + total_stream_faults + 1) as u64;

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
            let Some(conn_gen) = read_hello(&mut stream).await else {
                continue;
            };
            seen_gens_bg.lock().unwrap().push(conn_gen);

            if attempt < handshake_faults.len() {
                let fault = handshake_faults[attempt];
                attempt += 1;
                match fault {
                    HandshakeFault::TruncatedHeaderEof => {
                        let _ = stream.write_all(&[0u8, 0u8]).await;
                    }
                    HandshakeFault::TruncatedPayloadEof => {
                        let mut bytes = Vec::new();
                        bytes.extend_from_slice(&100u32.to_be_bytes());
                        bytes.extend_from_slice(br#"{"type":"ready""#);
                        let _ = stream.write_all(&bytes).await;
                    }
                    HandshakeFault::ZeroLengthPrefix => {
                        let _ = stream.write_all(&0u32.to_be_bytes()).await;
                    }
                    HandshakeFault::OversizedPrefix => {
                        let _ = stream
                            .write_all(&((MAX_FRAME_BYTES + 1) as u32).to_be_bytes())
                            .await;
                    }
                    HandshakeFault::InvalidUtf8 => {
                        let _ = stream.write_all(&raw_frame(&[0xff, 0xfe, 0xfd, 0x80])).await;
                    }
                    HandshakeFault::MalformedJson => {
                        let _ = stream.write_all(&raw_frame(b"{not-valid-json")).await;
                    }
                    HandshakeFault::UnknownMessageType => {
                        let _ = stream
                            .write_all(&raw_frame(br#"{"type":"mystery","foo":1}"#))
                            .await;
                    }
                }
                drop(stream);
                continue;
            }

            let stream_idx = attempt - handshake_faults.len();
            if stream_idx < stream_faults.len() {
                let fault = stream_faults[stream_idx];
                attempt += 1;

                if matches!(fault, StreamFault::StickyReadyThenMalformed) {
                    // Glue valid Ready + malformed JSON in one single write to exercise
                    // leftover bytes carried from handshake FrameDecoder into reader task.
                    let mut combined = ready_bytes("fault-sticky-ready");
                    combined.extend_from_slice(&raw_frame(b"{broken-sticky-payload"));
                    let _ = stream.write_all(&combined).await;
                    // Keep socket open briefly so disconnect MUST come from protocol_error, not EOF.
                    tokio::time::sleep(Duration::from_millis(40)).await;
                    drop(stream);
                    continue;
                }

                let ready = ready_bytes(&format!("fault-stream-{stream_idx}"));
                if stream.write_all(&ready).await.is_err() {
                    continue;
                }

                // Wait for the test harness to submit a probe request before injecting mid-stream fault.
                let mut decoder = FrameDecoder::new();
                let req_id = match tokio::time::timeout(
                    Duration::from_secs(2),
                    read_one_gateway_frame(&mut stream, &mut decoder),
                )
                .await
                {
                    Ok(Some(GatewayToWorker::Submit { request_id, .. })) => request_id,
                    _ => continue,
                };

                match fault {
                    StreamFault::StickyReadyThenMalformed => unreachable!(),
                    StreamFault::TruncatedHeaderMidStream => {
                        let _ = stream.write_all(&[0u8, 0u8, 0u8]).await;
                    }
                    StreamFault::TruncatedPayloadMidStream => {
                        let mut bytes = Vec::new();
                        bytes.extend_from_slice(&64u32.to_be_bytes());
                        bytes.extend_from_slice(b"{\"type\":\"token\"");
                        let _ = stream.write_all(&bytes).await;
                    }
                    StreamFault::ZeroLengthMidStream => {
                        let _ = stream.write_all(&0u32.to_be_bytes()).await;
                        tokio::time::sleep(Duration::from_millis(30)).await;
                    }
                    StreamFault::OversizedU32MaxMidStream => {
                        let _ = stream.write_all(&u32::MAX.to_be_bytes()).await;
                        tokio::time::sleep(Duration::from_millis(30)).await;
                    }
                    StreamFault::InvalidUtf8MidStream => {
                        let _ = stream
                            .write_all(&raw_frame(&[b'{', 0xff, 0xfe, b'}']))
                            .await;
                        tokio::time::sleep(Duration::from_millis(30)).await;
                    }
                    StreamFault::MalformedJsonMidStream => {
                        let _ = stream
                            .write_all(&raw_frame(br#"{"type":"token","missing_fields":true}"#))
                            .await;
                        tokio::time::sleep(Duration::from_millis(30)).await;
                    }
                    StreamFault::UnexpectedEofAfterFirstToken => {
                        let tok = encode_frame(&WorkerToGateway::Token {
                            conn_gen,
                            request_id: req_id,
                            seq: 1,
                            token_id: 1,
                            text: "partial-before-eof".into(),
                            prompt_tokens: 2,
                            completion_tokens: 1,
                        })
                        .unwrap();
                        let _ = stream.write_all(&tok).await;
                    }
                }
                drop(stream);
                continue;
            }

            // Final healthy generation: byte-by-byte fragmented Ready, sticky multi-frame writes,
            // and interleaved stale-conn_gen + unknown-request_id + connection-level Error frames.
            let ready = ready_bytes("healthy-post-fault");
            for byte in ready.chunks(1) {
                if stream.write_all(byte).await.is_err() {
                    return;
                }
            }

            let mut decoder = FrameDecoder::new();
            let mut buf = [0u8; 4096];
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
                        GatewayToWorker::Ping { nonce } => {
                            // Fragment Pong 1 byte at a time.
                            let pong = encode_frame(&WorkerToGateway::Pong { nonce }).unwrap();
                            for b in pong.chunks(1) {
                                if stream.write_all(b).await.is_err() {
                                    return;
                                }
                            }
                        }
                        GatewayToWorker::GetStats {} => {
                            let stats = encode_frame(&WorkerToGateway::Stats {
                                queued: 0,
                                prefilling: 0,
                                decoding: 0,
                                page_stats: Some(PageStats {
                                    total_pages: 16,
                                    active_pages: 0,
                                    pending_pages: 0,
                                    cached_pages: 0,
                                    free_pages: 16,
                                    in_flight_refs: 0,
                                }),
                            })
                            .unwrap();
                            if stream.write_all(&stats).await.is_err() {
                                return;
                            }
                        }
                        GatewayToWorker::Submit {
                            request_id, prompt, ..
                        } => {
                            let tag = prompt.unwrap_or_default();
                            if tag == "fragmented" {
                                // Interleave stale conn_gen (0, conn_gen-1, conn_gen+99),
                                // unknown request_id, and connection-level Error(None)
                                // around byte-by-byte fragmented valid frames.
                                let noise = [
                                    WorkerToGateway::Token {
                                        conn_gen: 0,
                                        request_id: request_id.clone(),
                                        seq: 1,
                                        token_id: 900,
                                        text: "STALE0".into(),
                                        prompt_tokens: 1,
                                        completion_tokens: 1,
                                    },
                                    WorkerToGateway::Finished {
                                        conn_gen: conn_gen - 1,
                                        request_id: request_id.clone(),
                                        seq: 2,
                                        finish_reason: "stale".into(),
                                        final_text: "STALE_PREV".into(),
                                        prompt_tokens: 1,
                                        completion_tokens: 1,
                                    },
                                    WorkerToGateway::Error {
                                        conn_gen: conn_gen + 99,
                                        request_id: Some(request_id.clone()),
                                        code: "stale_future".into(),
                                        message: "ignored".into(),
                                    },
                                    WorkerToGateway::Token {
                                        conn_gen,
                                        request_id: "unknown-req-id".into(),
                                        seq: 1,
                                        token_id: 901,
                                        text: "UNKNOWN".into(),
                                        prompt_tokens: 1,
                                        completion_tokens: 1,
                                    },
                                    WorkerToGateway::Finished {
                                        conn_gen,
                                        request_id: "unknown-req-id".into(),
                                        seq: 2,
                                        finish_reason: "stop".into(),
                                        final_text: String::new(),
                                        prompt_tokens: 1,
                                        completion_tokens: 1,
                                    },
                                    WorkerToGateway::Error {
                                        conn_gen,
                                        request_id: Some("unknown-req-id".into()),
                                        code: "unknown".into(),
                                        message: "ignored".into(),
                                    },
                                    WorkerToGateway::Error {
                                        conn_gen,
                                        request_id: None,
                                        code: "notice".into(),
                                        message: "conn-level ignored".into(),
                                    },
                                ];
                                for frame in noise {
                                    let wire = encode_frame(&frame).unwrap();
                                    if stream.write_all(&wire).await.is_err() {
                                        return;
                                    }
                                }
                                let good = [
                                    WorkerToGateway::Token {
                                        conn_gen,
                                        request_id: request_id.clone(),
                                        seq: 1,
                                        token_id: 1,
                                        text: "frag-".into(),
                                        prompt_tokens: 3,
                                        completion_tokens: 1,
                                    },
                                    WorkerToGateway::Token {
                                        conn_gen,
                                        request_id: request_id.clone(),
                                        seq: 2,
                                        token_id: 2,
                                        text: "ok".into(),
                                        prompt_tokens: 3,
                                        completion_tokens: 2,
                                    },
                                    WorkerToGateway::Finished {
                                        conn_gen,
                                        request_id,
                                        seq: 3,
                                        finish_reason: "stop".into(),
                                        final_text: String::new(),
                                        prompt_tokens: 3,
                                        completion_tokens: 2,
                                    },
                                ];
                                for frame in good {
                                    let wire = encode_frame(&frame).unwrap();
                                    for b in wire.chunks(1) {
                                        if stream.write_all(b).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                            } else {
                                // Sticky multi-frame single write.
                                let mut sticky = Vec::new();
                                sticky.extend_from_slice(
                                    &encode_frame(&WorkerToGateway::Token {
                                        conn_gen,
                                        request_id: request_id.clone(),
                                        seq: 1,
                                        token_id: 10,
                                        text: "sticky-".into(),
                                        prompt_tokens: 2,
                                        completion_tokens: 1,
                                    })
                                    .unwrap(),
                                );
                                sticky.extend_from_slice(
                                    &encode_frame(&WorkerToGateway::Token {
                                        conn_gen,
                                        request_id: request_id.clone(),
                                        seq: 2,
                                        token_id: 11,
                                        text: "ok".into(),
                                        prompt_tokens: 2,
                                        completion_tokens: 2,
                                    })
                                    .unwrap(),
                                );
                                sticky.extend_from_slice(
                                    &encode_frame(&WorkerToGateway::Finished {
                                        conn_gen,
                                        request_id,
                                        seq: 3,
                                        finish_reason: "stop".into(),
                                        final_text: String::new(),
                                        prompt_tokens: 2,
                                        completion_tokens: 2,
                                    })
                                    .unwrap(),
                                );
                                if stream.write_all(&sticky).await.is_err() {
                                    return;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    });

    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(8),
        max_backoff: Duration::from_millis(25),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(250),
        initial_conn_gen: 1,
    };
    let manager = WorkerConnectionManager::start(sock.path(), cfg);

    // 1. All 7 handshake faults fail without connecting; attempt #8 is StickyReadyThenMalformed,
    // which briefly connects then immediately drops via protocol_error.
    // Drive through each mid-stream fault generation (#9..=#15) by submitting a probe request.
    let first_stream_fault_gen = (total_handshake_faults + 2) as u64;
    for target_gen in first_stream_fault_gen..healthy_expected_gen {
        let gen = tokio::time::timeout(
            Duration::from_secs(4),
            manager.wait_until_connected(target_gen),
        )
        .await
        .expect("timed out waiting for fault-gen connect")
        .expect("manager closed early");
        assert_eq!(gen, target_gen);

        let rid = format!("probe-gen-{gen}");
        let mut stream = manager
            .submit(rid.clone(), sample_submit(&rid, "probe"), 4)
            .expect("submit probe on fault gen");

        // Drain until terminal Error (either protocol_error or worker_disconnected).
        let mut saw_error_code = None;
        for _ in 0..4 {
            let ev = tokio::time::timeout(Duration::from_secs(2), stream.next())
                .await
                .expect("probe stream hung on wire fault");
            match ev {
                Some(RequestEvent::Token { .. }) => continue,
                Some(RequestEvent::Error { code, .. }) => {
                    saw_error_code = Some(code);
                    break;
                }
                other => panic!("unexpected event on fault gen {gen}: {other:?}"),
            }
        }
        let code = saw_error_code.expect("expected terminal Error on wire fault");
        assert!(
            code == "protocol_error" || code == "worker_disconnected",
            "unexpected error code on gen {gen}: {code}"
        );
        tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
            .await
            .expect("manager did not mark bad connection disconnected");
    }

    // 2. Final healthy generation connects with byte-by-byte fragmented Ready.
    let final_gen = tokio::time::timeout(
        Duration::from_secs(4),
        manager.wait_until_connected(healthy_expected_gen),
    )
    .await
    .expect("timed out waiting for healthy post-fault generation")
    .expect("connected healthy");
    assert_eq!(final_gen, healthy_expected_gen);
    assert_eq!(manager.info().unwrap().model_name, "healthy-post-fault");

    // Verify Ping (fragmented Pong) & GetStats succeed on recovered connection.
    assert_eq!(
        tokio::time::timeout(Duration::from_secs(2), manager.ping())
            .await
            .unwrap()
            .unwrap(),
        1
    );
    let stats = tokio::time::timeout(Duration::from_secs(2), manager.get_stats())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stats.page_stats.unwrap().free_pages, 16);

    // Verify fragmented + stale/unknown noise isolation AND sticky multi-frame writes.
    let mut frag_stream = manager
        .submit("req-frag".into(), sample_submit("req-frag", "fragmented"), 4)
        .unwrap();
    let mut frag_text = String::new();
    loop {
        match tokio::time::timeout(Duration::from_secs(2), frag_stream.next())
            .await
            .unwrap()
            .unwrap()
        {
            RequestEvent::Token { text, .. } => frag_text.push_str(&text),
            RequestEvent::Finished { finish_reason, .. } => {
                assert_eq!(finish_reason, "stop");
                break;
            }
            RequestEvent::Error { code, message } => panic!("unexpected error: {code}: {message}"),
        }
    }
    assert_eq!(frag_text, "frag-ok");

    let mut sticky_stream = manager
        .submit("req-sticky".into(), sample_submit("req-sticky", "sticky"), 4)
        .unwrap();
    let mut sticky_text = String::new();
    loop {
        match tokio::time::timeout(Duration::from_secs(2), sticky_stream.next())
            .await
            .unwrap()
            .unwrap()
        {
            RequestEvent::Token { text, .. } => sticky_text.push_str(&text),
            RequestEvent::Finished { finish_reason, .. } => {
                assert_eq!(finish_reason, "stop");
                break;
            }
            RequestEvent::Error { code, message } => panic!("unexpected error: {code}: {message}"),
        }
    }
    assert_eq!(sticky_text, "sticky-ok");

    let snap = manager.snapshot();
    assert_eq!(snap.state, ConnectionState::Connected);
    assert_eq!(snap.conn_gen, healthy_expected_gen);
    assert_eq!(snap.failed_attempts, total_handshake_faults as u64);
    assert_eq!(snap.stale_messages_dropped, 3);

    // Verify strictly monotonic conn_gen across every handshake attempt.
    let gens = seen_gens.lock().unwrap().clone();
    assert_eq!(gens.len(), healthy_expected_gen as usize);
    for (idx, g) in gens.iter().enumerate() {
        assert_eq!(*g, (idx + 1) as u64, "conn_gen must be strictly monotonic");
    }

    manager.shutdown();
    let _ = stop_tx.send_replace(true);
    let _ = server.await;
}

#[tokio::test]
async fn writer_task_exits_promptly_when_stalled_peer_triggers_protocol_error_or_close() {
    let (client_sock, mut server_sock) = UnixStream::pair().unwrap();

    // Perform handshake cleanly on server side, then stop reading from server_sock!
    let handshake_task = tokio::spawn(async move {
        let _ = read_hello(&mut server_sock).await.expect("hello");
        server_sock
            .write_all(&ready_bytes("stalled-peer"))
            .await
            .unwrap();
        server_sock
    });

    let client = WorkerClient::from_stream(client_sock, 1).await.unwrap();
    let mut server_sock = handshake_task.await.unwrap();

    // Flood large Submit frames (64 KiB each) while server is NOT reading so that the
    // UDS kernel send buffer fills and the client writer task blocks in `write_all`.
    let big_prompt = "x".repeat(64 * 1024);
    let mut streams = Vec::new();
    for i in 0..32 {
        let rid = format!("flood-{i}");
        let s = client
            .submit(rid.clone(), sample_submit(&rid, &big_prompt), 4)
            .unwrap();
        streams.push(s);
    }
    tokio::time::sleep(Duration::from_millis(30)).await;

    // Now the stalled peer injects a malformed zero-length frame WITHOUT closing its socket
    // and STILL without reading from its receive buffer.
    server_sock.write_all(&0u32.to_be_bytes()).await.unwrap();

    // Client must disconnect via protocol_error and terminate all in-flight streams.
    tokio::time::timeout(Duration::from_secs(2), client.wait_disconnected())
        .await
        .expect("client failed to disconnect on malformed frame");
    assert!(!client.is_connected());

    for mut s in streams {
        let ev = tokio::time::timeout(Duration::from_secs(2), s.next())
            .await
            .expect("stream hung")
            .expect("expected error event");
        assert!(matches!(
            ev,
            RequestEvent::Error { ref code, .. } if code == "protocol_error"
        ));
    }

    // Because both reader AND writer tasks exited cleanly, the client closed its UnixStream fd.
    // Verify that writing to server_sock now fails with BrokenPipe (peer closed fd), proving
    // the writer task did NOT hang in `write_all` holding the socket fd open.
    let closed_observed = tokio::time::timeout(Duration::from_secs(2), async {
        let probe = [0u8; 4096];
        loop {
            match server_sock.write(&probe).await {
                Ok(_) => tokio::time::sleep(Duration::from_millis(5)).await,
                Err(_) => break true,
            }
        }
    })
    .await
    .expect("writer task leaked and kept UDS fd open after protocol_error disconnect");
    assert!(closed_observed);
}

#[derive(Default)]
struct StormWorkerLog {
    handshakes: Vec<u64>,
    submits: Vec<(u64, String)>,
    cancels: Vec<(u64, String)>,
}

struct StormWorker {
    log: Arc<Mutex<StormWorkerLog>>,
    stop_tx: watch::Sender<bool>,
    join: tokio::task::JoinHandle<()>,
}

impl StormWorker {
    fn spawn(socket_path: &Path, model: &str, slow_reply: bool) -> Self {
        let _ = std::fs::remove_file(socket_path);
        let listener = UnixListener::bind(socket_path).expect("bind storm worker");
        let log = Arc::new(Mutex::new(StormWorkerLog::default()));
        let log_bg = Arc::clone(&log);
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let model = model.to_string();

        let join = tokio::spawn(async move {
            let mut tasks = Vec::new();
            loop {
                let accepted = tokio::select! {
                    biased;
                    _ = wait_true(&mut stop_rx) => break,
                    res = listener.accept() => res,
                };
                let Ok((mut sock, _)) = accepted else {
                    break;
                };
                let log_c = Arc::clone(&log_bg);
                let mut conn_stop = stop_rx.clone();
                let model_c = model.clone();
                tasks.push(tokio::spawn(async move {
                    let mut decoder = FrameDecoder::new();
                    let mut buf = [0u8; 4096];
                    let mut conn_gen = 0u64;
                    loop {
                        let n = tokio::select! {
                            biased;
                            _ = wait_true(&mut conn_stop) => break,
                            res = sock.read(&mut buf) => match res {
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
                                    if sock.write_all(&ready_bytes(&model_c)).await.is_err() {
                                        return;
                                    }
                                }
                                GatewayToWorker::Ping { nonce } => {
                                    let pong =
                                        encode_frame(&WorkerToGateway::Pong { nonce }).unwrap();
                                    if sock.write_all(&pong).await.is_err() {
                                        return;
                                    }
                                }
                                GatewayToWorker::GetStats {} => {
                                    let stats = encode_frame(&WorkerToGateway::Stats {
                                        queued: 0,
                                        prefilling: 0,
                                        decoding: 0,
                                        page_stats: None,
                                    })
                                    .unwrap();
                                    if sock.write_all(&stats).await.is_err() {
                                        return;
                                    }
                                }
                                GatewayToWorker::Cancel {
                                    conn_gen: cg,
                                    request_id,
                                    ..
                                } => {
                                    log_c.lock().unwrap().cancels.push((cg, request_id));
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
                                    let tok = encode_frame(&WorkerToGateway::Token {
                                        conn_gen,
                                        request_id: request_id.clone(),
                                        seq: 1,
                                        token_id: 1,
                                        text: format!("g{conn_gen}"),
                                        prompt_tokens: 2,
                                        completion_tokens: 1,
                                    })
                                    .unwrap();
                                    if sock.write_all(&tok).await.is_err() {
                                        return;
                                    }
                                    if slow_reply {
                                        tokio::select! {
                                            biased;
                                            _ = wait_true(&mut conn_stop) => return,
                                            _ = tokio::time::sleep(Duration::from_millis(20)) => {}
                                        }
                                    }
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
                                    if sock.write_all(&fin).await.is_err() {
                                        return;
                                    }
                                }
                                GatewayToWorker::Ack { .. } => {}
                            }
                        }
                    }
                }));
            }
            for t in tasks {
                let _ = t.await;
            }
        });

        Self { log, stop_tx, join }
    }

    async fn crash(self, socket_path: &Path) -> Arc<Mutex<StormWorkerLog>> {
        let _ = self.stop_tx.send_replace(true);
        let _ = self.join.await;
        let _ = std::fs::remove_file(socket_path);
        self.log
    }
}

#[tokio::test]
async fn worker_disconnect_and_socket_rebind_storm_preserves_monotonic_gen_and_zero_replay() {
    let sock = TempSocket::new("storm");
    let initial_worker = StormWorker::spawn(sock.path(), "storm-0", true);

    let cfg = ReconnectConfig {
        initial_backoff: Duration::from_millis(10),
        max_backoff: Duration::from_millis(30),
        backoff_multiplier: 2.0,
        handshake_timeout: Duration::from_millis(200),
        initial_conn_gen: 1,
    };
    let manager = WorkerConnectionManager::connect(sock.path(), cfg, Duration::from_secs(2))
        .await
        .expect("initial storm connect");
    assert_eq!(manager.conn_gen(), 1);

    let storm_done = Arc::new(AtomicBool::new(false));
    let req_seq = Arc::new(AtomicU64::new(1));
    let mut client_tasks = Vec::new();

    // Launch 8 concurrent load generators submitting requests, pinging, and querying stats
    // continuously throughout the rapid worker crash + socket unlink/rebind storm.
    for worker_idx in 0..8usize {
        let mgr = Arc::clone(&manager);
        let done = Arc::clone(&storm_done);
        let seq = Arc::clone(&req_seq);
        client_tasks.push(tokio::spawn(async move {
            let mut completed = 0usize;
            let mut failed_or_rejected = 0usize;
            while !done.load(Ordering::Acquire) {
                let id = seq.fetch_add(1, Ordering::Relaxed);
                let rid = format!("storm-c{worker_idx}-r{id}");
                if id % 7 == 0 {
                    let _ = tokio::time::timeout(Duration::from_secs(2), mgr.ping())
                        .await
                        .expect("ping hung during storm");
                    continue;
                }
                if id % 11 == 0 {
                    let _ = tokio::time::timeout(Duration::from_secs(2), mgr.get_stats())
                        .await
                        .expect("get_stats hung during storm");
                    continue;
                }
                match mgr.submit(rid.clone(), sample_submit(&rid, "storm"), 4) {
                    Ok(mut stream) => {
                        if id % 5 == 0 {
                            // Exercise early cancel during storm.
                            stream.cancel_now("storm_early_cancel");
                            failed_or_rejected += 1;
                            continue;
                        }
                        loop {
                            let ev = tokio::time::timeout(Duration::from_secs(2), stream.next())
                                .await
                                .expect("in-flight stream hung during storm");
                            match ev {
                                Some(RequestEvent::Token { .. }) => continue,
                                Some(RequestEvent::Finished { .. }) => {
                                    completed += 1;
                                    break;
                                }
                                Some(RequestEvent::Error { .. }) | None => {
                                    failed_or_rejected += 1;
                                    break;
                                }
                            }
                        }
                    }
                    Err(WorkerError::Closed) => {
                        failed_or_rejected += 1;
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    Err(other) => panic!("unexpected submit error: {other}"),
                }
            }
            (completed, failed_or_rejected)
        }));
    }

    // Drive 5 rapid crash -> unlink -> pause -> rebind cycles.
    let mut worker_logs = Vec::new();
    let mut current_worker = initial_worker;
    let mut prev_gen = 1u64;

    for cycle in 1..=5u64 {
        tokio::time::sleep(Duration::from_millis(35)).await;
        let crashed_log = current_worker.crash(sock.path()).await;
        worker_logs.push(crashed_log);

        tokio::time::timeout(Duration::from_secs(2), manager.wait_until_disconnected())
            .await
            .expect("manager did not notice crash");
        assert!(!manager.is_connected());

        // Brief outage window while socket is unlinked.
        tokio::time::sleep(Duration::from_millis(20)).await;

        current_worker = StormWorker::spawn(sock.path(), &format!("storm-{cycle}"), true);
        let next_gen = tokio::time::timeout(
            Duration::from_secs(3),
            manager.wait_until_connected(prev_gen + 1),
        )
        .await
        .expect("manager did not reconnect after rebind")
        .expect("reconnected");
        assert!(
            next_gen > prev_gen,
            "conn_gen must strictly increase: prev={prev_gen}, next={next_gen}"
        );
        prev_gen = next_gen;
    }

    // Stop storm load generators and join all client tasks (verifies zero hangs).
    storm_done.store(true, Ordering::Release);
    let mut total_completed = 0usize;
    let mut total_failed = 0usize;
    for t in client_tasks {
        let (c, f) = tokio::time::timeout(Duration::from_secs(3), t)
            .await
            .expect("client task hung after storm")
            .expect("client task panicked");
        total_completed += c;
        total_failed += f;
    }
    assert!(total_completed > 0, "expected some requests to complete during storm");
    assert!(total_failed > 0, "expected some requests to fail/reject during outages");

    // Verify post-storm recovery: 12 concurrent requests succeed cleanly on settled worker.
    let settled_gen = manager.active_conn_gen().expect("settled connected");
    let mut post_tasks = Vec::new();
    for i in 0..12 {
        let mgr = Arc::clone(&manager);
        post_tasks.push(tokio::spawn(async move {
            let rid = format!("post-storm-{i}");
            let mut s = mgr.submit(rid.clone(), sample_submit(&rid, "ok"), 4).unwrap();
            assert_eq!(s.conn_gen(), settled_gen);
            let tok = tokio::time::timeout(Duration::from_secs(2), s.next())
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(tok, RequestEvent::Token { ref text, .. } if text == &format!("g{settled_gen}")));
            let fin = tokio::time::timeout(Duration::from_secs(2), s.next())
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(fin, RequestEvent::Finished { .. }));
        }));
    }
    for t in post_tasks {
        t.await.unwrap();
    }

    let final_log = current_worker.crash(sock.path()).await;
    worker_logs.push(final_log);
    manager.shutdown();

    // Audit every recorded worker generation log:
    // 1. All handshakes across all workers are strictly increasing.
    // 2. Zero request_id was ever replayed across worker instances or generations.
    let mut all_handshakes = Vec::new();
    let mut seen_request_ids: HashMap<String, usize> = HashMap::new();
    for (worker_idx, log_arc) in worker_logs.iter().enumerate() {
        let guard = log_arc.lock().unwrap();
        assert!(
            !guard.handshakes.is_empty(),
            "worker {worker_idx} should have completed at least one handshake"
        );
        let gen_set: HashSet<u64> = guard.handshakes.iter().copied().collect();
        all_handshakes.extend(guard.handshakes.iter().copied());
        for (cg, rid) in &guard.submits {
            assert!(
                gen_set.contains(cg),
                "worker {worker_idx} saw Submit with mismatched conn_gen={cg} (handshakes={gen_set:?})"
            );
            if let Some(prev_worker) = seen_request_ids.insert(rid.clone(), worker_idx) {
                panic!(
                    "request_id {rid} was auto-replayed across workers ({prev_worker} -> {worker_idx})"
                );
            }
        }
    }
    for pair in all_handshakes.windows(2) {
        assert!(
            pair[1] > pair[0],
            "conn_gen handshakes not strictly monotonic: {all_handshakes:?}"
        );
    }
}

#[tokio::test]
async fn outbound_cancel_coalescing_and_priority_under_burst() {
    let (client_sock, mut server_sock) = UnixStream::pair().unwrap();
    let received_order = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
    let recv_bg = Arc::clone(&received_order);
    let gate = Arc::new(Notify::new());
    let gate_bg = Arc::clone(&gate);

    let server = tokio::spawn(async move {
        let conn_gen = read_hello(&mut server_sock).await.unwrap();
        server_sock
            .write_all(&ready_bytes("prio-worker"))
            .await
            .unwrap();

        let mut decoder = FrameDecoder::new();
        let mut buf = [0u8; 4096];
        // Wait until first Submit ("already-sent") arrives so we know it was flushed.
        loop {
            let n = server_sock.read(&mut buf).await.unwrap();
            if n == 0 {
                return;
            }
            decoder.push(&buf[..n]);
            while let Ok(Some(msg)) = decoder.next_frame::<GatewayToWorker>() {
                match msg {
                    GatewayToWorker::Submit { request_id, .. } => {
                        recv_bg
                            .lock()
                            .unwrap()
                            .push(("submit".into(), request_id.clone()));
                        if request_id == "already-sent" {
                            gate_bg.notify_one();
                        } else {
                            let tok = encode_frame(&WorkerToGateway::Token {
                                conn_gen,
                                request_id: request_id.clone(),
                                seq: 1,
                                token_id: 1,
                                text: "ok".into(),
                                prompt_tokens: 1,
                                completion_tokens: 1,
                            })
                            .unwrap();
                            let fin = encode_frame(&WorkerToGateway::Finished {
                                conn_gen,
                                request_id,
                                seq: 2,
                                finish_reason: "stop".into(),
                                final_text: String::new(),
                                prompt_tokens: 1,
                                completion_tokens: 1,
                            })
                            .unwrap();
                            let _ = server_sock.write_all(&tok).await;
                            let _ = server_sock.write_all(&fin).await;
                        }
                    }
                    GatewayToWorker::Cancel { request_id, .. } => {
                        recv_bg.lock().unwrap().push(("cancel".into(), request_id));
                    }
                    _ => {}
                }
            }
        }
    });

    let client = WorkerClient::from_stream(client_sock, 1).await.unwrap();

    // 1. Submit "already-sent" and wait until worker confirms receipt.
    let mut already_sent = client
        .submit(
            "already-sent".into(),
            sample_submit("already-sent", "hold"),
            4,
        )
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), gate.notified())
        .await
        .expect("already-sent submit reached worker");

    // 2. Burst synchronously on the same task:
    //    - Submit + immediate cancel for "coalesced-req"
    //    - Submit active requests "keep-0..keep-3"
    //    - Cancel "already-sent"
    let mut coalesced = client
        .submit(
            "coalesced-req".into(),
            sample_submit("coalesced-req", "drop"),
            4,
        )
        .unwrap();
    coalesced.cancel_now("immediate_drop");

    let mut active_streams = Vec::new();
    for i in 0..4 {
        let rid = format!("keep-{i}");
        active_streams.push(
            client
                .submit(rid.clone(), sample_submit(&rid, "run"), 4)
                .unwrap(),
        );
    }
    already_sent.cancel_now("priority_cancel");

    // All 4 kept streams must finish cleanly.
    for mut s in active_streams {
        let tok = tokio::time::timeout(Duration::from_secs(2), s.next())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(tok, RequestEvent::Token { ref text, .. } if text == "ok"));
        let fin = tokio::time::timeout(Duration::from_secs(2), s.next())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(fin, RequestEvent::Finished { .. }));
    }

    tokio::time::sleep(Duration::from_millis(25)).await;
    client.close();
    let _ = server.await;

    let log = received_order.lock().unwrap();
    // "already-sent" MUST have received both Submit and Cancel (with Submit before Cancel).
    let pos_submit = log
        .iter()
        .position(|(k, r)| k == "submit" && r == "already-sent")
        .expect("missing submit for already-sent");
    let pos_cancel = log
        .iter()
        .position(|(k, r)| k == "cancel" && r == "already-sent")
        .expect("missing cancel for already-sent");
    assert!(pos_submit < pos_cancel);

    // For "coalesced-req": either coalesced away completely (neither submit nor cancel),
    // OR submit appeared strictly before cancel (never a stray cancel without submit).
    let coal_submit = log
        .iter()
        .position(|(k, r)| k == "submit" && r == "coalesced-req");
    let coal_cancel = log
        .iter()
        .position(|(k, r)| k == "cancel" && r == "coalesced-req");
    match (coal_submit, coal_cancel) {
        (None, None) => {}
        (Some(s), Some(c)) => assert!(s < c),
        other => panic!("invalid submit/cancel ordering for coalesced-req: {other:?}"),
    }
}
