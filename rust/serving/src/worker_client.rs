//! Async Unix domain socket client with cancel-priority framing and per-request demux.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kestrel_proto::{
    encode_frame, FrameDecoder, GatewayToWorker, PageStats, ProtocolError, WorkerToGateway,
    PROTOCOL_VERSION,
};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::sync::{mpsc, oneshot, watch};
use tracing::{debug, warn};

/// Worker capabilities negotiated during `Hello` / `Ready`.
#[derive(Debug, Clone)]
pub struct WorkerInfo {
    pub model_name: String,
    pub max_seq_len: usize,
    pub max_batch_size: usize,
    pub unified_pages: bool,
    pub prefix_cache_pages: usize,
}

/// Snapshot returned by `GetStats`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct WorkerStats {
    pub queued: usize,
    pub prefilling: usize,
    pub decoding: usize,
    pub page_stats: Option<PageStats>,
}

#[derive(Debug, Error)]
pub enum WorkerError {
    #[error("I/O error communicating with worker: {0}")]
    Io(#[from] std::io::Error),
    #[error("protocol error: {0}")]
    Protocol(#[from] ProtocolError),
    #[error("protocol version mismatch: expected {expected}, got {actual}")]
    VersionMismatch { expected: u32, actual: u32 },
    #[error("unexpected handshake message from worker")]
    UnexpectedHandshake,
    #[error("worker connection closed")]
    Closed,
    #[error("worker handshake timed out")]
    HandshakeTimeout,
}

/// Events routed to an active request stream.
#[derive(Debug, Clone)]
pub enum RequestEvent {
    Token {
        seq: u64,
        token_id: u32,
        text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Finished {
        seq: u64,
        finish_reason: String,
        final_text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error {
        code: String,
        message: String,
    },
}

struct DemuxState {
    closed: bool,
    requests: HashMap<String, mpsc::UnboundedSender<RequestEvent>>,
    pending_stats: HashMap<u64, oneshot::Sender<WorkerStats>>,
    pending_pings: HashMap<u64, oneshot::Sender<u64>>,
}

struct PendingStatsGuard {
    demux: Arc<Mutex<DemuxState>>,
    waiter_id: u64,
}

impl Drop for PendingStatsGuard {
    fn drop(&mut self) {
        let mut guard = self.demux.lock().unwrap();
        guard.pending_stats.remove(&self.waiter_id);
    }
}

struct PendingPingGuard {
    demux: Arc<Mutex<DemuxState>>,
    nonce: u64,
}

impl Drop for PendingPingGuard {
    fn drop(&mut self) {
        let mut guard = self.demux.lock().unwrap();
        guard.pending_pings.remove(&self.nonce);
    }
}

struct OutboundFrame {
    kind: OutboundKind,
    bytes: Vec<u8>,
}

enum OutboundKind {
    Submit(String),
    Cancel(String),
    Other,
}

/// Multiplexed async client talking to one Python GPU worker over a Unix socket.
pub struct WorkerClient {
    conn_gen: u64,
    info: WorkerInfo,
    outbound_tx: mpsc::UnboundedSender<OutboundFrame>,
    demux: Arc<Mutex<DemuxState>>,
    connected: Arc<AtomicBool>,
    disconnect_tx: Arc<watch::Sender<bool>>,
    stale_messages_dropped: Arc<AtomicU64>,
    next_nonce: AtomicU64,
}

impl WorkerClient {
    /// Connect to an existing UDS worker, retrying briefly while a spawned worker boots.
    pub async fn connect_with_retry(
        socket_path: &Path,
        conn_gen: u64,
        timeout: Duration,
    ) -> Result<Arc<Self>, WorkerError> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            match UnixStream::connect(socket_path).await {
                Ok(stream) => {
                    let remaining = deadline
                        .saturating_duration_since(tokio::time::Instant::now())
                        .max(Duration::from_millis(100));
                    return Self::from_stream_with_timeout(stream, conn_gen, remaining).await;
                }
                Err(err) => {
                    if tokio::time::Instant::now() >= deadline {
                        return Err(WorkerError::Io(err));
                    }
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
            }
        }
    }

    /// Perform the `Hello` / `Ready` handshake with a default timeout and spawn reader/writer tasks.
    pub async fn from_stream(
        stream: UnixStream,
        conn_gen: u64,
    ) -> Result<Arc<Self>, WorkerError> {
        Self::from_stream_with_timeout(stream, conn_gen, Duration::from_secs(30)).await
    }

    /// Perform the `Hello` / `Ready` handshake within `handshake_timeout` and spawn I/O tasks.
    pub async fn from_stream_with_timeout(
        mut stream: UnixStream,
        conn_gen: u64,
        handshake_timeout: Duration,
    ) -> Result<Arc<Self>, WorkerError> {
        let hello = encode_frame(&GatewayToWorker::Hello {
            protocol_version: PROTOCOL_VERSION,
            conn_gen,
        })?;
        let mut decoder = FrameDecoder::new();
        let info = tokio::time::timeout(handshake_timeout, async {
            stream.write_all(&hello).await?;
            stream.flush().await?;

            let mut buf = [0u8; 4096];
            loop {
                if let Some(frame) = decoder.next_frame::<WorkerToGateway>()? {
                    match frame {
                        WorkerToGateway::Ready {
                            protocol_version,
                            model_name,
                            max_seq_len,
                            max_batch_size,
                            unified_pages,
                            prefix_cache_pages,
                        } => {
                            if protocol_version != PROTOCOL_VERSION {
                                return Err(WorkerError::VersionMismatch {
                                    expected: PROTOCOL_VERSION,
                                    actual: protocol_version,
                                });
                            }
                            return Ok(WorkerInfo {
                                model_name,
                                max_seq_len,
                                max_batch_size,
                                unified_pages,
                                prefix_cache_pages,
                            });
                        }
                        _ => return Err(WorkerError::UnexpectedHandshake),
                    }
                }
                let n = stream.read(&mut buf).await?;
                if n == 0 {
                    return Err(WorkerError::Closed);
                }
                decoder.push(&buf[..n]);
            }
        })
        .await
        .map_err(|_| WorkerError::HandshakeTimeout)??;

        let (mut reader, mut writer) = stream.into_split();
        let (outbound_tx, mut outbound_rx) = mpsc::unbounded_channel::<OutboundFrame>();
        let demux = Arc::new(Mutex::new(DemuxState {
            closed: false,
            requests: HashMap::new(),
            pending_stats: HashMap::new(),
            pending_pings: HashMap::new(),
        }));
        let connected = Arc::new(AtomicBool::new(true));
        let (disconnect_tx, _) = watch::channel(false);
        let disconnect_tx = Arc::new(disconnect_tx);
        let stale_messages_dropped = Arc::new(AtomicU64::new(0));

        // Writer task drains queued frames in arrival order, cancelling out unsent
        // Submit+Cancel pairs for the same request_id and prioritizing Cancel frames
        // for already-submitted requests ahead of new Submit frames.
        let demux_writer = Arc::clone(&demux);
        let connected_writer = Arc::clone(&connected);
        let disconnect_writer = Arc::clone(&disconnect_tx);
        tokio::spawn(async move {
            let mut disconnect_rx = disconnect_writer.subscribe();
            let mut batch = Vec::new();
            loop {
                let first = tokio::select! {
                    biased;
                    _ = wait_watch_true(&mut disconnect_rx) => return,
                    maybe = outbound_rx.recv() => match maybe {
                        Some(frame) => frame,
                        None => return,
                    },
                };
                batch.clear();
                batch.push(first);
                while let Ok(next) = outbound_rx.try_recv() {
                    batch.push(next);
                }
                let ordered = schedule_outbound_batch(&mut batch);
                for frame in ordered {
                    let write_res = tokio::select! {
                        biased;
                        _ = wait_watch_true(&mut disconnect_rx) => return,
                        res = writer.write_all(&frame) => res,
                    };
                    if let Err(err) = write_res {
                        warn!("worker UDS write failed (conn_gen={conn_gen}): {err}");
                        mark_disconnected(
                            &demux_writer,
                            &connected_writer,
                            &disconnect_writer,
                            "worker_io_error",
                            &err.to_string(),
                        );
                        return;
                    }
                }
            }
        });

        // Reader task decodes frames and dispatches them without blocking on slow consumers.
        let demux_reader = Arc::clone(&demux);
        let connected_reader = Arc::clone(&connected);
        let disconnect_reader = Arc::clone(&disconnect_tx);
        let stale_reader = Arc::clone(&stale_messages_dropped);
        tokio::spawn(async move {
            let mut disconnect_rx = disconnect_reader.subscribe();
            let mut read_buf = [0u8; 8192];
            loop {
                if *disconnect_rx.borrow() {
                    return;
                }
                loop {
                    if *disconnect_rx.borrow() {
                        return;
                    }
                    match decoder.next_frame::<WorkerToGateway>() {
                        Ok(Some(msg)) => {
                            dispatch_message(conn_gen, &demux_reader, &stale_reader, msg);
                        }
                        Ok(None) => break,
                        Err(err) => {
                            warn!("worker UDS protocol error (conn_gen={conn_gen}): {err}");
                            mark_disconnected(
                                &demux_reader,
                                &connected_reader,
                                &disconnect_reader,
                                "protocol_error",
                                &err.to_string(),
                            );
                            return;
                        }
                    }
                }
                let read_res = tokio::select! {
                    biased;
                    _ = wait_watch_true(&mut disconnect_rx) => return,
                    res = reader.read(&mut read_buf) => res,
                };
                match read_res {
                    Ok(0) => {
                        debug!("worker UDS closed (conn_gen={conn_gen})");
                        mark_disconnected(
                            &demux_reader,
                            &connected_reader,
                            &disconnect_reader,
                            "worker_disconnected",
                            "worker closed",
                        );
                        return;
                    }
                    Ok(n) => decoder.push(&read_buf[..n]),
                    Err(err) => {
                        warn!("worker UDS read error (conn_gen={conn_gen}): {err}");
                        mark_disconnected(
                            &demux_reader,
                            &connected_reader,
                            &disconnect_reader,
                            "worker_io_error",
                            &err.to_string(),
                        );
                        return;
                    }
                }
            }
        });

        Ok(Arc::new(Self {
            conn_gen,
            info,
            outbound_tx,
            demux,
            connected,
            disconnect_tx,
            stale_messages_dropped,
            next_nonce: AtomicU64::new(1),
        }))
    }

    pub fn info(&self) -> &WorkerInfo {
        &self.info
    }

    pub fn conn_gen(&self) -> u64 {
        self.conn_gen
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Acquire)
    }

    /// Number of inbound frames dropped because their `conn_gen` did not match this client.
    pub fn stale_messages_dropped(&self) -> u64 {
        self.stale_messages_dropped.load(Ordering::Relaxed)
    }

    /// Number of currently pending `GetStats` waiters (should return to 0 after completion or timeout).
    pub fn pending_stats_len(&self) -> usize {
        self.demux.lock().unwrap().pending_stats.len()
    }

    /// Wait until this client connection transitions to disconnected.
    pub async fn wait_disconnected(&self) {
        let mut rx = self.disconnect_tx.subscribe();
        wait_watch_true(&mut rx).await;
    }

    /// Explicitly close this connection, failing all in-flight waiters and stopping I/O tasks.
    pub fn close(&self) {
        mark_disconnected(
            &self.demux,
            &self.connected,
            &self.disconnect_tx,
            "worker_disconnected",
            "worker connection closed",
        );
    }

    /// Register a request channel, send `Submit`, and return a drop-cancelling stream handle.
    pub fn submit(
        self: &Arc<Self>,
        request_id: String,
        mut msg: GatewayToWorker,
        _channel_capacity: usize,
    ) -> Result<RequestStream, WorkerError> {
        if !self.is_connected() {
            return Err(WorkerError::Closed);
        }
        if let GatewayToWorker::Submit { conn_gen, .. } = &mut msg {
            *conn_gen = self.conn_gen;
        }
        let frame = encode_frame(&msg)?;
        let (tx, rx) = mpsc::unbounded_channel();
        {
            let mut guard = self.demux.lock().unwrap();
            if guard.closed || !self.is_connected() {
                return Err(WorkerError::Closed);
            }
            guard.requests.insert(request_id.clone(), tx);
        }
        if self
            .outbound_tx
            .send(OutboundFrame {
                kind: OutboundKind::Submit(request_id.clone()),
                bytes: frame,
            })
            .is_err()
        {
            let mut guard = self.demux.lock().unwrap();
            guard.requests.remove(&request_id);
            return Err(WorkerError::Closed);
        }
        Ok(RequestStream {
            client: Arc::clone(self),
            request_id,
            rx,
            terminated: false,
        })
    }

    /// Send a cumulative `Ack` frame for a request.
    pub fn send_ack(&self, request_id: &str, ack_seq: u64) {
        if !self.is_connected() {
            return;
        }
        if let Ok(frame) = encode_frame(&GatewayToWorker::Ack {
            conn_gen: self.conn_gen,
            request_id: request_id.to_string(),
            ack_seq,
        }) {
            let _ = self.outbound_tx.send(OutboundFrame {
                kind: OutboundKind::Other,
                bytes: frame,
            });
        }
    }

    /// Send a high-priority `Cancel` frame and remove the request from the demux table.
    pub fn send_cancel(&self, request_id: &str, reason: &str) {
        let is_closed = {
            let mut guard = self.demux.lock().unwrap();
            guard.requests.remove(request_id);
            guard.closed
        };
        if is_closed || !self.is_connected() {
            return;
        }
        if let Ok(frame) = encode_frame(&GatewayToWorker::Cancel {
            conn_gen: self.conn_gen,
            request_id: request_id.to_string(),
            reason: reason.to_string(),
        }) {
            let _ = self.outbound_tx.send(OutboundFrame {
                kind: OutboundKind::Cancel(request_id.to_string()),
                bytes: frame,
            });
        }
    }

    /// Query live scheduler and KV page statistics from the worker.
    ///
    /// Cancellation-safe: if the returned future is dropped (e.g. by a caller timeout),
    /// the pending waiter entry is removed immediately without leaking state.
    pub async fn get_stats(&self) -> Result<WorkerStats, WorkerError> {
        if !self.is_connected() {
            return Err(WorkerError::Closed);
        }
        let waiter_id = self.next_nonce.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.demux.lock().unwrap();
            if guard.closed || !self.is_connected() {
                return Err(WorkerError::Closed);
            }
            guard.pending_stats.insert(waiter_id, tx);
        }
        let _guard = PendingStatsGuard {
            demux: Arc::clone(&self.demux),
            waiter_id,
        };
        let frame = encode_frame(&GatewayToWorker::GetStats {})?;
        self.outbound_tx
            .send(OutboundFrame {
                kind: OutboundKind::Other,
                bytes: frame,
            })
            .map_err(|_| WorkerError::Closed)?;
        rx.await.map_err(|_| WorkerError::Closed)
    }

    /// Ping the worker to verify liveness.
    ///
    /// Cancellation-safe: removes its waiter entry immediately if dropped early.
    pub async fn ping(&self) -> Result<u64, WorkerError> {
        if !self.is_connected() {
            return Err(WorkerError::Closed);
        }
        let nonce = self.next_nonce.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        {
            let mut guard = self.demux.lock().unwrap();
            if guard.closed || !self.is_connected() {
                return Err(WorkerError::Closed);
            }
            guard.pending_pings.insert(nonce, tx);
        }
        let _guard = PendingPingGuard {
            demux: Arc::clone(&self.demux),
            nonce,
        };
        let frame = encode_frame(&GatewayToWorker::Ping { nonce })?;
        self.outbound_tx
            .send(OutboundFrame {
                kind: OutboundKind::Other,
                bytes: frame,
            })
            .map_err(|_| WorkerError::Closed)?;
        rx.await.map_err(|_| WorkerError::Closed)
    }
}

impl Drop for WorkerClient {
    fn drop(&mut self) {
        self.connected.store(false, Ordering::Release);
        let _ = self.disconnect_tx.send_replace(true);
    }
}

/// Owned per-request event receiver that automatically sends `Cancel` if dropped early.
pub struct RequestStream {
    client: Arc<WorkerClient>,
    request_id: String,
    rx: mpsc::UnboundedReceiver<RequestEvent>,
    terminated: bool,
}

impl RequestStream {
    pub fn request_id(&self) -> &str {
        &self.request_id
    }

    /// Connection generation on which this request was submitted.
    pub fn conn_gen(&self) -> u64 {
        self.client.conn_gen()
    }

    pub async fn next(&mut self) -> Option<RequestEvent> {
        let ev = self.rx.recv().await;
        if matches!(
            ev,
            Some(RequestEvent::Finished { .. } | RequestEvent::Error { .. }) | None
        ) {
            self.terminated = true;
        }
        ev
    }

    pub fn ack(&self, ack_seq: u64) {
        self.client.send_ack(&self.request_id, ack_seq);
    }

    pub fn cancel_now(&mut self, reason: &str) {
        if !self.terminated {
            self.terminated = true;
            self.client.send_cancel(&self.request_id, reason);
        }
    }
}

impl Drop for RequestStream {
    fn drop(&mut self) {
        if !self.terminated {
            self.terminated = true;
            self.client
                .send_cancel(&self.request_id, "client_disconnected");
        }
    }
}

/// Coalesce unsent `Submit(r)` + `Cancel(r)` pairs for the same `request_id` in
/// one batch, then prioritize remaining `Cancel` frames ahead of normal frames.
fn schedule_outbound_batch(batch: &mut Vec<OutboundFrame>) -> Vec<Vec<u8>> {
    let mut submitted_in_batch = HashSet::new();
    let mut cancelled_unsent = HashSet::new();
    for item in batch.iter() {
        match &item.kind {
            OutboundKind::Submit(rid) => {
                submitted_in_batch.insert(rid.clone());
            }
            OutboundKind::Cancel(rid) => {
                if submitted_in_batch.contains(rid) {
                    cancelled_unsent.insert(rid.clone());
                }
            }
            OutboundKind::Other => {}
        }
    }

    let mut cancels = Vec::new();
    let mut normal = Vec::new();
    for item in batch.drain(..) {
        match item.kind {
            OutboundKind::Submit(rid) => {
                if !cancelled_unsent.contains(&rid) {
                    normal.push(item.bytes);
                }
            }
            OutboundKind::Cancel(rid) => {
                if !cancelled_unsent.contains(&rid) {
                    cancels.push(item.bytes);
                }
            }
            OutboundKind::Other => normal.push(item.bytes),
        }
    }
    cancels.extend(normal);
    cancels
}

fn dispatch_message(
    expected_gen: u64,
    demux: &Arc<Mutex<DemuxState>>,
    stale_counter: &AtomicU64,
    msg: WorkerToGateway,
) {
    match msg {
        WorkerToGateway::Token {
            conn_gen,
            request_id,
            seq,
            token_id,
            text,
            prompt_tokens,
            completion_tokens,
        } => {
            if conn_gen != expected_gen {
                stale_counter.fetch_add(1, Ordering::Relaxed);
                debug!(
                    "dropping stale Token frame for request_id={request_id}: got conn_gen={conn_gen}, expected={expected_gen}"
                );
                return;
            }
            let sender = {
                let guard = demux.lock().unwrap();
                guard.requests.get(&request_id).cloned()
            };
            if let Some(tx) = sender {
                let _ = tx.send(RequestEvent::Token {
                    seq,
                    token_id,
                    text,
                    prompt_tokens,
                    completion_tokens,
                });
            }
        }
        WorkerToGateway::Finished {
            conn_gen,
            request_id,
            seq,
            finish_reason,
            final_text,
            prompt_tokens,
            completion_tokens,
        } => {
            if conn_gen != expected_gen {
                stale_counter.fetch_add(1, Ordering::Relaxed);
                debug!(
                    "dropping stale Finished frame for request_id={request_id}: got conn_gen={conn_gen}, expected={expected_gen}"
                );
                return;
            }
            let sender = {
                let mut guard = demux.lock().unwrap();
                guard.requests.remove(&request_id)
            };
            if let Some(tx) = sender {
                let _ = tx.send(RequestEvent::Finished {
                    seq,
                    finish_reason,
                    final_text,
                    prompt_tokens,
                    completion_tokens,
                });
            }
        }
        WorkerToGateway::Error {
            conn_gen,
            request_id,
            code,
            message,
        } => {
            if conn_gen != expected_gen {
                stale_counter.fetch_add(1, Ordering::Relaxed);
                debug!(
                    "dropping stale Error frame for request_id={request_id:?}: got conn_gen={conn_gen}, expected={expected_gen}"
                );
                return;
            }
            if let Some(rid) = request_id {
                let sender = {
                    let mut guard = demux.lock().unwrap();
                    guard.requests.remove(&rid)
                };
                if let Some(tx) = sender {
                    let _ = tx.send(RequestEvent::Error { code, message });
                }
            }
        }
        WorkerToGateway::Stats {
            queued,
            prefilling,
            decoding,
            page_stats,
        } => {
            let waiters = {
                let mut guard = demux.lock().unwrap();
                std::mem::take(&mut guard.pending_stats)
            };
            let stats = WorkerStats {
                queued,
                prefilling,
                decoding,
                page_stats,
            };
            for (_, tx) in waiters {
                let _ = tx.send(stats.clone());
            }
        }
        WorkerToGateway::Pong { nonce } => {
            let waiter = {
                let mut guard = demux.lock().unwrap();
                guard.pending_pings.remove(&nonce)
            };
            if let Some(tx) = waiter {
                let _ = tx.send(nonce);
            }
        }
        WorkerToGateway::Ready { .. } => {}
    }
}

fn mark_disconnected(
    demux: &Arc<Mutex<DemuxState>>,
    connected: &AtomicBool,
    disconnect_tx: &watch::Sender<bool>,
    code: &str,
    message: &str,
) {
    let senders: Vec<_> = {
        let mut guard = demux.lock().unwrap();
        if guard.closed {
            return;
        }
        guard.closed = true;
        connected.store(false, Ordering::Release);
        guard.pending_stats.clear();
        guard.pending_pings.clear();
        guard.requests.drain().map(|(_, tx)| tx).collect()
    };
    for tx in senders {
        let _ = tx.send(RequestEvent::Error {
            code: code.to_string(),
            message: message.to_string(),
        });
    }
    let _ = disconnect_tx.send_replace(true);
}

async fn wait_watch_true(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow_and_update() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow_and_update() {
            return;
        }
    }
}
