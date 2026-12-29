//! External UDS worker connection manager with bounded exponential backoff reconnect
//! and `conn_gen` lifecycle isolation.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use kestrel_proto::GatewayToWorker;
use tokio::net::UnixStream;
use tokio::sync::watch;
use tracing::{debug, info, warn};

use crate::worker_client::{RequestStream, WorkerClient, WorkerError, WorkerInfo, WorkerStats};

/// Configuration for external worker UDS connection and bounded exponential backoff reconnect.
#[derive(Debug, Clone)]
pub struct ReconnectConfig {
    /// Initial backoff delay after a failed connect or handshake attempt.
    pub initial_backoff: Duration,
    /// Upper bound on backoff delay between reconnect attempts.
    pub max_backoff: Duration,
    /// Exponential multiplier applied after consecutive failures (clamped to `>= 1.0`).
    pub backoff_multiplier: f64,
    /// Timeout for the `Hello` / `Ready` handshake on each connection attempt.
    pub handshake_timeout: Duration,
    /// Starting `conn_gen` for the first handshake attempt (clamped to `>= 1`).
    pub initial_conn_gen: u64,
}

impl Default for ReconnectConfig {
    fn default() -> Self {
        Self {
            initial_backoff: Duration::from_millis(50),
            max_backoff: Duration::from_secs(5),
            backoff_multiplier: 2.0,
            handshake_timeout: Duration::from_secs(10),
            initial_conn_gen: 1,
        }
    }
}

impl ReconnectConfig {
    /// Returns the normalized starting backoff clamped to `max_backoff`.
    pub fn normalized_initial_backoff(&self) -> Duration {
        if self.max_backoff.is_zero() {
            return Duration::ZERO;
        }
        self.initial_backoff.min(self.max_backoff)
    }

    /// Computes the next bounded exponential backoff duration from `current`.
    pub fn next_backoff(&self, current: Duration) -> Duration {
        if self.max_backoff.is_zero() {
            return Duration::ZERO;
        }
        let mult = if self.backoff_multiplier.is_finite() && self.backoff_multiplier >= 1.0 {
            self.backoff_multiplier
        } else {
            1.0
        };
        let base = if current.is_zero() {
            self.normalized_initial_backoff()
        } else {
            current.min(self.max_backoff)
        };
        let scaled = base.as_secs_f64() * mult;
        let max_secs = self.max_backoff.as_secs_f64();
        if !scaled.is_finite() || scaled >= max_secs {
            self.max_backoff
        } else {
            Duration::from_secs_f64(scaled).min(self.max_backoff)
        }
    }
}

/// Lifecycle state of a managed external worker connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConnectionState {
    /// Initial connection has not yet completed handshake.
    Connecting,
    /// Handshake succeeded and requests may be admitted.
    Connected,
    /// Active connection dropped; background supervisor is reconnecting with backoff.
    Reconnecting,
    /// Connection is permanently closed (static client dropped or manager shut down).
    Closed,
}

/// Point-in-time snapshot of worker connection health and generation counters.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ConnectionSnapshot {
    pub state: ConnectionState,
    pub conn_gen: u64,
    pub reconnect_count: u64,
    pub disconnect_count: u64,
    pub failed_attempts: u64,
    pub stale_messages_dropped: u64,
}

struct LiveState {
    state: ConnectionState,
    active: Option<Arc<WorkerClient>>,
    last_info: Option<WorkerInfo>,
    last_conn_gen: u64,
    reconnect_count: u64,
    disconnect_count: u64,
    failed_attempts: u64,
    archived_stale_messages_dropped: u64,
}

struct ManagerInner {
    managed: bool,
    live: Mutex<LiveState>,
    next_conn_gen: AtomicU64,
    state_tx: watch::Sender<(ConnectionState, u64)>,
    shutdown_tx: watch::Sender<bool>,
}

impl ManagerInner {
    fn effective_state(&self, guard: &LiveState) -> ConnectionState {
        if guard.state == ConnectionState::Connected {
            let live_connected = guard.active.as_ref().is_some_and(|c| c.is_connected());
            if live_connected {
                ConnectionState::Connected
            } else if self.managed {
                ConnectionState::Reconnecting
            } else {
                ConnectionState::Closed
            }
        } else {
            guard.state
        }
    }

    fn record_failed_attempt(&self) {
        let mut guard = self.live.lock().unwrap();
        guard.failed_attempts += 1;
    }

    fn install_client(&self, client: Arc<WorkerClient>, is_reconnect: bool) {
        let gen = client.conn_gen();
        let info = client.info().clone();
        let (state, active_gen) = {
            let mut guard = self.live.lock().unwrap();
            if guard.state == ConnectionState::Closed {
                client.close();
                return;
            }
            if let Some(prev) = guard.active.take() {
                guard.archived_stale_messages_dropped += prev.stale_messages_dropped();
                prev.close();
            }
            guard.active = Some(client);
            guard.last_info = Some(info);
            guard.last_conn_gen = gen;
            guard.state = ConnectionState::Connected;
            if is_reconnect {
                guard.reconnect_count += 1;
            }
            (guard.state, guard.last_conn_gen)
        };
        let _ = self.state_tx.send_replace((state, active_gen));
    }

    fn retire_client(&self, client: &Arc<WorkerClient>) {
        let (state, last_gen) = {
            let mut guard = self.live.lock().unwrap();
            let same_active = guard
                .active
                .as_ref()
                .is_some_and(|active| Arc::ptr_eq(active, client));
            if same_active {
                guard.active = None;
                guard.archived_stale_messages_dropped += client.stale_messages_dropped();
                guard.disconnect_count += 1;
            }
            if guard.state != ConnectionState::Closed {
                guard.state = if self.managed {
                    ConnectionState::Reconnecting
                } else {
                    ConnectionState::Closed
                };
            }
            (guard.state, guard.last_conn_gen)
        };
        let _ = self.state_tx.send_replace((state, last_gen));
    }

    fn mark_closed(&self) {
        let (active, last_gen) = {
            let mut guard = self.live.lock().unwrap();
            let active = guard.active.take();
            if let Some(ref c) = active {
                guard.archived_stale_messages_dropped += c.stale_messages_dropped();
            }
            guard.state = ConnectionState::Closed;
            (active, guard.last_conn_gen)
        };
        if let Some(client) = active {
            client.close();
        }
        let _ = self.state_tx.send_replace((ConnectionState::Closed, last_gen));
    }

    fn shutdown(&self, close_active: bool) {
        let _ = self.shutdown_tx.send_replace(true);
        let (active, last_gen) = {
            let mut guard = self.live.lock().unwrap();
            let active = guard.active.take();
            if let Some(ref c) = active {
                guard.archived_stale_messages_dropped += c.stale_messages_dropped();
            }
            guard.state = ConnectionState::Closed;
            (active, guard.last_conn_gen)
        };
        if close_active {
            if let Some(client) = active {
                client.close();
            }
        }
        let _ = self.state_tx.send_replace((ConnectionState::Closed, last_gen));
    }
}

/// Manages an external UDS worker connection across disconnects and restarts.
///
/// In managed mode (`start` / `connect`), a background supervisor monitors the active
/// `WorkerClient`, clears admission immediately on disconnect, reconnects with bounded
/// exponential backoff, increments `conn_gen` on re-handshake, and never replays
/// requests from prior generations.
pub struct WorkerConnectionManager {
    inner: Arc<ManagerInner>,
}

impl WorkerConnectionManager {
    /// Wrap a pre-connected static `WorkerClient` without background auto-reconnect.
    pub fn from_client(client: Arc<WorkerClient>) -> Arc<Self> {
        let initial_state = if client.is_connected() {
            ConnectionState::Connected
        } else {
            ConnectionState::Closed
        };
        let gen = client.conn_gen();
        let info = client.info().clone();
        let (state_tx, _) = watch::channel((initial_state, gen));
        let (shutdown_tx, _) = watch::channel(false);
        let inner = Arc::new(ManagerInner {
            managed: false,
            live: Mutex::new(LiveState {
                state: initial_state,
                active: Some(client),
                last_info: Some(info),
                last_conn_gen: gen,
                reconnect_count: 0,
                disconnect_count: 0,
                failed_attempts: 0,
                archived_stale_messages_dropped: 0,
            }),
            next_conn_gen: AtomicU64::new(gen.saturating_add(1)),
            state_tx,
            shutdown_tx,
        });
        Arc::new(Self { inner })
    }

    /// Start managing an external worker Unix socket in the background immediately.
    ///
    /// Returns in `ConnectionState::Connecting` and retries with bounded exponential backoff
    /// until the worker becomes reachable and passes the `Hello` / `Ready` handshake.
    pub fn start(socket_path: impl Into<PathBuf>, config: ReconnectConfig) -> Arc<Self> {
        let socket_path = socket_path.into();
        let initial_gen = config.initial_conn_gen.max(1);
        let (state_tx, _) = watch::channel((ConnectionState::Connecting, 0));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let inner = Arc::new(ManagerInner {
            managed: true,
            live: Mutex::new(LiveState {
                state: ConnectionState::Connecting,
                active: None,
                last_info: None,
                last_conn_gen: 0,
                reconnect_count: 0,
                disconnect_count: 0,
                failed_attempts: 0,
                archived_stale_messages_dropped: 0,
            }),
            next_conn_gen: AtomicU64::new(initial_gen),
            state_tx,
            shutdown_tx,
        });

        let weak = Arc::downgrade(&inner);
        tokio::spawn(supervisor_loop(weak, socket_path, config, shutdown_rx));
        Arc::new(Self { inner })
    }

    /// Start managing an external worker socket and wait up to `initial_timeout` for the
    /// first successful handshake.
    pub async fn connect(
        socket_path: impl Into<PathBuf>,
        config: ReconnectConfig,
        initial_timeout: Duration,
    ) -> Result<Arc<Self>, WorkerError> {
        let min_gen = config.initial_conn_gen.max(1);
        let manager = Self::start(socket_path, config);
        match tokio::time::timeout(initial_timeout, manager.wait_until_connected(min_gen)).await {
            Ok(Ok(_)) => Ok(manager),
            Ok(Err(err)) => {
                manager.shutdown();
                Err(err)
            }
            Err(_) => {
                manager.shutdown();
                Err(WorkerError::HandshakeTimeout)
            }
        }
    }

    /// Returns the currently live `WorkerClient` if connected, or `None` if unavailable.
    pub fn active_client(&self) -> Option<Arc<WorkerClient>> {
        let guard = self.inner.live.lock().unwrap();
        guard.active.as_ref().filter(|c| c.is_connected()).cloned()
    }

    /// Whether a live worker connection is currently ready to admit requests.
    pub fn is_connected(&self) -> bool {
        self.active_client().is_some()
    }

    /// Current lifecycle state of the worker connection.
    pub fn state(&self) -> ConnectionState {
        let guard = self.inner.live.lock().unwrap();
        self.inner.effective_state(&guard)
    }

    /// Latest established connection generation (`0` before the first successful handshake).
    pub fn conn_gen(&self) -> u64 {
        let guard = self.inner.live.lock().unwrap();
        guard.last_conn_gen
    }

    /// Current active `conn_gen`, or `None` when disconnected.
    pub fn active_conn_gen(&self) -> Option<u64> {
        self.active_client().map(|c| c.conn_gen())
    }

    /// Latest known worker capabilities (active connection if connected, or last handshake).
    pub fn info(&self) -> Option<WorkerInfo> {
        let guard = self.inner.live.lock().unwrap();
        if let Some(active) = guard.active.as_ref() {
            return Some(active.info().clone());
        }
        guard.last_info.clone()
    }

    /// Snapshot of current connection health and lifecycle counters.
    pub fn snapshot(&self) -> ConnectionSnapshot {
        let guard = self.inner.live.lock().unwrap();
        let active_stale = guard
            .active
            .as_ref()
            .map_or(0, |c| c.stale_messages_dropped());
        ConnectionSnapshot {
            state: self.inner.effective_state(&guard),
            conn_gen: guard.last_conn_gen,
            reconnect_count: guard.reconnect_count,
            disconnect_count: guard.disconnect_count,
            failed_attempts: guard.failed_attempts,
            stale_messages_dropped: guard.archived_stale_messages_dropped + active_stale,
        }
    }

    /// Subscribe to `(ConnectionState, conn_gen)` transitions.
    pub fn subscribe_state(&self) -> watch::Receiver<(ConnectionState, u64)> {
        self.inner.state_tx.subscribe()
    }

    /// Wait until connected with `conn_gen >= min_conn_gen`, or return `WorkerError::Closed`
    /// if the manager is shut down.
    pub async fn wait_until_connected(&self, min_conn_gen: u64) -> Result<u64, WorkerError> {
        let mut rx = self.subscribe_state();
        loop {
            if let Some(client) = self.active_client() {
                if client.conn_gen() >= min_conn_gen {
                    return Ok(client.conn_gen());
                }
            }
            if self.state() == ConnectionState::Closed {
                return Err(WorkerError::Closed);
            }
            if rx.changed().await.is_err() {
                return Err(WorkerError::Closed);
            }
        }
    }

    /// Wait until the current connection disconnects (returns immediately if already disconnected).
    pub async fn wait_until_disconnected(&self) {
        let Some(client) = self.active_client() else {
            return;
        };
        let mut rx = self.subscribe_state();
        tokio::select! {
            _ = client.wait_disconnected() => {}
            _ = async {
                while rx.changed().await.is_ok() {
                    if !self.is_connected() {
                        break;
                    }
                }
            } => {}
        }
    }

    /// Submit a request on the currently active connection.
    ///
    /// Fails immediately with `WorkerError::Closed` when disconnected; never queues
    /// or replays requests across reconnects.
    pub fn submit(
        &self,
        request_id: String,
        msg: GatewayToWorker,
        channel_capacity: usize,
    ) -> Result<RequestStream, WorkerError> {
        let client = self.active_client().ok_or(WorkerError::Closed)?;
        client.submit(request_id, msg, channel_capacity)
    }

    /// Forward a `Cancel` only if the active connection still matches `expected_conn_gen`.
    ///
    /// Returns `true` if forwarded, `false` if disconnected or `conn_gen` has advanced.
    pub fn send_cancel_for_gen(
        &self,
        expected_conn_gen: u64,
        request_id: &str,
        reason: &str,
    ) -> bool {
        let Some(client) = self.active_client() else {
            return false;
        };
        if client.conn_gen() != expected_conn_gen {
            return false;
        }
        client.send_cancel(request_id, reason);
        true
    }

    /// Query live worker statistics from the active connection.
    pub async fn get_stats(&self) -> Result<WorkerStats, WorkerError> {
        let client = self.active_client().ok_or(WorkerError::Closed)?;
        client.get_stats().await
    }

    /// Number of currently pending `GetStats` waiters on the active worker connection.
    pub fn pending_stats_len(&self) -> usize {
        self.active_client()
            .map_or(0, |client| client.pending_stats_len())
    }

    /// Ping the active worker connection.
    pub async fn ping(&self) -> Result<u64, WorkerError> {
        let client = self.active_client().ok_or(WorkerError::Closed)?;
        client.ping().await
    }

    /// Stop background reconnects and close any active worker connection.
    pub fn shutdown(&self) {
        self.inner.shutdown(true);
    }
}

impl Drop for WorkerConnectionManager {
    fn drop(&mut self) {
        self.inner.shutdown(self.inner.managed);
    }
}

async fn supervisor_loop(
    weak: Weak<ManagerInner>,
    socket_path: PathBuf,
    config: ReconnectConfig,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let min_live_for_reset = config.normalized_initial_backoff();
    let mut backoff = min_live_for_reset;
    let mut has_connected_before = false;

    loop {
        if *shutdown_rx.borrow() || weak.strong_count() == 0 {
            break;
        }

        let stream_res = tokio::select! {
            biased;
            _ = wait_shutdown(&mut shutdown_rx) => break,
            res = UnixStream::connect(&socket_path) => res,
        };

        let stream = match stream_res {
            Ok(s) => s,
            Err(err) => {
                if let Some(inner) = weak.upgrade() {
                    inner.record_failed_attempt();
                } else {
                    break;
                }
                debug!(
                    "worker UDS connect to {} failed ({err}); retrying in {:?}",
                    socket_path.display(),
                    backoff
                );
                if sleep_or_shutdown(backoff, &mut shutdown_rx).await {
                    break;
                }
                backoff = config.next_backoff(backoff);
                continue;
            }
        };

        let Some(attempt_gen) = weak
            .upgrade()
            .map(|inner| inner.next_conn_gen.fetch_add(1, Ordering::AcqRel))
        else {
            break;
        };

        let handshake_res = tokio::select! {
            biased;
            _ = wait_shutdown(&mut shutdown_rx) => break,
            res = WorkerClient::from_stream_with_timeout(
                stream,
                attempt_gen,
                config.handshake_timeout,
            ) => res,
        };

        let client = match handshake_res {
            Ok(c) => c,
            Err(err) => {
                if let Some(inner) = weak.upgrade() {
                    inner.record_failed_attempt();
                } else {
                    break;
                }
                warn!(
                    "worker handshake failed (conn_gen={attempt_gen}): {err}; retrying in {:?}",
                    backoff
                );
                if sleep_or_shutdown(backoff, &mut shutdown_rx).await {
                    break;
                }
                backoff = config.next_backoff(backoff);
                continue;
            }
        };

        if *shutdown_rx.borrow() {
            client.close();
            break;
        }

        let connected_at = tokio::time::Instant::now();
        if let Some(inner) = weak.upgrade() {
            inner.install_client(Arc::clone(&client), has_connected_before);
        } else {
            client.close();
            break;
        }
        has_connected_before = true;
        info!(
            "connected to external worker {} (conn_gen={}, model={})",
            socket_path.display(),
            client.conn_gen(),
            client.info().model_name,
        );

        tokio::select! {
            biased;
            _ = wait_shutdown(&mut shutdown_rx) => {
                client.close();
                break;
            }
            _ = client.wait_disconnected() => {}
        }

        if let Some(inner) = weak.upgrade() {
            inner.retire_client(&client);
        } else {
            client.close();
            break;
        }
        warn!(
            "external worker disconnected (conn_gen={}); scheduling reconnect",
            client.conn_gen()
        );

        if connected_at.elapsed() >= min_live_for_reset {
            backoff = min_live_for_reset;
        } else {
            if sleep_or_shutdown(backoff, &mut shutdown_rx).await {
                break;
            }
            backoff = config.next_backoff(backoff);
        }
    }

    if let Some(inner) = weak.upgrade() {
        inner.mark_closed();
    }
}

async fn wait_shutdown(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow_and_update() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow_and_update() {
            return;
        }
    }
}

async fn sleep_or_shutdown(delay: Duration, shutdown_rx: &mut watch::Receiver<bool>) -> bool {
    if *shutdown_rx.borrow() {
        return true;
    }
    if delay.is_zero() {
        tokio::task::yield_now().await;
        return *shutdown_rx.borrow();
    }
    tokio::select! {
        biased;
        _ = wait_shutdown(shutdown_rx) => true,
        _ = tokio::time::sleep(delay) => *shutdown_rx.borrow(),
    }
}
