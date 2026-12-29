//! Tokio + Axum OpenAI-compatible inference gateway backed by a Python GPU worker over UDS.

pub mod http;
// Keep existing gateway clients source-compatible with the serving split.
pub use kestrel_serving::{
    connection_manager, output, tokenizer, worker_client, ConnectionSnapshot, ConnectionState,
    ReconnectConfig, WorkerConnectionManager,
};

use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};
use std::time::Duration;
use tokio::sync::Semaphore;

use crate::tokenizer::TokenizerEngine;
use crate::worker_client::WorkerClient;

/// Default upper bound for waiting on `GetStats` inside `GET /metrics`.
pub const DEFAULT_METRICS_TIMEOUT: Duration = Duration::from_secs(3);

/// Gateway runtime metrics exposed on `GET /metrics`.
#[derive(Debug, Default)]
pub struct GatewayCounters {
    pub total_requests: AtomicU64,
    pub active_requests: AtomicU64,
    pub completed_requests: AtomicU64,
    pub cancelled_requests: AtomicU64,
    pub rejected_requests: AtomicU64,
}

impl GatewayCounters {
    pub fn snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "total_requests": self.total_requests.load(Ordering::Relaxed),
            "active_requests": self.active_requests.load(Ordering::Relaxed),
            "completed_requests": self.completed_requests.load(Ordering::Relaxed),
            "cancelled_requests": self.cancelled_requests.load(Ordering::Relaxed),
            "rejected_requests": self.rejected_requests.load(Ordering::Relaxed),
        })
    }
}

/// Shared state passed to Axum route handlers.
#[derive(Clone)]
pub struct AppState {
    pub worker: Arc<WorkerConnectionManager>,
    pub tokenizer: Option<Arc<TokenizerEngine>>,
    pub stream_window: Option<usize>,
    pub admission: Option<Arc<Semaphore>>,
    pub counters: Arc<GatewayCounters>,
    /// Maximum time `GET /metrics` waits for `worker.get_stats()` before degrading with 503.
    pub metrics_timeout: Duration,
}

impl AppState {
    pub fn new(
        worker: Arc<WorkerClient>,
        stream_window: Option<usize>,
        max_in_flight: Option<usize>,
    ) -> Self {
        Self::with_tokenizer(worker, None, stream_window, max_in_flight)
    }

    pub fn with_tokenizer(
        worker: Arc<WorkerClient>,
        tokenizer: Option<Arc<TokenizerEngine>>,
        stream_window: Option<usize>,
        max_in_flight: Option<usize>,
    ) -> Self {
        Self::with_manager(
            WorkerConnectionManager::from_client(worker),
            tokenizer,
            stream_window,
            max_in_flight,
        )
    }

    pub fn from_manager(
        worker: Arc<WorkerConnectionManager>,
        stream_window: Option<usize>,
        max_in_flight: Option<usize>,
    ) -> Self {
        Self::with_manager(worker, None, stream_window, max_in_flight)
    }

    pub fn with_manager(
        worker: Arc<WorkerConnectionManager>,
        tokenizer: Option<Arc<TokenizerEngine>>,
        stream_window: Option<usize>,
        max_in_flight: Option<usize>,
    ) -> Self {
        Self {
            worker,
            tokenizer,
            stream_window,
            admission: max_in_flight.map(|n| Arc::new(Semaphore::new(n))),
            counters: Arc::new(GatewayCounters::default()),
            metrics_timeout: DEFAULT_METRICS_TIMEOUT,
        }
    }

    /// Override the timeout used by `GET /metrics` when querying worker stats.
    pub fn with_metrics_timeout(mut self, timeout: Duration) -> Self {
        self.metrics_timeout = timeout;
        self
    }
}

/// Build the Axum router serving `/health`, `/v1/models`, `/metrics`, and `/v1/chat/completions`.
pub fn build_router(state: AppState) -> axum::Router {
    http::router(state)
}
