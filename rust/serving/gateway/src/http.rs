//! Axum OpenAI-compatible HTTP and SSE handlers with backpressure and stop matching.

use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    extract::{rejection::JsonRejection, State},
    http::StatusCode,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use futures_util::stream::Stream;
use kestrel_proto::{
    openai::{ChatChoice, ChatChunkChoice, DeltaMessage, ModelCard},
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ErrorResponse,
    GatewayToWorker, HealthResponse, ModelsResponse,
};
use kestrel_serving::{
    drive_output_stream, DeliveryStatus, DriveResult, OutputError, OutputOutcome, OutputProcessor,
    OutputSink, StopMatcher,
};
use tokio::sync::{mpsc, OwnedSemaphorePermit};
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

use crate::{worker_client::WorkerError, AppState, GatewayCounters};

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/metrics", get(metrics))
        .route("/v1/chat/completions", post(chat_completions))
        .fallback(not_found)
        .with_state(state)
}

async fn not_found() -> Response {
    error_response(StatusCode::NOT_FOUND, "unknown endpoint", "not_found_error")
}

async fn health(State(state): State<AppState>) -> Response {
    let model = state
        .worker
        .info()
        .map(|info| info.model_name)
        .unwrap_or_default();
    if !state.worker.is_connected() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse {
                status: "unavailable".to_string(),
                model,
            }),
        )
            .into_response();
    }
    Json(HealthResponse {
        status: "ok".to_string(),
        model,
    })
    .into_response()
}

async fn models(State(state): State<AppState>) -> Response {
    let Some(info) = state.worker.info() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "worker unavailable",
            "worker_unavailable",
        );
    };
    Json(ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelCard {
            id: info.model_name,
            object: "model".to_string(),
            owned_by: "tiny-llm".to_string(),
        }],
    })
    .into_response()
}

/// Serve live gateway, connection, and worker metrics.
///
/// `worker.get_stats()` is bounded by `state.metrics_timeout` so a wedged external worker
/// that accepts UDS frames without replying cannot hang `/metrics` indefinitely. On timeout,
/// `/metrics` degrades cleanly with `503 Service Unavailable`, `"worker": null`, live
/// `"gateway"` / `"connection"` snapshots, and an OpenAI-style `"error"` payload.
async fn metrics(State(state): State<AppState>) -> Response {
    match tokio::time::timeout(state.metrics_timeout, state.worker.get_stats()).await {
        Ok(Ok(worker_stats)) => Json(serde_json::json!({
            "gateway": state.counters.snapshot(),
            "connection": state.worker.snapshot(),
            "worker": worker_stats,
        }))
        .into_response(),
        Ok(Err(err)) => {
            let status = if state.worker.is_connected() {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            };
            error_response(
                status,
                format!("failed to fetch worker stats: {err}"),
                "worker_error",
            )
        }
        Err(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "gateway": state.counters.snapshot(),
                "connection": state.worker.snapshot(),
                "worker": serde_json::Value::Null,
                "error": {
                    "message": format!(
                        "worker stats request timed out after {}ms",
                        state.metrics_timeout.as_millis()
                    ),
                    "type": "worker_timeout",
                },
            })),
        )
            .into_response(),
    }
}

struct ActiveCounterGuard {
    counters: Arc<GatewayCounters>,
    completed: bool,
    _permit: Option<OwnedSemaphorePermit>,
}

impl ActiveCounterGuard {
    fn new(counters: Arc<GatewayCounters>, permit: Option<OwnedSemaphorePermit>) -> Self {
        counters.total_requests.fetch_add(1, Ordering::Relaxed);
        counters.active_requests.fetch_add(1, Ordering::Relaxed);
        Self {
            counters,
            completed: false,
            _permit: permit,
        }
    }

    fn mark_completed(&mut self) {
        if !self.completed {
            self.completed = true;
            self.counters
                .completed_requests
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for ActiveCounterGuard {
    fn drop(&mut self) {
        self.counters
            .active_requests
            .fetch_sub(1, Ordering::Relaxed);
        if !self.completed {
            self.counters
                .cancelled_requests
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

async fn chat_completions(
    State(state): State<AppState>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(p) => p,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                err.body_text(),
                "invalid_request_error",
            );
        }
    };

    let validated = match req.validate() {
        Ok(v) => v,
        Err(msg) => {
            return error_response(StatusCode::BAD_REQUEST, msg, "invalid_request_error");
        }
    };

    let Some(client) = state.worker.active_client() else {
        state
            .counters
            .rejected_requests
            .fetch_add(1, Ordering::Relaxed);
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "worker is disconnected",
            "worker_unavailable",
        );
    };

    let permit = if let Some(sem) = &state.admission {
        match sem.clone().try_acquire_owned() {
            Ok(p) => Some(p),
            Err(_) => {
                state
                    .counters
                    .rejected_requests
                    .fetch_add(1, Ordering::Relaxed);
                return error_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    "gateway admission queue is full",
                    "rate_limit_error",
                );
            }
        }
    } else {
        None
    };

    let request_id = format!("req-{}", Uuid::new_v4().simple());
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let worker_info = client.info();
    let model_id = worker_info.model_name.clone();
    let stop_matcher = StopMatcher::new(validated.stop.clone());

    let (messages_payload, prompt_tokens_payload, detokenizer) = match &state.tokenizer {
        Some(tok) => {
            let rendered = match tok.render_chat_prompt(
                &validated.messages,
                true,
                validated.enable_thinking,
            ) {
                Ok(text) => text,
                Err(err) => {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        format!("chat template error: {err}"),
                        "invalid_request_error",
                    );
                }
            };
            let ids = match tok.encode(&rendered) {
                Ok(ids) => ids,
                Err(err) => {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        format!("tokenization error: {err}"),
                        "invalid_request_error",
                    );
                }
            };
            if ids.is_empty() || ids.len() > worker_info.max_seq_len {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "prompt length is empty or exceeds max_seq_len",
                    "invalid_request_error",
                );
            }
            (None, Some(ids), Some(tok.streaming_detokenizer()))
        }
        None => (Some(validated.messages), None, None),
    };

    let submit_msg = GatewayToWorker::Submit {
        conn_gen: client.conn_gen(),
        request_id: request_id.clone(),
        messages: messages_payload,
        prompt: None,
        prompt_tokens: prompt_tokens_payload,
        enable_thinking: validated.enable_thinking,
        max_tokens: validated.max_tokens,
        temperature: validated.temperature,
        top_p: validated.top_p,
        top_k: validated.top_k,
        // Gateway owns StopMatcher, unconfirmed stop-token exclusion, and Cancel.
        stop: Vec::new(),
        stream_window: state.stream_window,
    };

    let channel_cap = state.stream_window.unwrap_or(16).max(2);
    let stream = match client.submit(request_id.clone(), submit_msg, channel_cap) {
        Ok(s) => s,
        Err(WorkerError::Closed) => {
            state
                .counters
                .rejected_requests
                .fetch_add(1, Ordering::Relaxed);
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "worker is disconnected",
                "worker_unavailable",
            );
        }
        Err(err) => {
            return error_response(
                StatusCode::BAD_GATEWAY,
                format!("worker unavailable: {err}"),
                "worker_error",
            );
        }
    };

    let guard = ActiveCounterGuard::new(Arc::clone(&state.counters), permit);
    let processor = OutputProcessor::new(stop_matcher, detokenizer);
    let ctx = StreamContext {
        request_id,
        created,
        model_id,
        stream_window: state.stream_window,
    };

    if !validated.stream {
        return handle_non_streaming(stream, processor, guard, ctx).await;
    }

    let sse_stream = handle_streaming(stream, processor, guard, ctx);
    Sse::new(sse_stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

struct StreamContext {
    request_id: String,
    created: u64,
    model_id: String,
    stream_window: Option<usize>,
}

#[derive(Default)]
struct JsonSink {
    output: String,
}

impl OutputSink for JsonSink {
    async fn on_delta(&mut self, delta: &str) -> DeliveryStatus {
        self.output.push_str(delta);
        DeliveryStatus::Delivered
    }

    async fn on_finish(&mut self, delta: &str, _outcome: &OutputOutcome) -> DeliveryStatus {
        self.output.push_str(delta);
        DeliveryStatus::Delivered
    }

    async fn on_error(&mut self, _error: &OutputError) {}
}

struct SseSink {
    tx: mpsc::Sender<Result<Event, Infallible>>,
    ctx: StreamContext,
    first_chunk: bool,
}

impl OutputSink for SseSink {
    async fn closed(&mut self) {
        self.tx.closed().await;
    }

    async fn on_delta(&mut self, delta: &str) -> DeliveryStatus {
        let chunk = make_sse_chunk(
            &self.ctx.request_id,
            self.ctx.created,
            &self.ctx.model_id,
            &mut self.first_chunk,
            delta,
            None,
        );
        if self.tx.send(Ok(chunk)).await.is_ok() {
            DeliveryStatus::Delivered
        } else {
            DeliveryStatus::Disconnected
        }
    }

    async fn on_finish(&mut self, delta: &str, outcome: &OutputOutcome) -> DeliveryStatus {
        let chunk = make_sse_chunk(
            &self.ctx.request_id,
            self.ctx.created,
            &self.ctx.model_id,
            &mut self.first_chunk,
            delta,
            Some(outcome.finish_reason.clone()),
        );
        if self.tx.send(Ok(chunk)).await.is_ok() {
            let _ = self.tx.send(Ok(Event::default().data("[DONE]"))).await;
            DeliveryStatus::Delivered
        } else {
            DeliveryStatus::Disconnected
        }
    }

    async fn on_error(&mut self, error: &OutputError) {
        let err_json = serde_json::to_string(&ErrorResponse::new(
            error.message.clone(),
            error.code.clone(),
        ))
        .unwrap_or_default();
        let _ = self
            .tx
            .send(Ok(Event::default().event("error").data(err_json)))
            .await;
    }
}

async fn handle_non_streaming(
    mut stream: crate::worker_client::RequestStream,
    mut processor: OutputProcessor,
    mut guard: ActiveCounterGuard,
    ctx: StreamContext,
) -> Response {
    let mut sink = JsonSink::default();
    match drive_output_stream(&mut stream, &mut processor, &mut sink).await {
        DriveResult::Completed(outcome) => {
            guard.mark_completed();
            Json(ChatCompletionResponse {
                id: format!("chatcmpl-{}", ctx.request_id),
                object: "chat.completion".to_string(),
                created: ctx.created,
                model: ctx.model_id,
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatMessage {
                        role: "assistant".to_string(),
                        content: sink.output,
                    },
                    finish_reason: outcome.finish_reason,
                }],
                usage: outcome.usage,
            })
            .into_response()
        }
        DriveResult::Failed(err) => {
            let status = map_worker_error_code(&err.code);
            error_response(status, err.message, err.code)
        }
        DriveResult::ClientDisconnected => error_response(
            StatusCode::BAD_GATEWAY,
            "client disconnected",
            "client_disconnected",
        ),
    }
}

fn handle_streaming(
    mut stream: crate::worker_client::RequestStream,
    mut processor: OutputProcessor,
    mut guard: ActiveCounterGuard,
    ctx: StreamContext,
) -> impl Stream<Item = Result<Event, Infallible>> {
    // Bounded SSE buffer propagates slow-client backpressure back to Ack emission.
    let buf_cap = ctx.stream_window.unwrap_or(16).max(1);
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(buf_cap);

    tokio::spawn(async move {
        let mut sink = SseSink {
            tx,
            ctx,
            first_chunk: true,
        };
        if let DriveResult::Completed(_) =
            drive_output_stream(&mut stream, &mut processor, &mut sink).await
        {
            guard.mark_completed();
        }
    });

    ReceiverStream::new(rx)
}

fn make_sse_chunk(
    request_id: &str,
    created: u64,
    model_id: &str,
    first_chunk: &mut bool,
    delta_text: &str,
    finish_reason: Option<String>,
) -> Event {
    let mut delta = DeltaMessage::default();
    if *first_chunk {
        delta.role = Some("assistant".to_string());
        *first_chunk = false;
    }
    if !delta_text.is_empty() {
        delta.content = Some(delta_text.to_string());
    }
    let chunk = ChatCompletionChunk {
        id: format!("chatcmpl-{request_id}"),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model_id.to_string(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta,
            finish_reason,
        }],
    };
    let payload = serde_json::to_string(&chunk).unwrap_or_default();
    Event::default().data(payload)
}

fn map_worker_error_code(code: &str) -> StatusCode {
    match code {
        "invalid_request" => StatusCode::BAD_REQUEST,
        "capacity_exhausted" => StatusCode::TOO_MANY_REQUESTS,
        "worker_disconnected" | "worker_io_error" | "protocol_error" => StatusCode::BAD_GATEWAY,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn error_response(
    status: StatusCode,
    message: impl Into<String>,
    err_type: impl Into<String>,
) -> Response {
    (status, Json(ErrorResponse::new(message, err_type))).into_response()
}
