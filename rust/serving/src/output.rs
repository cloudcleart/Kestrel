//! Unified incremental output-stream processor shared by JSON and SSE responses.
//!
//! Centralizes streaming detokenization (with Python text-mode fallback),
//! suffix-aware stop-sequence matching, confirmed-token accounting, ACK
//! pacing after downstream handoff, cancel-on-stop/disconnect, and terminal
//! error synthesis.

use std::future::Future;

use kestrel_proto::Usage;

use crate::{
    stop::StopMatcher,
    tokenizer::StreamingDetokenizer,
    worker_client::{RequestEvent, RequestStream},
};

/// Terminal error produced by the worker or by an unexpected stream EOF.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputError {
    pub code: String,
    pub message: String,
}

/// Final completion metadata guaranteed to match between JSON and SSE paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputOutcome {
    pub finish_reason: String,
    pub usage: Usage,
}

/// Result of advancing [`OutputProcessor`] with one inbound [`RequestEvent`] (or EOF).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputStep {
    /// Non-terminal token processed; caller delivers `delta` downstream and then
    /// calls [`OutputProcessor::confirm_token`] together with `stream.ack(seq)`.
    Token { seq: u64, delta: String },
    /// Stream reached a clean terminal state (`Finished` or stop-sequence match).
    /// When `cancel_reason` is `Some`, the triggering token is NOT acknowledged and
    /// the worker must be cancelled with that reason.
    Finished {
        delta: String,
        outcome: OutputOutcome,
        cancel_reason: Option<&'static str>,
    },
    /// Worker emitted an error or closed before sending `Finished`.
    Error(OutputError),
}

/// Result of handing a delta or final chunk to a downstream sink (JSON or SSE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveryStatus {
    /// Downstream accepted the chunk (or bounded SSE buffer had capacity).
    Delivered,
    /// Downstream consumer closed before delivery completed.
    Disconnected,
}

/// High-level outcome of [`drive_output_stream`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriveResult {
    /// Stream completed cleanly and final output was delivered downstream.
    Completed(OutputOutcome),
    /// Worker returned an error or disconnected unexpectedly.
    Failed(OutputError),
    /// Downstream client disconnected; worker stream was cancelled.
    ClientDisconnected,
}

/// Stateful per-request processor for incremental detokenization, stop matching,
/// and confirmed-token usage accounting.
pub struct OutputProcessor {
    stop_matcher: StopMatcher,
    detokenizer: Option<StreamingDetokenizer>,
    prompt_tokens: usize,
    confirmed_tokens: usize,
    terminated: bool,
}

impl OutputProcessor {
    /// Create a new processor.
    ///
    /// When `detokenizer` is `Some`, token IDs are incrementally decoded in Rust
    /// and `Token.text` may be empty. When `None`, worker-provided `Token.text`
    /// and `Finished.final_text` are consumed directly (Python text-mode fallback).
    pub fn new(stop_matcher: StopMatcher, detokenizer: Option<StreamingDetokenizer>) -> Self {
        Self {
            stop_matcher,
            detokenizer,
            prompt_tokens: 0,
            confirmed_tokens: 0,
            terminated: false,
        }
    }

    /// Current cumulative token usage snapshot.
    pub fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.confirmed_tokens,
            total_tokens: self.prompt_tokens + self.confirmed_tokens,
        }
    }

    /// Record that a non-terminal token passed stop checking and downstream handoff.
    pub fn confirm_token(&mut self) {
        self.confirmed_tokens += 1;
    }

    /// Whether the processor has already produced a terminal step.
    pub fn is_terminated(&self) -> bool {
        self.terminated
    }

    /// Advance the state machine with the next event from [`RequestStream::next`].
    pub fn process_event(&mut self, event: Option<RequestEvent>) -> OutputStep {
        match event {
            Some(RequestEvent::Token {
                seq,
                token_id,
                text,
                prompt_tokens,
                ..
            }) => {
                self.prompt_tokens = prompt_tokens;
                let piece = match self.detokenizer.as_mut() {
                    Some(d) => d.add_token(token_id),
                    None => text,
                };
                let res = self.stop_matcher.push(&piece);
                if res.matched {
                    // Triggering token is never confirmed, excluded from usage, and triggers Cancel.
                    self.terminated = true;
                    return OutputStep::Finished {
                        delta: res.delta,
                        outcome: OutputOutcome {
                            finish_reason: "stop".to_string(),
                            usage: self.usage(),
                        },
                        cancel_reason: Some("stop_sequence"),
                    };
                }
                OutputStep::Token {
                    seq,
                    delta: res.delta,
                }
            }
            Some(RequestEvent::Finished {
                finish_reason,
                final_text,
                prompt_tokens,
                ..
            }) => {
                self.prompt_tokens = prompt_tokens;
                let trailing = match self.detokenizer.as_mut() {
                    Some(d) => d.finalize(),
                    None => final_text,
                };
                let res = self.stop_matcher.finalize(&trailing);
                self.terminated = true;
                let final_reason = if res.matched {
                    self.confirmed_tokens = self.confirmed_tokens.saturating_sub(1);
                    "stop".to_string()
                } else {
                    finish_reason
                };
                OutputStep::Finished {
                    delta: res.delta,
                    outcome: OutputOutcome {
                        finish_reason: final_reason,
                        usage: self.usage(),
                    },
                    cancel_reason: None,
                }
            }
            Some(RequestEvent::Error { code, message }) => {
                self.terminated = true;
                OutputStep::Error(OutputError { code, message })
            }
            None => {
                self.terminated = true;
                OutputStep::Error(OutputError {
                    code: "worker_disconnected".to_string(),
                    message: "worker stream terminated unexpectedly".to_string(),
                })
            }
        }
    }
}

/// Sink abstraction implemented by JSON aggregators and SSE emitters.
pub trait OutputSink {
    /// Resolves if the downstream consumer disconnects while awaiting the next worker event
    /// (for example, an SSE client closing during prefill before any token arrives).
    fn closed(&mut self) -> impl Future<Output = ()> + Send {
        std::future::pending()
    }

    /// Deliver one non-terminal text delta downstream before confirming and ACKing `seq`.
    fn on_delta(&mut self, delta: &str) -> impl Future<Output = DeliveryStatus> + Send;

    /// Deliver the final text delta and completion metadata.
    fn on_finish(
        &mut self,
        delta: &str,
        outcome: &OutputOutcome,
    ) -> impl Future<Output = DeliveryStatus> + Send;

    /// Deliver a terminal worker or disconnect error.
    fn on_error(&mut self, error: &OutputError) -> impl Future<Output = ()> + Send;
}

/// Drive a worker [`RequestStream`] through [`OutputProcessor`] into any [`OutputSink`].
///
/// Enforces identical detokenization, stop matching, confirmed-token accounting,
/// backpressure-coupled ACK emission (ACK is sent strictly after downstream handoff),
/// and cancel-on-stop / cancel-on-disconnect semantics for both JSON and SSE.
pub async fn drive_output_stream<S: OutputSink>(
    stream: &mut RequestStream,
    processor: &mut OutputProcessor,
    sink: &mut S,
) -> DriveResult {
    loop {
        let next_ev = tokio::select! {
            biased;
            _ = sink.closed() => {
                stream.cancel_now("client_disconnected");
                return DriveResult::ClientDisconnected;
            }
            ev = stream.next() => ev,
        };

        match processor.process_event(next_ev) {
            OutputStep::Token { seq, delta } => match sink.on_delta(&delta).await {
                DeliveryStatus::Delivered => {
                    // Acknowledge ONLY after stop check and bounded downstream handoff succeed.
                    processor.confirm_token();
                    stream.ack(seq);
                }
                DeliveryStatus::Disconnected => {
                    stream.cancel_now("client_disconnected");
                    return DriveResult::ClientDisconnected;
                }
            },
            OutputStep::Finished {
                delta,
                outcome,
                cancel_reason,
            } => {
                if let Some(reason) = cancel_reason {
                    stream.cancel_now(reason);
                }
                return match sink.on_finish(&delta, &outcome).await {
                    DeliveryStatus::Delivered => DriveResult::Completed(outcome),
                    DeliveryStatus::Disconnected => DriveResult::ClientDisconnected,
                };
            }
            OutputStep::Error(err) => {
                sink.on_error(&err).await;
                return DriveResult::Failed(err);
            }
        }
    }
}
