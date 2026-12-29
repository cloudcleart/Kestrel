//! Async OpenAI HTTP JSON & SSE client built on `hyper` + `tokio`.

use std::time::Duration;

use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use kestrel_proto::{ChatCompletionChunk, ChatCompletionResponse, ChatMessage};
use serde_json::json;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ClientError {
    #[error("HTTP request error: {0}")]
    Http(String),
    #[error("request timed out")]
    Timeout,
    #[error("server returned HTTP {status}: {body}")]
    ServerStatus { status: StatusCode, body: String },
    #[error("incomplete SSE stream (missing [DONE])")]
    IncompleteStream,
    #[error("invalid response JSON: {0}")]
    Json(#[from] serde_json::Error),
}

/// Configuration for calling an OpenAI-compatible `/v1/chat/completions` endpoint.
#[derive(Debug, Clone)]
pub struct OpenAiClientConfig {
    pub base_url: String,
    pub model: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub enable_thinking: bool,
    pub stream: bool,
    pub timeout: Duration,
}

/// Async client supporting both non-streaming JSON and SSE streaming completions.
#[derive(Clone)]
pub struct OpenAiClient {
    config: OpenAiClientConfig,
    http: Client<hyper_util::client::legacy::connect::HttpConnector, Full<Bytes>>,
}

impl OpenAiClient {
    pub fn new(config: OpenAiClientConfig) -> Self {
        let http = Client::builder(TokioExecutor::new()).build_http();
        Self { config, http }
    }

    pub async fn complete(&self, messages: &[ChatMessage]) -> Result<String, ClientError> {
        let (text, _usage) = self.complete_with_usage(messages).await?;
        Ok(text)
    }

    /// Complete one chat turn and return `(content, optional_usage)` when provided by the server.
    pub async fn complete_with_usage(
        &self,
        messages: &[ChatMessage],
    ) -> Result<(String, Option<kestrel_proto::Usage>), ClientError> {
        tokio::time::timeout(self.config.timeout, self.complete_inner(messages))
            .await
            .map_err(|_| ClientError::Timeout)?
    }

    async fn complete_inner(
        &self,
        messages: &[ChatMessage],
    ) -> Result<(String, Option<kestrel_proto::Usage>), ClientError> {
        let url = format!(
            "{}/v1/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let body = serde_json::to_vec(&json!({
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "enable_thinking": self.config.enable_thinking,
            "stream": self.config.stream,
        }))?;

        let req = Request::builder()
            .method(Method::POST)
            .uri(&url)
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(body)))
            .map_err(|e| ClientError::Http(e.to_string()))?;

        let resp = self
            .http
            .request(req)
            .await
            .map_err(|e| ClientError::Http(e.to_string()))?;
        let status = resp.status();
        if !status.is_success() {
            let err_bytes = resp
                .into_body()
                .collect()
                .await
                .map(|b| b.to_bytes())
                .unwrap_or_default();
            return Err(ClientError::ServerStatus {
                status,
                body: String::from_utf8_lossy(&err_bytes).into_owned(),
            });
        }

        if !self.config.stream {
            let bytes = resp
                .into_body()
                .collect()
                .await
                .map_err(|e| ClientError::Http(e.to_string()))?
                .to_bytes();
            let parsed: ChatCompletionResponse = serde_json::from_slice(&bytes)?;
            let usage = Some(parsed.usage);
            let text = parsed
                .choices
                .into_iter()
                .next()
                .map(|c| c.message.content)
                .unwrap_or_default();
            return Ok((text, usage));
        }

        // Buffer raw bytes until '\n' so multi-byte UTF-8 sequences split across
        // HTTP/TCP frames are never corrupted before decoding.
        let mut body = resp.into_body();
        let mut buf: Vec<u8> = Vec::new();
        let mut assembled = String::new();
        let mut saw_done = false;
        while let Some(frame) = body.frame().await {
            let frame = frame.map_err(|e| ClientError::Http(e.to_string()))?;
            if let Ok(data) = frame.into_data() {
                buf.extend_from_slice(&data);
                while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                    let raw_line: Vec<u8> = buf.drain(..=pos).collect();
                    let line = String::from_utf8_lossy(&raw_line);
                    let trimmed = line.trim();
                    if let Some(payload) = trimmed.strip_prefix("data: ") {
                        if payload == "[DONE]" {
                            saw_done = true;
                            break;
                        }
                        let chunk: ChatCompletionChunk = serde_json::from_str(payload)?;
                        if let Some(choice) = chunk.choices.into_iter().next() {
                            if let Some(content) = choice.delta.content {
                                assembled.push_str(&content);
                            }
                        }
                    }
                }
            }
        }
        if !saw_done {
            return Err(ClientError::IncompleteStream);
        }
        Ok((assembled, None))
    }
}
