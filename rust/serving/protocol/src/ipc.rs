//! Length-prefixed UDS wire protocol between `kestrel-gateway` and the GPU worker.

use bytes::{Buf, BufMut, BytesMut};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use thiserror::Error;

use crate::openai::ChatMessage;

/// Current wire protocol version validated during the `Hello`/`Ready` handshake.
pub const PROTOCOL_VERSION: u32 = 1;

/// Maximum single frame payload size (4 MiB) to guard against malformed lengths.
pub const MAX_FRAME_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("frame payload length {0} exceeds max {MAX_FRAME_BYTES}")]
    FrameTooLarge(usize),
    #[error("zero-length frame is invalid")]
    EmptyFrame,
    #[error("JSON codec error: {0}")]
    Json(#[from] serde_json::Error),
}

/// Logical KV page pool counters reported by the worker's `PageCoordinator`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct PageStats {
    pub total_pages: usize,
    pub active_pages: usize,
    pub pending_pages: usize,
    pub cached_pages: usize,
    pub free_pages: usize,
    pub in_flight_refs: usize,
}

/// Messages sent from the Rust gateway to the Python GPU worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GatewayToWorker {
    Hello {
        protocol_version: u32,
        conn_gen: u64,
    },
    Submit {
        conn_gen: u64,
        request_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        messages: Option<Vec<ChatMessage>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt_tokens: Option<Vec<u32>>,
        #[serde(default)]
        enable_thinking: bool,
        max_tokens: usize,
        #[serde(default)]
        temperature: f32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_p: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        top_k: Option<usize>,
        #[serde(default)]
        stop: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stream_window: Option<usize>,
    },
    Ack {
        conn_gen: u64,
        request_id: String,
        ack_seq: u64,
    },
    Cancel {
        conn_gen: u64,
        request_id: String,
        reason: String,
    },
    Ping {
        nonce: u64,
    },
    GetStats {},
}

/// Messages sent from the Python GPU worker to the Rust gateway.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerToGateway {
    Ready {
        protocol_version: u32,
        model_name: String,
        max_seq_len: usize,
        max_batch_size: usize,
        unified_pages: bool,
        prefix_cache_pages: usize,
    },
    Token {
        conn_gen: u64,
        request_id: String,
        seq: u64,
        token_id: u32,
        text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Finished {
        conn_gen: u64,
        request_id: String,
        seq: u64,
        finish_reason: String,
        final_text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error {
        conn_gen: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        code: String,
        message: String,
    },
    Stats {
        queued: usize,
        prefilling: usize,
        decoding: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        page_stats: Option<PageStats>,
    },
    Pong {
        nonce: u64,
    },
}

/// Encode a message into a big-endian `u32` length-prefixed JSON frame.
pub fn encode_frame<T: Serialize>(msg: &T) -> Result<Vec<u8>, ProtocolError> {
    let payload = serde_json::to_vec(msg)?;
    if payload.is_empty() {
        return Err(ProtocolError::EmptyFrame);
    }
    if payload.len() > MAX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge(payload.len()));
    }
    let mut out = Vec::with_capacity(4 + payload.len());
    out.put_u32(payload.len() as u32);
    out.extend_from_slice(&payload);
    Ok(out)
}

/// Decode one complete frame from a buffer if available, advancing the buffer.
pub fn decode_frame<T: DeserializeOwned>(buf: &mut BytesMut) -> Result<Option<T>, ProtocolError> {
    if buf.len() < 4 {
        return Ok(None);
    }
    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
    if len == 0 {
        return Err(ProtocolError::EmptyFrame);
    }
    if len > MAX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge(len));
    }
    if buf.len() < 4 + len {
        return Ok(None);
    }
    buf.advance(4);
    let payload = buf.split_to(len);
    let msg = serde_json::from_slice(&payload)?;
    Ok(Some(msg))
}

/// Incremental stream decoder handling partial reads and sticky back-to-back frames.
#[derive(Debug, Default)]
pub struct FrameDecoder {
    buf: BytesMut,
}

impl FrameDecoder {
    pub fn new() -> Self {
        Self {
            buf: BytesMut::with_capacity(4096),
        }
    }

    pub fn push(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    pub fn next_frame<T: DeserializeOwned>(&mut self) -> Result<Option<T>, ProtocolError> {
        decode_frame(&mut self.buf)
    }
}
