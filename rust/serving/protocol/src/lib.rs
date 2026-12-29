//! OpenAI HTTP types and length-prefixed gateway/worker IPC messages.

pub mod ipc;
pub mod openai;

pub use ipc::{
    decode_frame, encode_frame, FrameDecoder, GatewayToWorker, PageStats, ProtocolError,
    WorkerToGateway, MAX_FRAME_BYTES, PROTOCOL_VERSION,
};
pub use openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ErrorResponse,
    HealthResponse, ModelsResponse, StopSequences, Usage,
};
