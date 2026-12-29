//! HTTP-independent text processing and worker transport for Kestrel.

pub mod connection_manager;
pub mod output;
pub mod stop;
pub mod tokenizer;
pub mod worker_client;

pub use connection_manager::{
    ConnectionSnapshot, ConnectionState, ReconnectConfig, WorkerConnectionManager,
};
pub use output::{
    drive_output_stream, DeliveryStatus, DriveResult, OutputError, OutputOutcome, OutputProcessor,
    OutputSink, OutputStep,
};
pub use stop::{StopMatchResult, StopMatcher};
