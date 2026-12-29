//! HTTP-independent text processing and worker transport for Kestrel.

pub mod output;
pub mod stop;
pub mod tokenizer;
pub mod worker_client;

pub use output::{
    drive_output_stream, DeliveryStatus, DriveResult, OutputError, OutputOutcome, OutputProcessor,
    OutputSink, OutputStep,
};
pub use stop::{StopMatchResult, StopMatcher};
