//! HTTP-independent text processing and worker transport for Kestrel.

pub mod stop;
pub mod tokenizer;

pub use stop::{StopMatchResult, StopMatcher};
