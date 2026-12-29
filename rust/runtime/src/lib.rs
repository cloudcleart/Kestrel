//! Pure-Rust scheduling, KV page allocation and prefix caching with optional PyO3 bindings.

pub mod allocator;

pub use allocator::{OutOfPages, PageAllocator, PageStats};
