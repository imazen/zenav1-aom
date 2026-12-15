//! `zenav1-aom` — a pure-Rust AV1 codec tested against libaom v3.15.3.
//!
//! This is a thin facade that re-exports the workspace's decoder and encoder as
//! a single dependency:
//!
//! - [`decode`] — the AV1 decoder (feature `decode`, enabled by default).
//! - [`encode`] — the AV1 encoder (feature `encode`, enabled by default).
//!   Its self-contained still-image entry point is
//!   `encode::key_frame::encode_key_frame(planes, cfg)`, which returns a
//!   complete AV1 temporal unit (temporal delimiter + sequence header +
//!   `OBU_FRAME`) with no C libaom anywhere in the path. See that module's
//!   docs for the gated envelope and the axes that are not wired yet.
//!
//! Size-sensitive consumers can build a decode-only stack with
//! `default-features = false, features = ["decode"]` — the encoder crate is then
//! never compiled.
//!
//! ```toml
//! # decoder + encoder (default)
//! zenav1-aom = "0.2.0"
//! # decoder only (wasm / size-sensitive)
//! zenav1-aom = { version = "0.2.0", default-features = false, features = ["decode"] }
//! ```
#![forbid(unsafe_code)]

#[cfg(feature = "decode")]
pub use aom_decode as decode;

#[cfg(feature = "encode")]
pub use aom_encode as encode;
