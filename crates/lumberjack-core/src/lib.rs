//! Core library for reading MCMC trace logs and computing convergence diagnostics.
//!
//! This crate has no GUI dependencies so it can be shared by the desktop app,
//! the command-line tool, and (later) Python/R bindings.

pub mod combine;
pub mod convenience;
pub mod decimate;
pub mod diagnostics;
pub mod ecdf;
pub mod ess;
pub mod kde;
pub mod log;
pub mod splitfreq;
pub mod stats;
pub mod summary;
pub mod sumtree;
pub mod trees;

pub use log::{Burnin, ParseError, Trace, TraceLog, TraceValues};
pub use summary::{CategoricalSummary, NumericSummary};
pub use trees::TreeSample;
