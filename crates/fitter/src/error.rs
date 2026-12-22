//! Typed error definitions for `ms_fitter` (`NFR-05`).

use std::fmt;

use ms_engine::EngineError;

/// Unified error type for all 5 offline voice-fitting pipeline stages.
#[derive(Debug)]
pub enum FitterError {
    Io(String),
    Json(String),
    InvalidCorpus(String),
    InvalidWav(String),
    StagePrecondition(String),
    Cancelled,
    Engine(EngineError),
}

impl fmt::Display for FitterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
            Self::Json(msg) => write!(f, "JSON error: {msg}"),
            Self::InvalidCorpus(msg) => write!(f, "invalid corpus: {msg}"),
            Self::InvalidWav(msg) => write!(f, "invalid WAV: {msg}"),
            Self::StagePrecondition(msg) => write!(f, "stage precondition failed: {msg}"),
            Self::Cancelled => write!(f, "fitting stage cancelled"),
            Self::Engine(err) => write!(f, "engine error: {err}"),
        }
    }
}

impl std::error::Error for FitterError {}

impl From<std::io::Error> for FitterError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

impl From<serde_json::Error> for FitterError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err.to_string())
    }
}

impl From<EngineError> for FitterError {
    fn from(err: EngineError) -> Self {
        Self::Engine(err)
    }
}
