//! Typed error definitions for `ms_engine` (`NFR-05`).

use std::fmt;

/// Errors returned by `ms_engine` operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    /// A `.msv.json` model payload failed parsing or validation (`NFR-02`, `NFR-05`).
    InvalidModel(String),
    /// A requested language code is not supported (`REQ-01`).
    UnsupportedLang(String),
    /// An input argument or synthesis parameter was invalid (`REQ-03`, `NFR-05`).
    InvalidParam(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidModel(msg) => write!(f, "invalid model: {msg}"),
            Self::UnsupportedLang(lang) => write!(f, "unsupported language: {lang}"),
            Self::InvalidParam(msg) => write!(f, "invalid parameter: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {}
