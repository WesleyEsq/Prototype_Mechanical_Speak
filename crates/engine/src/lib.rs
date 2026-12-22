//! Pure-Rust LSP/LPC source-filter speech synthesis engine (`REQ-01`..`REQ-03`, `REQ-07`).
//!
//! Architecture: flat Model + Pipeline core (`model` -> `g2p` -> `prosody` -> `dsp` -> `synth`).
//! Outer crates (`ms_cli`, `ms_server`, `ms_ide`) own I/O, HTTP/Opus streaming, and UI.

pub mod dsp;
pub mod error;
pub mod g2p;
pub mod model;
pub mod prosody;
pub mod synth;

pub use error::EngineError;
pub use model::{
    CoarticulationParams, DiphoneEntry, Language, MannerTauMs, PhoneData, PhoneId, ProsodyOverrides,
    ProsodyParams, SpeakerParams, VoiceModel, APERIODICITY_BANDS, MAX_LSP_ORDER, MAX_MODEL_BYTES,
    MIN_LSP_ORDER, PHONE_SYMBOLS,
};
pub use synth::{PhoneEvent, UtteranceStream};
