//! Pure-Rust LSP/LPC source-filter speech synthesis engine (`REQ-01`..`REQ-03`, `REQ-07`).
//!
//! Architecture: flat Model + Pipeline core (`model` -> `g2p` -> `prosody` -> `dsp` -> `synth`).
//! Outer crates (`ms_cli`, `ms_server`, `ms_ide`) own I/O, HTTP/Opus streaming, and UI.

use std::sync::Arc;

pub mod dsp;
pub mod error;
pub mod g2p;
pub mod model;
pub mod prosody;
pub mod synth;

pub use error::EngineError;
pub use g2p::{Boundary, G2pToken, Stress};
pub use model::{
    CoarticulationParams, DiphoneEntry, Language, MannerTauMs, PhoneData, PhoneId, PhoneManner,
    ProsodyOverrides, ProsodyParams, ProsodyStyle, RegisterParams, ResolvedPhone, SpeakerParams,
    VoiceModel, APERIODICITY_BANDS, MAX_LSP_ORDER, MAX_MODEL_BYTES, MIN_LSP_ORDER, PHONE_SYMBOLS,
};
pub use synth::{PhoneEvent, UtteranceStream};

/// End-to-end text-to-PCM synthesis entrypoint (`REQ-01`, `REQ-02`, `REQ-03`, `REQ-07`).
///
/// Normalizes UTF-8 `text`, converts to 56-phone tokens in `lang`, plans prosody/intonation,
/// and returns a pull-driven `UtteranceStream` whose `render_frame` performs zero heap allocations.
pub fn synthesize_text(
    model: Arc<VoiceModel>,
    text: &str,
    lang: Language,
    params: ProsodyParams,
) -> Result<UtteranceStream, EngineError> {
    let params = params.sanitized();
    let tokens = g2p::text_to_tokens(text, lang)?;
    let events = prosody::plan_prosody(&tokens, &model, &params);
    UtteranceStream::new(model, events, params)
}
