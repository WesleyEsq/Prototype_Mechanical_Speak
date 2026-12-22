//! Axum HTTP router and progressive Ogg Opus streaming handlers (`REQ-08`, `NFR-01`, `NFR-05`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use ms_engine::{synthesize_text, Language, ProsodyOverrides, ProsodyParams, VoiceModel};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower_http::services::{ServeDir, ServeFile};

use crate::error::ServerError;
use crate::opus::ProgressiveOggOpusEncoder;
use crate::tickets::{TicketStore, ValidatedSpeakJob, MAX_SINGLE_CACHED_STREAM_BYTES};

/// Maximum accepted UTF-8 byte length for synthesis input text (`doc/streaming-api.md` §2.4).
pub const MAX_TEXT_BYTES: usize = 4_096;
/// Bounded channel capacity between synthesis worker and HTTP response stream (backpressure).
const STREAM_CHANNEL_CAPACITY: usize = 4;
const OGG_OPUS_CONTENT_TYPE: &str = "audio/ogg; codecs=opus";

/// Optional synthesis instrumentation hooks used by deterministic async tests (zero-cost when `None`).
#[derive(Clone, Default)]
pub struct SynthesisHooks {
    pub on_frame: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    pub on_finish: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// Shared immutable voice catalog + bounded ticket/LRU store.
#[derive(Clone)]
pub struct AppState {
    voices: Arc<BTreeMap<String, Arc<VoiceModel>>>,
    tickets: Arc<TicketStore>,
    hooks: SynthesisHooks,
    serial_counter: Arc<AtomicU32>,
}

impl AppState {
    /// Builds server state from an explicit list of loaded voice models.
    #[must_use]
    pub fn from_models(models: Vec<Arc<VoiceModel>>) -> Self {
        let mut map = BTreeMap::new();
        for model in models {
            map.insert(model.voice_id.clone(), model);
        }
        Self {
            voices: Arc::new(map),
            tickets: Arc::new(TicketStore::new()),
            hooks: SynthesisHooks::default(),
            serial_counter: Arc::new(AtomicU32::new(1)),
        }
    }

    /// Loads all `*.msv.json` files from `dir` into [`AppState`].
    pub fn load_from_dir(dir: &Path) -> Result<Self, ServerError> {
        let entries = std::fs::read_dir(dir).map_err(|e| {
            ServerError::Internal(format!(
                "failed to read voices directory '{}': {e}",
                dir.display()
            ))
        })?;

        let mut paths = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|e| ServerError::Internal(e.to_string()))?;
            let path = entry.path();
            if path.is_file()
                && path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| name.ends_with(".msv.json"))
            {
                paths.push(path);
            }
        }
        paths.sort();

        let mut models = Vec::with_capacity(paths.len());
        for path in paths {
            let raw = std::fs::read_to_string(&path).map_err(|e| {
                ServerError::Internal(format!("failed to read '{}': {e}", path.display()))
            })?;
            let model = VoiceModel::from_json_str(&raw).map_err(|e| {
                ServerError::Internal(format!("invalid voice model '{}': {e}", path.display()))
            })?;
            models.push(Arc::new(model));
        }

        if models.is_empty() {
            return Err(ServerError::Internal(format!(
                "no *.msv.json voice models found in '{}'",
                dir.display()
            )));
        }

        Ok(Self::from_models(models))
    }

    /// Attaches optional synthesis instrumentation hooks (for tests/profiling).
    #[must_use]
    pub fn with_hooks(mut self, hooks: SynthesisHooks) -> Self {
        self.hooks = hooks;
        self
    }

    #[must_use]
    pub fn voices_loaded(&self) -> usize {
        self.voices.len()
    }

    fn next_serial(&self) -> u32 {
        let n = self.serial_counter.fetch_add(1, Ordering::Relaxed);
        n.wrapping_mul(0x9E37_79B1) ^ 0x4D53_504B
    }
}

/// Builds the Axum router with all `/api/*` endpoints and optional static SPA serving.
pub fn build_router(state: AppState, static_dir: Option<PathBuf>) -> Router {
    let mut router = Router::new()
        .route("/api/health", get(get_health))
        .route("/api/voices", get(get_voices))
        .route("/api/speak", post(post_speak))
        .route("/api/speak/ticket", post(post_speak_ticket))
        .route("/api/speak/stream/{ticket}", get(get_speak_stream))
        .with_state(state);

    if let Some(dir) = static_dir {
        if dir.is_dir() {
            let index = dir.join("index.html");
            let serve = ServeDir::new(&dir).not_found_service(ServeFile::new(index));
            router = router.fallback_service(serve);
        }
    }

    router
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    voices_loaded: usize,
}

async fn get_health(State(state): State<AppState>) -> impl IntoResponse {
    let mut resp = Json(HealthResponse {
        status: "ok",
        voices_loaded: state.voices_loaded(),
    })
    .into_response();
    attach_common_headers(resp.headers_mut());
    resp
}

#[derive(Serialize)]
struct VoicesResponse {
    voices: Vec<VoiceSummary>,
}

#[derive(Serialize)]
struct ResolvedVoiceParams {
    volume: f32,
    speed: f32,
    pitch_shift_semitones: f32,
    pitch_quantize: f32,
    expressiveness: f32,
    tract_warp: f32,
    clarity: f32,
    metallic_resonance: f32,
    vibrato_depth: f32,
    breathiness: f32,
}

impl From<ProsodyParams> for ResolvedVoiceParams {
    fn from(p: ProsodyParams) -> Self {
        Self {
            volume: p.volume,
            speed: p.speed,
            pitch_shift_semitones: p.pitch_shift_semitones,
            pitch_quantize: p.pitch_quantize,
            expressiveness: p.expressiveness,
            tract_warp: p.tract_warp,
            clarity: p.clarity,
            metallic_resonance: p.metallic_resonance,
            vibrato_depth: p.vibrato_depth,
            breathiness: p.breathiness,
        }
    }
}

#[derive(Serialize)]
struct VoiceSummary {
    voice_id: String,
    display_name: String,
    base_lang: &'static str,
    supported_langs: [&'static str; 3],
    ja_kanji_enabled: bool,
    sample_rate: u32,
    emotion_presets: Vec<String>,
    preset_defaults: BTreeMap<String, ResolvedVoiceParams>,
}

async fn get_voices(State(state): State<AppState>) -> impl IntoResponse {
    let voices = state
        .voices
        .values()
        .map(|m| {
            let mut preset_defaults = BTreeMap::new();
            for preset in m.emotion_presets.keys() {
                if let Ok(resolved) =
                    ProsodyParams::resolve(m, Some(preset), &ProsodyOverrides::default())
                {
                    preset_defaults.insert(preset.clone(), ResolvedVoiceParams::from(resolved));
                }
            }
            VoiceSummary {
                voice_id: m.voice_id.clone(),
                display_name: m.display_name.clone(),
                base_lang: m.base_lang.as_code(),
                supported_langs: ["en", "ja", "es"],
                ja_kanji_enabled: false,
                sample_rate: m.sample_rate,
                emotion_presets: m.emotion_presets.keys().cloned().collect(),
                preset_defaults,
            }
        })
        .collect();

    let mut resp = Json(VoicesResponse { voices }).into_response();
    attach_common_headers(resp.headers_mut());
    resp
}

#[derive(Debug, Deserialize)]
struct SpeakRequest {
    text: String,
    lang: String,
    voice_id: String,
    #[serde(default)]
    params: SpeakParams,
}

#[derive(Debug, Default, Deserialize)]
struct SpeakParams {
    emotion_preset: Option<String>,
    #[serde(flatten)]
    overrides: ProsodyOverrides,
}

#[derive(Serialize)]
struct TicketResponse {
    stream_url: String,
}

async fn post_speak(
    State(state): State<AppState>,
    payload: Result<Json<SpeakRequest>, JsonRejection>,
) -> Result<Response, ServerError> {
    let Json(req) = payload.map_err(|e| ServerError::BadRequest(e.body_text()))?;
    let job = validate_speak_request(&state, req)?;
    stream_job(&state, job, None)
}

async fn post_speak_ticket(
    State(state): State<AppState>,
    payload: Result<Json<SpeakRequest>, JsonRejection>,
) -> Result<Response, ServerError> {
    let Json(req) = payload.map_err(|e| ServerError::BadRequest(e.body_text()))?;
    let job = validate_speak_request(&state, req)?;
    let ticket = state.tickets.insert_ticket(job);
    let mut resp = Json(TicketResponse {
        stream_url: format!("/api/speak/stream/{ticket}"),
    })
    .into_response();
    attach_common_headers(resp.headers_mut());
    Ok(resp)
}

async fn get_speak_stream(
    State(state): State<AppState>,
    AxumPath(ticket): AxumPath<String>,
    headers: HeaderMap,
) -> Result<Response, ServerError> {
    // 1. If the completed stream is already in the bounded LRU cache, serve it directly
    //    with `Accept-Ranges: bytes` + HTTP Range support for replay, scrubbing, and download.
    if let Some(cached) = state.tickets.get_cached_audio(&ticket) {
        let range = headers.get(header::RANGE).and_then(|v| v.to_str().ok());
        return Ok(serve_cached_audio(cached, range));
    }

    // 2. Otherwise look up the active ticket (idempotent within 30 s TTL) and stream live.
    let job = state
        .tickets
        .get_ticket(&ticket)
        .ok_or_else(|| ServerError::NotFound(format!("unknown or expired ticket '{ticket}'")))?;

    stream_job(&state, job, Some(ticket))
}

fn validate_speak_request(
    state: &AppState,
    req: SpeakRequest,
) -> Result<ValidatedSpeakJob, ServerError> {
    if req.text.trim().is_empty() {
        return Err(ServerError::BadRequest(
            "text must not be empty".to_string(),
        ));
    }
    if req.text.len() > MAX_TEXT_BYTES {
        return Err(ServerError::BadRequest(format!(
            "text exceeds maximum length of {MAX_TEXT_BYTES} UTF-8 bytes"
        )));
    }

    let lang = Language::parse(&req.lang)?;

    let model = state
        .voices
        .get(&req.voice_id)
        .cloned()
        .ok_or_else(|| ServerError::NotFound(format!("unknown voice_id '{}'", req.voice_id)))?;

    let params = ProsodyParams::resolve(
        &model,
        req.params.emotion_preset.as_deref(),
        &req.params.overrides,
    )?;

    Ok(ValidatedSpeakJob {
        model,
        text: req.text,
        lang,
        params,
    })
}

struct FinishGuard(Option<Arc<dyn Fn() + Send + Sync>>);

impl Drop for FinishGuard {
    fn drop(&mut self) {
        if let Some(cb) = self.0.take() {
            cb();
        }
    }
}

fn stream_job(
    state: &AppState,
    job: ValidatedSpeakJob,
    cache_ticket: Option<String>,
) -> Result<Response, ServerError> {
    // Construct UtteranceStream & Opus encoder synchronously before sending HTTP 200 headers
    // so any validation/engine/codec init errors return a clean JSON error response.
    let mut stream = synthesize_text(Arc::clone(&job.model), &job.text, job.lang, job.params)?;
    let serial = state.next_serial();
    let mut encoder = ProgressiveOggOpusEncoder::new(stream.sample_rate(), serial)?;

    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(STREAM_CHANNEL_CAPACITY);
    let hooks = state.hooks.clone();
    let tickets = Arc::clone(&state.tickets);

    tokio::task::spawn_blocking(move || {
        let _finish_guard = FinishGuard(hooks.on_finish);
        let mut completed_buf = cache_ticket.as_ref().map(|_| Vec::<u8>::with_capacity(16_384));
        let mut cache_overflowed = false;

        let headers = encoder.take_header_pages();
        if let Some(buf) = completed_buf.as_mut() {
            buf.extend_from_slice(&headers);
        }
        if tx.blocking_send(Ok(Bytes::from(headers))).is_err() {
            return;
        }

        let mut frame = vec![0.0_f32; stream.frame_samples()];
        let mut frame_idx = 0usize;

        while !stream.is_finished() {
            if tx.is_closed() {
                return;
            }
            let n = stream.render_frame(&mut frame);
            if n == 0 {
                break;
            }
            if let Some(on_frame) = hooks.on_frame.as_ref() {
                on_frame(frame_idx);
            }
            frame_idx += 1;

            match encoder.push_frame(&frame[..n]) {
                Ok(Some(page)) => {
                    if let Some(buf) = completed_buf.as_mut() {
                        if !cache_overflowed
                            && buf.len().saturating_add(page.len())
                                <= MAX_SINGLE_CACHED_STREAM_BYTES
                        {
                            buf.extend_from_slice(&page);
                        } else {
                            cache_overflowed = true;
                        }
                    }
                    if tx.blocking_send(Ok(Bytes::from(page))).is_err() {
                        return;
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    let _ = tx.blocking_send(Err(std::io::Error::other(err.to_string())));
                    return;
                }
            }
        }

        if tx.is_closed() {
            return;
        }

        match encoder.finish() {
            Ok(final_pages) => {
                if let (Some(ticket_id), Some(mut buf)) = (cache_ticket, completed_buf) {
                    if !cache_overflowed
                        && buf.len().saturating_add(final_pages.len())
                            <= MAX_SINGLE_CACHED_STREAM_BYTES
                    {
                        buf.extend_from_slice(&final_pages);
                        tickets.put_cached_audio(ticket_id, Bytes::from(buf));
                    }
                }
                let _ = tx.blocking_send(Ok(Bytes::from(final_pages)));
            }
            Err(err) => {
                let _ = tx.blocking_send(Err(std::io::Error::other(err.to_string())));
            }
        }
    });

    let body = Body::from_stream(ReceiverStream::new(rx));
    let mut resp = Response::new(body);
    *resp.status_mut() = StatusCode::OK;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(OGG_OPUS_CONTENT_TYPE),
    );
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("none"));
    attach_common_headers(headers);
    Ok(resp)
}

fn serve_cached_audio(audio: Bytes, range_header: Option<&str>) -> Response {
    let total_len = audio.len();

    if let Some(range_str) = range_header {
        match parse_single_byte_range(range_str, total_len) {
            Some((start, end_inclusive)) => {
                let slice = audio.slice(start..=end_inclusive);
                let mut resp = Response::new(Body::from(slice));
                *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
                let headers = resp.headers_mut();
                headers.insert(
                    header::CONTENT_TYPE,
                    HeaderValue::from_static(OGG_OPUS_CONTENT_TYPE),
                );
                headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
                if let Ok(val) = HeaderValue::from_str(&format!(
                    "bytes {start}-{end_inclusive}/{total_len}"
                )) {
                    headers.insert(header::CONTENT_RANGE, val);
                }
                if let Ok(val) =
                    HeaderValue::from_str(&(end_inclusive - start + 1).to_string())
                {
                    headers.insert(header::CONTENT_LENGTH, val);
                }
                attach_common_headers(headers);
                return resp;
            }
            None => {
                let mut resp = Response::new(Body::empty());
                *resp.status_mut() = StatusCode::RANGE_NOT_SATISFIABLE;
                let headers = resp.headers_mut();
                if let Ok(val) = HeaderValue::from_str(&format!("bytes */{total_len}")) {
                    headers.insert(header::CONTENT_RANGE, val);
                }
                attach_common_headers(headers);
                return resp;
            }
        }
    }

    let mut resp = Response::new(Body::from(audio));
    *resp.status_mut() = StatusCode::OK;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(OGG_OPUS_CONTENT_TYPE),
    );
    headers.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    if let Ok(val) = HeaderValue::from_str(&total_len.to_string()) {
        headers.insert(header::CONTENT_LENGTH, val);
    }
    attach_common_headers(headers);
    resp
}

fn parse_single_byte_range(header_val: &str, total_len: usize) -> Option<(usize, usize)> {
    if total_len == 0 {
        return None;
    }
    let spec = header_val.trim().strip_prefix("bytes=")?;
    // Reject multi-range specs gracefully by parsing only a single range.
    if spec.contains(',') {
        return None;
    }
    let (start_str, end_str) = spec.split_once('-')?;
    if start_str.is_empty() {
        // Suffix byte range: bytes=-N
        let suffix: usize = end_str.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total_len.saturating_sub(suffix);
        return Some((start, total_len - 1));
    }
    let start: usize = start_str.parse().ok()?;
    if start >= total_len {
        return None;
    }
    let end = if end_str.is_empty() {
        total_len - 1
    } else {
        end_str.parse::<usize>().ok()?.min(total_len - 1)
    };
    if end < start {
        return None;
    }
    Some((start, end))
}

fn attach_common_headers(headers: &mut HeaderMap) {
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store"),
    );
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
}
