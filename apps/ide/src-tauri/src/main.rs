//! Thin Tauri v2 desktop wrapper around `ms_ide_core` (`REQ-06`, `NFR-03`).
//!
//! All fitting, inspection, model editing, synthesis, and export logic lives in
//! `ms_ide_core` so headless integration tests run offline without WebKitGTK.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Arc;

use ms_engine::{Language, ProsodyOverrides, ProsodyParams};
use ms_fitter::align::AlignedSegment;
use ms_ide_core::{
    ClipInspectorDto, ExportResultDto, IdeErrorDto, IdeSession, ModelParamPatch,
    OpenProjectRequest, ProjectStateDto, StageProgress, StageSummaryDto,
};
use serde::Deserialize;
use tauri::ipc::{Channel, Response};
use tauri::State;

struct IdeState(Arc<IdeSession>);

#[derive(Debug, Default, Deserialize)]
struct AuditionParamsDto {
    emotion_preset: Option<String>,
    #[serde(flatten)]
    overrides: ProsodyOverrides,
}

#[tauri::command]
fn open_or_create_project(
    state: State<'_, IdeState>,
    req: OpenProjectRequest,
) -> Result<ProjectStateDto, IdeErrorDto> {
    state.0.open_or_create_project(req)
}

#[tauri::command]
async fn run_fitting_stage(
    state: State<'_, IdeState>,
    stage: u8,
    on_progress: Channel<StageProgress>,
) -> Result<StageSummaryDto, IdeErrorDto> {
    let session = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        session.run_fitting_stage(stage, move |progress| {
            let _ = on_progress.send(progress);
        })
    })
    .await
    .map_err(|e| IdeErrorDto::new("task_join_error", e.to_string()))?
}

#[tauri::command]
fn cancel_fitting_stage(state: State<'_, IdeState>) {
    state.0.cancel_fitting_stage();
}

#[tauri::command]
async fn get_clip_inspector_data(
    state: State<'_, IdeState>,
    clip_id: String,
) -> Result<ClipInspectorDto, IdeErrorDto> {
    let session = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || session.get_clip_inspector_data(&clip_id))
        .await
        .map_err(|e| IdeErrorDto::new("task_join_error", e.to_string()))?
}

#[tauri::command]
fn save_segment_override(
    state: State<'_, IdeState>,
    clip_id: String,
    segments: Vec<AlignedSegment>,
) -> Result<ProjectStateDto, IdeErrorDto> {
    state.0.save_segment_override(&clip_id, segments)
}

#[tauri::command]
fn update_model_params(
    state: State<'_, IdeState>,
    patch: ModelParamPatch,
) -> Result<ms_ide_core::ModelSummaryDto, IdeErrorDto> {
    state.0.update_model_params(patch)
}

#[tauri::command]
fn audition_synthesize(
    state: State<'_, IdeState>,
    text: String,
    lang: Language,
    params: AuditionParamsDto,
) -> Result<Response, IdeErrorDto> {
    let resolved = ProsodyParams {
        emotion_preset: params.emotion_preset,
        pitch_shift_semitones: params.overrides.pitch_shift_semitones.unwrap_or(0.0),
        pitch_quantize: params.overrides.pitch_quantize.unwrap_or(0.08),
        expressiveness: params.overrides.expressiveness.unwrap_or(1.0),
        speed: params.overrides.speed.unwrap_or(1.0),
        volume: params.overrides.volume.unwrap_or(1.0),
        vibrato_depth: params.overrides.vibrato_depth.unwrap_or(0.0),
        vibrato_rate_hz: params.overrides.vibrato_rate_hz.unwrap_or(5.5),
        jitter: params.overrides.jitter.unwrap_or(0.0),
        shimmer: params.overrides.shimmer.unwrap_or(0.0),
        breathiness: params.overrides.breathiness.unwrap_or(0.02),
        tract_warp: params.overrides.tract_warp.unwrap_or(0.0),
        clarity: params.overrides.clarity.unwrap_or(0.68),
        metallic_resonance: params.overrides.metallic_resonance.unwrap_or(0.24),
    }
    .sanitized();

    let bytes = state.0.audition_synthesize(&text, lang, resolved)?;
    Ok(Response::new(bytes))
}

#[tauri::command]
fn export_voice_model(
    state: State<'_, IdeState>,
    output_path: String,
) -> Result<ExportResultDto, IdeErrorDto> {
    state.0.export_voice_model(&output_path)
}

fn main() {
    tauri::Builder::default()
        .manage(IdeState(Arc::new(IdeSession::new())))
        .invoke_handler(tauri::generate_handler![
            open_or_create_project,
            run_fitting_stage,
            cancel_fitting_stage,
            get_clip_inspector_data,
            save_segment_override,
            update_model_params,
            audition_synthesize,
            export_voice_model,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Mechanical_Speak Studio");
}
