//! Pure-Rust headless backend for the Mechanical_Speak Phase 4 Voice Authoring IDE
//! (`REQ-04`, `REQ-05`, `REQ-06`, `NFR-04`, `NFR-05`, `NFR-06`).
//!
//! Exposes the exact 8 IPC command contracts specified in `doc/ide-studio.md` without
//! depending on Tauri/WebKitGTK, so the entire fitting -> inspection -> edit -> audition ->
//! export workflow is integration-tested offline with zero windowing stack required.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use ms_engine::{
    synthesize_text, Language, PhoneData, ProsodyOverrides, ProsodyParams, SpeakerParams,
    VoiceModel, MAX_MODEL_BYTES,
};
use ms_fitter::align::{run_stage2, AlignedSegment, Stage2Segments};
use ms_fitter::analyze::{load_stage3_features, run_stage3_with_options, DEFAULT_PREEMPH};
use ms_fitter::corpus::{
    fnv1a_hex, load_corpus, load_or_init_project_meta, read_f32_cache, run_stage1,
    save_project_meta, ConditionedClip, CorpusManifest, Stage1Manifest,
};
use ms_fitter::export::{audit_model, run_stage5};
use ms_fitter::fit::run_stage4;
use ms_fitter::FitterError;
use serde::{Deserialize, Serialize};

pub mod inspector;
pub use inspector::{
    compute_spectrogram_u8, compute_waveform_peaks, encode_pcm_f32le, frames_to_overlays,
    ClipInspectorDto, FrameOverlayDto,
};

/// Typed IPC error payload returned by all IDE commands (`doc/ide-studio.md` §4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdeErrorDto {
    pub code: String,
    pub message: String,
}

impl IdeErrorDto {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }
}

impl From<FitterError> for IdeErrorDto {
    fn from(err: FitterError) -> Self {
        let code = match err {
            FitterError::Cancelled => "cancelled",
            FitterError::StagePrecondition(_) => "stage_precondition",
            FitterError::InvalidCorpus(_) => "invalid_corpus",
            FitterError::InvalidWav(_) => "invalid_wav",
            _ => "fitter_error",
        };
        Self::new(code, err.to_string())
    }
}

/// Lifecycle badge for each of the 5 pipeline stages in the IDE stepper rail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StageStatus {
    Locked,
    Ready,
    Stale,
    Running,
    Done,
}

/// Display descriptor for a single pipeline stage (`1..=5`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageStateDto {
    pub stage: u8,
    pub label: String,
    pub status: StageStatus,
    pub hash: Option<String>,
}

/// Progress message streamed during `run_fitting_stage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageProgress {
    pub stage: u8,
    pub percent: f32,
    pub message: String,
    pub current_clip: Option<String>,
    pub lsd_db: Option<f32>,
}

/// Compact summary of the currently opened voice model inside the IDE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSummaryDto {
    pub voice_id: String,
    pub display_name: String,
    pub base_lang: Language,
    pub sample_rate: u32,
    pub lsp_order: usize,
    pub observed_phones: usize,
    pub total_phones: usize,
    pub diphone_count: usize,
    pub speaker: SpeakerParams,
    pub emotion_presets: Vec<String>,
    pub observed_symbols: Vec<String>,
}

impl ModelSummaryDto {
    fn from_model(m: &VoiceModel) -> Self {
        let observed_symbols: Vec<String> = m
            .phones
            .iter()
            .filter(|(_, p)| p.observed)
            .map(|(k, _)| k.clone())
            .collect();
        Self {
            voice_id: m.voice_id.clone(),
            display_name: m.display_name.clone(),
            base_lang: m.base_lang,
            sample_rate: m.sample_rate,
            lsp_order: m.lsp_order,
            observed_phones: observed_symbols.len(),
            total_phones: m.phones.len(),
            diphone_count: m.coarticulation.diphones.len(),
            speaker: m.speaker.clone(),
            emotion_presets: m.emotion_presets.keys().cloned().collect(),
            observed_symbols,
        }
    }
}

/// Full project state snapshot returned by `open_or_create_project` and mutations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectStateDto {
    pub project_dir: String,
    pub voice_id: String,
    pub display_name: String,
    pub base_lang: Language,
    pub sample_rate: u32,
    pub lsp_order: usize,
    pub has_corpus: bool,
    pub clips: Vec<ConditionedClip>,
    pub clip_ids: Vec<String>,
    pub stages: Vec<StageStateDto>,
    pub model: Option<ModelSummaryDto>,
}

/// Input arguments for `open_or_create_project`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenProjectRequest {
    pub project_dir: String,
    #[serde(default)]
    pub corpus_path: Option<String>,
    pub base_lang: Language,
    #[serde(default)]
    pub voice_id: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
}

/// Output summary returned after a fitting stage completes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageSummaryDto {
    pub stage: u8,
    pub message: String,
    pub lsd_db: Option<f32>,
    pub observed_phones: Option<usize>,
    pub bytes_written: Option<usize>,
    pub project_state: ProjectStateDto,
}

/// Optional phone parameter patch for `update_model_params`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhoneParamPatch {
    pub symbol: String,
    pub data: PhoneData,
}

/// Partial edits sent by `update_model_params` (Step 4 timbre sliders / phone / preset editor).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelParamPatch {
    #[serde(default)]
    pub speaker: Option<SpeakerParams>,
    #[serde(default)]
    pub metallic_resonance: Option<f32>,
    #[serde(default)]
    pub clarity: Option<f32>,
    #[serde(default)]
    pub pitch_quantize: Option<f32>,
    #[serde(default)]
    pub expressiveness: Option<f32>,
    #[serde(default)]
    pub tract_warp: Option<f32>,
    #[serde(default)]
    pub phone: Option<PhoneParamPatch>,
    #[serde(default)]
    pub preset_name: Option<String>,
    #[serde(default)]
    pub preset_overrides: Option<ProsodyOverrides>,
}

/// Audit + export result returned by `export_voice_model`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportResultDto {
    pub output_path: String,
    pub bytes_written: usize,
    pub observed_phones: usize,
    pub total_phones: usize,
    pub en_rms: f32,
    pub ja_rms: f32,
    pub es_rms: f32,
    pub peak: f32,
}

struct ActiveProject {
    project_dir: PathBuf,
    voice_id: String,
    display_name: String,
    base_lang: Language,
    sample_rate: u32,
    lsp_order: usize,
    stale_from_stage: Option<u8>,
    model: Option<Arc<VoiceModel>>,
}

/// Thread-safe stateful session backing both headless tests and Tauri v2 IPC commands.
pub struct IdeSession {
    project: Mutex<Option<ActiveProject>>,
    cancel_flag: Arc<AtomicBool>,
}

impl Default for IdeSession {
    fn default() -> Self {
        Self::new()
    }
}

impl IdeSession {
    /// Creates an empty IDE session with no project opened yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            project: Mutex::new(None),
            cancel_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Returns a clone of the shared cancellation flag (for Tauri async tasks).
    #[must_use]
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_flag)
    }

    /// Sets the atomic cancel flag checked before/between fitting stages.
    pub fn cancel_fitting_stage(&self) {
        self.cancel_flag.store(true, Ordering::Release);
    }

    /// Opens an existing project directory or initializes a new one, optionally copying
    /// an external `corpus.json` into the project root (without modifying raw WAVs).
    pub fn open_or_create_project(
        &self,
        req: OpenProjectRequest,
    ) -> Result<ProjectStateDto, IdeErrorDto> {
        let project_dir = PathBuf::from(req.project_dir.trim());
        if project_dir.as_os_str().is_empty() {
            return Err(IdeErrorDto::new("invalid_path", "project_dir must not be empty"));
        }
        fs::create_dir_all(&project_dir)
            .map_err(|e| IdeErrorDto::new("io_error", format!("failed to create project dir: {e}")))?;

        let target_corpus = project_dir.join("corpus.json");
        if let Some(src_raw) = req.corpus_path.as_deref() {
            let src = PathBuf::from(src_raw.trim());
            if src != target_corpus {
                let contents = fs::read_to_string(&src).map_err(|e| {
                    IdeErrorDto::new("invalid_corpus", format!("failed to read corpus '{}': {e}", src.display()))
                })?;
                // Validate JSON structure before saving inside project_dir.
                let parsed: CorpusManifest = serde_json::from_str(&contents).map_err(|e| {
                    IdeErrorDto::new("invalid_corpus", format!("invalid corpus JSON: {e}"))
                })?;
                ms_fitter::corpus::validate_corpus_manifest(&parsed)?;
                fs::write(&target_corpus, &contents).map_err(|e| {
                    IdeErrorDto::new("io_error", format!("failed to write project corpus.json: {e}"))
                })?;
            }
        }

        let slug = project_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("voice")
            .to_owned();
        let voice_id = req.voice_id.unwrap_or_else(|| format!("{slug}_v1"));
        let display_name = req.display_name.unwrap_or_else(|| slug.replace('_', " "));

        let (base_lang, sample_rate) = if let Ok((corpus, _)) = load_corpus(&project_dir) {
            (corpus.base_lang, corpus.sample_rate)
        } else {
            (req.base_lang, 24_000)
        };
        let meta = load_or_init_project_meta(&project_dir, base_lang, sample_rate);

        let model = load_stage4_model(&project_dir).map(Arc::new);
        let active = ActiveProject {
            project_dir,
            voice_id,
            display_name,
            base_lang: meta.base_lang,
            sample_rate: meta.sample_rate,
            lsp_order: meta.lsp_order,
            stale_from_stage: None,
            model,
        };
        let state = build_project_state(&active);
        *self
            .project
            .lock()
            .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))? = Some(active);
        Ok(state)
    }

    /// Executes fitting stage `1..=5`, emitting progress snapshots via `on_progress`.
    pub fn run_fitting_stage<F>(
        &self,
        stage: u8,
        mut on_progress: F,
    ) -> Result<StageSummaryDto, IdeErrorDto>
    where
        F: FnMut(StageProgress),
    {
        if !(1..=5).contains(&stage) {
            return Err(IdeErrorDto::new(
                "invalid_stage",
                format!("stage must be in 1..=5, got {stage}"),
            ));
        }

        let (project_dir, voice_id, display_name, lsp_order) = {
            let guard = self
                .project
                .lock()
                .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))?;
            let proj = guard
                .as_ref()
                .ok_or_else(|| IdeErrorDto::new("no_project", "open or create a project first"))?;
            (
                proj.project_dir.clone(),
                proj.voice_id.clone(),
                proj.display_name.clone(),
                proj.lsp_order,
            )
        };

        if self.cancel_flag.swap(false, Ordering::AcqRel) {
            return Err(IdeErrorDto::new("cancelled", "fitting stage cancelled"));
        }

        on_progress(StageProgress {
            stage,
            percent: 5.0,
            message: format!("Starting stage {stage}..."),
            current_clip: None,
            lsd_db: None,
        });

        let (message, lsd_db, observed_phones, bytes_written, new_model) = match stage {
            1 => {
                let s1 = run_stage1(&project_dir)?;
                let count = s1.clips.len();
                on_progress(StageProgress {
                    stage,
                    percent: 100.0,
                    message: format!("Validated and conditioned {count} clips"),
                    current_clip: s1.clips.last().map(|c| c.id.clone()),
                    lsd_db: None,
                });
                (format!("Stage 1 done ({count} clips)"), None, None, None, None)
            }
            2 => {
                let s2 = run_stage2(&project_dir)?;
                let count = s2.clips.len();
                on_progress(StageProgress {
                    stage,
                    percent: 100.0,
                    message: format!("Refined boundaries for {count} clips"),
                    current_clip: s2.clips.last().map(|c| c.id.clone()),
                    lsd_db: None,
                });
                (format!("Stage 2 done ({count} clips)"), None, None, None, None)
            }
            3 => {
                let s3 = run_stage3_with_options(&project_dir, DEFAULT_PREEMPH, Some(lsp_order))?;
                let frames: usize = s3.clips.iter().map(|c| c.frames.len()).sum();
                on_progress(StageProgress {
                    stage,
                    percent: 100.0,
                    message: format!("Extracted {frames} feature frames"),
                    current_clip: s3.clips.last().map(|c| c.id.clone()),
                    lsd_db: None,
                });
                (format!("Stage 3 done ({frames} frames)"), None, None, None, None)
            }
            4 => {
                let s4 = run_stage4(&project_dir, &voice_id, &display_name)?;
                on_progress(StageProgress {
                    stage,
                    percent: 100.0,
                    message: format!(
                        "Fitted {}/56 phones (mean vowel LSD {:.2} dB)",
                        s4.observed_phones, s4.mean_vowel_lsd_db
                    ),
                    current_clip: None,
                    lsd_db: Some(s4.mean_vowel_lsd_db),
                });
                (
                    format!("Stage 4 done ({} observed phones)", s4.observed_phones),
                    Some(s4.mean_vowel_lsd_db),
                    Some(s4.observed_phones),
                    None,
                    Some(Arc::new(s4.model)),
                )
            }
            5 => {
                let rep = run_stage5(&project_dir)?;
                on_progress(StageProgress {
                    stage,
                    percent: 100.0,
                    message: format!("Exported {} bytes", rep.bytes_written),
                    current_clip: None,
                    lsd_db: None,
                });
                (
                    format!("Stage 5 done ({})", rep.output_path.display()),
                    None,
                    Some(rep.observed_phones),
                    Some(rep.bytes_written),
                    load_stage4_model(&project_dir).map(Arc::new),
                )
            }
            _ => unreachable!(),
        };

        let mut guard = self
            .project
            .lock()
            .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))?;
        let proj = guard
            .as_mut()
            .ok_or_else(|| IdeErrorDto::new("no_project", "project closed during run"))?;
        if let Some(m) = new_model {
            proj.model = Some(m);
        }
        if proj.stale_from_stage.is_some_and(|s| s <= stage) {
            proj.stale_from_stage = if stage < 5 { Some(stage + 1) } else { None };
        }
        let project_state = build_project_state(proj);

        Ok(StageSummaryDto {
            stage,
            message,
            lsd_db,
            observed_phones,
            bytes_written,
            project_state,
        })
    }

    /// Returns static Canvas 2D spectrogram tile, waveform envelope, segments, F0/LSP overlay,
    /// and reference PCM bytes for `clip_id`.
    pub fn get_clip_inspector_data(&self, clip_id: &str) -> Result<ClipInspectorDto, IdeErrorDto> {
        let project_dir = {
            let guard = self
                .project
                .lock()
                .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))?;
            guard
                .as_ref()
                .ok_or_else(|| IdeErrorDto::new("no_project", "open a project first"))?
                .project_dir
                .clone()
        };

        let stage1: Stage1Manifest = serde_json::from_str(
            &fs::read_to_string(project_dir.join("stage1_manifest.json")).map_err(|_| {
                IdeErrorDto::new("stage_precondition", "run Stage 1 before inspecting clips")
            })?,
        )
        .map_err(|e| IdeErrorDto::new("io_error", e.to_string()))?;

        let clip = stage1
            .clips
            .iter()
            .find(|c| c.id == clip_id)
            .ok_or_else(|| IdeErrorDto::new("not_found", format!("unknown clip '{clip_id}'")))?;

        let pcm = read_f32_cache(&project_dir.join(&clip.cache_path))?;
        let (spec_frames, spec_bins, max_freq_hz, spec_u8) =
            compute_spectrogram_u8(&pcm, clip.sample_rate);
        let waveform_peaks = compute_waveform_peaks(&pcm, 640);
        let reference_pcm_f32le = encode_pcm_f32le(&pcm);

        let segments = load_stage2_segments(&project_dir)
            .and_then(|s2| s2.clips.into_iter().find(|c| c.id == clip_id))
            .map(|c| c.segments)
            .unwrap_or_default();

        let frames = load_stage3_features(&project_dir)
            .ok()
            .and_then(|s3| s3.clips.into_iter().find(|c| c.id == clip_id))
            .map(|c| frames_to_overlays(&c.frames, clip.sample_rate, max_freq_hz))
            .unwrap_or_default();

        Ok(ClipInspectorDto {
            clip_id: clip.id.clone(),
            sample_rate: clip.sample_rate,
            duration_ms: clip.duration_ms,
            spec_frames,
            spec_bins,
            max_freq_hz,
            spec_u8,
            waveform_peaks,
            segments,
            frames,
            reference_pcm_f32le,
        })
    }

    /// Persists edited segment boundaries with `user_locked = true` and marks Stages `>= 3` stale.
    pub fn save_segment_override(
        &self,
        clip_id: &str,
        mut segments: Vec<AlignedSegment>,
    ) -> Result<ProjectStateDto, IdeErrorDto> {
        if segments.is_empty() {
            return Err(IdeErrorDto::new("invalid_segments", "segments must not be empty"));
        }
        for seg in &mut segments {
            if !seg.onset_ms.is_finite()
                || !seg.steady_start_ms.is_finite()
                || !seg.steady_end_ms.is_finite()
                || !seg.release_ms.is_finite()
                || seg.onset_ms < 0.0
                || seg.steady_start_ms < seg.onset_ms
                || seg.steady_end_ms < seg.steady_start_ms
                || seg.release_ms < seg.steady_end_ms
            {
                return Err(IdeErrorDto::new(
                    "invalid_segments",
                    format!("invalid segment ordering for phone '{}'", seg.phone),
                ));
            }
            seg.user_locked = true;
        }

        let mut guard = self
            .project
            .lock()
            .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))?;
        let proj = guard
            .as_mut()
            .ok_or_else(|| IdeErrorDto::new("no_project", "open a project first"))?;

        let s2_path = proj.project_dir.join("stage2_segments.json");
        let mut s2: Stage2Segments = serde_json::from_str(
            &fs::read_to_string(&s2_path).map_err(|_| {
                IdeErrorDto::new("stage_precondition", "run Stage 2 before saving segment edits")
            })?,
        )
        .map_err(|e| IdeErrorDto::new("io_error", e.to_string()))?;

        let clip_entry = s2
            .clips
            .iter_mut()
            .find(|c| c.id == clip_id)
            .ok_or_else(|| IdeErrorDto::new("not_found", format!("unknown clip '{clip_id}'")))?;
        clip_entry.segments = segments;

        let serialized = serde_json::to_string_pretty(&s2)
            .map_err(|e| IdeErrorDto::new("io_error", e.to_string()))?;
        fs::write(&s2_path, &serialized)
            .map_err(|e| IdeErrorDto::new("io_error", e.to_string()))?;

        // Update Stage 2 hash and invalidate Stages 3..=5.
        let mut meta = load_or_init_project_meta(&proj.project_dir, proj.base_lang, proj.sample_rate);
        meta.record_stage(2, fnv1a_hex(serialized.as_bytes()));
        save_project_meta(&proj.project_dir, &meta)?;
        proj.stale_from_stage = Some(3);

        Ok(build_project_state(proj))
    }

    /// Updates in-memory and on-disk `stage4_model.msv.json` speaker, phone, or preset settings.
    pub fn update_model_params(&self, patch: ModelParamPatch) -> Result<ModelSummaryDto, IdeErrorDto> {
        let mut guard = self
            .project
            .lock()
            .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))?;
        let proj = guard
            .as_mut()
            .ok_or_else(|| IdeErrorDto::new("no_project", "open a project first"))?;

        let mut model = proj
            .model
            .as_deref()
            .cloned()
            .or_else(|| load_stage4_model(&proj.project_dir))
            .ok_or_else(|| {
                IdeErrorDto::new("stage_precondition", "run Stage 4 before editing model parameters")
            })?;

        if let Some(spk) = patch.speaker {
            model.speaker = spk;
        }
        if let Some(v) = patch.metallic_resonance {
            model.speaker.default_metallic_resonance = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.clarity {
            model.speaker.default_clarity = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.pitch_quantize {
            model.speaker.default_pitch_quantize = v.clamp(0.0, 1.0);
        }
        if let Some(v) = patch.expressiveness {
            model.speaker.default_expressiveness = v.clamp(0.0, 2.0);
        }
        if let Some(v) = patch.tract_warp {
            model.speaker.tract_warp = v.clamp(-0.35, 0.35);
        }
        if let Some(ph) = patch.phone {
            model.phones.insert(ph.symbol, ph.data);
        }
        if let (Some(name), Some(ov)) = (patch.preset_name, patch.preset_overrides) {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Err(IdeErrorDto::new("invalid_param", "preset name must not be empty"));
            }
            model.emotion_presets.insert(trimmed.to_owned(), ov);
        }

        model
            .validate()
            .map_err(|e| IdeErrorDto::new("invalid_model", e.to_string()))?;

        let json = model
            .to_json_pretty()
            .map_err(|e| IdeErrorDto::new("invalid_model", e.to_string()))?;
        fs::write(proj.project_dir.join("stage4_model.msv.json"), &json)
            .map_err(|e| IdeErrorDto::new("io_error", e.to_string()))?;

        let summary = ModelSummaryDto::from_model(&model);
        proj.model = Some(Arc::new(model));
        Ok(summary)
    }

    /// Synthesizes live audition audio directly to raw mono `f32le` PCM bytes (zero temp WAVs).
    pub fn audition_synthesize(
        &self,
        text: &str,
        lang: Language,
        params: ProsodyParams,
    ) -> Result<Vec<u8>, IdeErrorDto> {
        let model = {
            let guard = self
                .project
                .lock()
                .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))?;
            let proj = guard
                .as_ref()
                .ok_or_else(|| IdeErrorDto::new("no_project", "open a project first"))?;
            proj.model
                .clone()
                .or_else(|| load_stage4_model(&proj.project_dir).map(Arc::new))
                .ok_or_else(|| {
                    IdeErrorDto::new("stage_precondition", "run Stage 4 before auditioning")
                })?
        };

        let mut stream = synthesize_text(model, text, lang, params)
            .map_err(|e| IdeErrorDto::new("synth_error", e.to_string()))?;
        let mut frame = vec![0.0_f32; stream.frame_samples()];
        let mut pcm = Vec::with_capacity(stream.sample_rate() as usize);
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            if n == 0 {
                break;
            }
            pcm.extend_from_slice(&frame[..n]);
        }
        Ok(encode_pcm_f32le(&pcm))
    }

    /// Audits the current model in `en`/`ja`/`es` and writes standalone audio-free `.msv.json`.
    pub fn export_voice_model(&self, output_path: &str) -> Result<ExportResultDto, IdeErrorDto> {
        let model = {
            let guard = self
                .project
                .lock()
                .map_err(|_| IdeErrorDto::new("lock_error", "session mutex poisoned"))?;
            let proj = guard
                .as_ref()
                .ok_or_else(|| IdeErrorDto::new("no_project", "open a project first"))?;
            proj.model
                .as_deref()
                .cloned()
                .or_else(|| load_stage4_model(&proj.project_dir))
                .ok_or_else(|| {
                    IdeErrorDto::new("stage_precondition", "run Stage 4 before exporting")
                })?
        };

        let (en_rms, ja_rms, es_rms, peak) = audit_model(&model)?;
        let json = serde_json::to_string_pretty(&model)
            .map_err(|e| IdeErrorDto::new("invalid_model", e.to_string()))?;
        if json.len() > MAX_MODEL_BYTES {
            return Err(IdeErrorDto::new(
                "model_too_large",
                format!("exported model exceeds {MAX_MODEL_BYTES} bytes"),
            ));
        }

        let out = PathBuf::from(output_path.trim());
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| IdeErrorDto::new("io_error", e.to_string()))?;
            }
        }
        fs::write(&out, &json).map_err(|e| IdeErrorDto::new("io_error", e.to_string()))?;

        let observed_phones = model.phones.values().filter(|p| p.observed).count();
        Ok(ExportResultDto {
            output_path: out.to_string_lossy().into_owned(),
            bytes_written: json.len(),
            observed_phones,
            total_phones: model.phones.len(),
            en_rms,
            ja_rms,
            es_rms,
            peak,
        })
    }
}

fn load_stage4_model(project_dir: &Path) -> Option<VoiceModel> {
    let raw = fs::read_to_string(project_dir.join("stage4_model.msv.json")).ok()?;
    VoiceModel::from_json_str(&raw).ok()
}

fn load_stage2_segments(project_dir: &Path) -> Option<Stage2Segments> {
    let raw = fs::read_to_string(project_dir.join("stage2_segments.json")).ok()?;
    serde_json::from_str(&raw).ok()
}

fn build_project_state(proj: &ActiveProject) -> ProjectStateDto {
    let has_corpus = proj.project_dir.join("corpus.json").is_file();
    let meta = load_or_init_project_meta(&proj.project_dir, proj.base_lang, proj.sample_rate);
    let clips = fs::read_to_string(proj.project_dir.join("stage1_manifest.json"))
        .ok()
        .and_then(|raw| serde_json::from_str::<Stage1Manifest>(&raw).ok())
        .map(|s1| s1.clips)
        .unwrap_or_default();
    let clip_ids: Vec<String> = if !clips.is_empty() {
        clips.iter().map(|c| c.id.clone()).collect()
    } else {
        load_corpus(&proj.project_dir)
            .map(|(c, _)| c.clips.into_iter().map(|cl| cl.id).collect())
            .unwrap_or_default()
    };

    const LABELS: [&str; 5] = [
        "1. Native Corpus",
        "2. Alignment",
        "3. Envelope & AP",
        "4. Timbre Fit",
        "5. Presets & Export",
    ];

    let mut stages = Vec::with_capacity(5);
    for idx in 0..5 {
        let stage_num = (idx + 1) as u8;
        let hash = meta.stage_hashes[idx].clone();
        let prev_done = idx == 0 || meta.stage_hashes[idx - 1].is_some();

        let status = if proj.stale_from_stage.is_some_and(|s| stage_num >= s) {
            StageStatus::Stale
        } else if hash.is_some() {
            StageStatus::Done
        } else if (stage_num == 1 && has_corpus) || (stage_num > 1 && prev_done) {
            StageStatus::Ready
        } else {
            StageStatus::Locked
        };

        stages.push(StageStateDto {
            stage: stage_num,
            label: LABELS[idx].to_owned(),
            status,
            hash,
        });
    }

    ProjectStateDto {
        project_dir: proj.project_dir.to_string_lossy().into_owned(),
        voice_id: proj.voice_id.clone(),
        display_name: proj.display_name.clone(),
        base_lang: proj.base_lang,
        sample_rate: proj.sample_rate,
        lsp_order: proj.lsp_order,
        has_corpus,
        clips,
        clip_ids,
        stages,
        model: proj.model.as_deref().map(ModelSummaryDto::from_model),
    }
}
