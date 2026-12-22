//! Headless integration tests for `ms_ide_core` covering the full Phase 4 IDE workflow:
//! `open_or_create_project -> run_fitting_stage(1..=5) -> get_clip_inspector_data ->
//! save_segment_override -> update_model_params -> audition_synthesize -> export_voice_model`
//! (`REQ-04`, `REQ-05`, `REQ-06`, `NFR-04`, `NFR-05`, `NFR-06`).

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use ms_engine::{
    Language, PhoneEvent, PhoneId, ProsodyOverrides, ProsodyParams, UtteranceStream, VoiceModel,
};
use ms_fitter::corpus::{write_pcm16_wav, CorpusClip, CorpusManifest, CorpusSegment};
use ms_ide_core::{
    IdeErrorDto, IdeSession, ModelParamPatch, OpenProjectRequest, StageProgress, StageStatus,
};

const STARTER_MODEL_JSON: &str = include_str!("../../../voices/mech_starter.msv.json");

fn make_temp_project_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ms_ide_core_{tag}_{nanos}"));
    fs::create_dir_all(dir.join("wav")).expect("create temp project dir");
    dir
}

fn write_synthetic_corpus(dir: &PathBuf) -> PathBuf {
    let model = Arc::new(VoiceModel::from_json_str(STARTER_MODEL_JSON).expect("starter model"));
    let params = ProsodyParams::from_speaker(&model.speaker);
    let specs: [(&str, &[(&str, f32)]); 5] = [
        ("v_a", &[("SIL", 30.0), ("a", 200.0), ("SIL", 30.0)]),
        ("v_i", &[("SIL", 30.0), ("i", 200.0), ("SIL", 30.0)]),
        ("v_u", &[("SIL", 30.0), ("u", 200.0), ("SIL", 30.0)]),
        ("v_e", &[("SIL", 30.0), ("e", 200.0), ("SIL", 30.0)]),
        ("v_o", &[("SIL", 30.0), ("o", 200.0), ("SIL", 30.0)]),
    ];

    let mut clips = Vec::new();
    for (id, seq) in specs {
        let mut events = Vec::new();
        let mut segs = Vec::new();
        let mut cursor_ms = 0.0_f32;
        for &(sym, dur_ms) in seq {
            let pid = PhoneId::from_symbol(sym).expect("phone");
            events.push(PhoneEvent::steady(pid, dur_ms, 260.0, 1.0));
            if sym != "SIL" {
                segs.push(CorpusSegment {
                    phone: sym.to_owned(),
                    start_ms: cursor_ms,
                    end_ms: cursor_ms + dur_ms,
                    steady_start_ms: None,
                    steady_end_ms: None,
                    user_locked: false,
                });
            }
            cursor_ms += dur_ms;
        }
        let mut stream =
            UtteranceStream::new(Arc::clone(&model), events, params.clone()).expect("stream");
        let mut pcm = Vec::new();
        let mut frame = vec![0.0_f32; stream.frame_samples()];
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            if n == 0 {
                break;
            }
            pcm.extend_from_slice(&frame[..n]);
        }
        let rel_wav = format!("wav/{id}.wav");
        write_pcm16_wav(&dir.join(&rel_wav), model.sample_rate, &pcm).expect("write wav");
        clips.push(CorpusClip {
            id: id.to_owned(),
            wav: rel_wav,
            segments: segs,
        });
    }

    let manifest = CorpusManifest {
        format: "ms_corpus".to_owned(),
        version: 1,
        base_lang: Language::En,
        sample_rate: model.sample_rate,
        clips,
    };
    let corpus_path = dir.join("corpus.json");
    fs::write(&corpus_path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
    corpus_path
}

#[test]
fn full_headless_ide_workflow_stages_inspect_lock_edit_audition_export() {
    let dir = make_temp_project_dir("workflow");
    let corpus_path = write_synthetic_corpus(&dir);

    let session = IdeSession::new();

    // 1. Open or create project referencing the synthetic corpus.
    let state = session
        .open_or_create_project(OpenProjectRequest {
            project_dir: dir.to_string_lossy().into_owned(),
            corpus_path: Some(corpus_path.to_string_lossy().into_owned()),
            base_lang: Language::En,
            voice_id: Some("ide_test_v1".to_owned()),
            display_name: Some("IDE Test Voice".to_owned()),
        })
        .expect("open project");
    assert_eq!(state.stages.len(), 5);
    assert_eq!(state.stages[0].status, StageStatus::Ready);
    assert_eq!(state.stages[1].status, StageStatus::Locked);

    // 2. Run Stages 1 -> 5 while capturing streamed progress updates.
    let progress_log: Arc<Mutex<Vec<StageProgress>>> = Arc::new(Mutex::new(Vec::new()));
    for stage in 1..=5_u8 {
        let log = Arc::clone(&progress_log);
        let summary = session
            .run_fitting_stage(stage, move |p| {
                log.lock().unwrap().push(p);
            })
            .unwrap_or_else(|e| panic!("stage {stage} failed: {e:?}"));
        assert_eq!(summary.stage, stage);
        assert_eq!(summary.project_state.stages[(stage - 1) as usize].status, StageStatus::Done);
    }
    assert!(!progress_log.lock().unwrap().is_empty());

    // 3. Inspect clip spectrogram tile, waveform envelope, features, and reference PCM.
    let inspector = session
        .get_clip_inspector_data("v_a")
        .expect("clip inspector");
    assert_eq!(inspector.clip_id, "v_a");
    assert_eq!(inspector.sample_rate, 24_000);
    assert!(inspector.spec_frames > 0 && inspector.spec_bins > 0);
    assert_eq!(
        inspector.spec_u8.len(),
        inspector.spec_frames * inspector.spec_bins
    );
    assert!(!inspector.waveform_peaks.is_empty());
    assert!(!inspector.segments.is_empty());
    assert!(!inspector.frames.is_empty());
    assert!(!inspector.reference_pcm_f32le.is_empty());
    assert_eq!(inspector.reference_pcm_f32le.len() % 4, 0);

    // 4. Edit & lock a segment boundary -> marks user_locked = true and Stages >= 3 stale.
    let mut edited_segs = inspector.segments.clone();
    edited_segs[0].steady_start_ms += 10.0;
    let after_lock = session
        .save_segment_override("v_a", edited_segs)
        .expect("save segment override");
    assert_eq!(after_lock.stages[0].status, StageStatus::Done);
    assert_eq!(after_lock.stages[1].status, StageStatus::Done);
    assert_eq!(after_lock.stages[2].status, StageStatus::Stale);
    assert_eq!(after_lock.stages[3].status, StageStatus::Stale);
    assert_eq!(after_lock.stages[4].status, StageStatus::Stale);

    let re_inspect = session.get_clip_inspector_data("v_a").expect("re-inspect");
    assert!(re_inspect.segments[0].user_locked);

    // Re-run Stages 3 -> 5 so model is up to date (locked override must survive!).
    for stage in 3..=5_u8 {
        session
            .run_fitting_stage(stage, |_| {})
            .expect("rerun downstream stage");
    }

    // 5. Update speaker + preset parameters in memory & on disk.
    let updated = session
        .update_model_params(ModelParamPatch {
            speaker: None,
            metallic_resonance: Some(0.32),
            clarity: Some(0.76),
            pitch_quantize: Some(0.12),
            expressiveness: Some(1.35),
            tract_warp: Some(0.02),
            phone: None,
            preset_name: Some("sparkle".to_owned()),
            preset_overrides: Some(ProsodyOverrides {
                pitch_shift_semitones: Some(3.0),
                expressiveness: Some(1.4),
                ..ProsodyOverrides::default()
            }),
        })
        .expect("update model params");
    assert!(updated.emotion_presets.contains(&"sparkle".to_owned()));
    assert!((updated.speaker.default_metallic_resonance - 0.32).abs() < 1e-5);

    // 6. Audition synthesize returns raw f32le 24 kHz mono PCM (zero temp WAV files).
    let params = ProsodyParams {
        emotion_preset: Some("sparkle".to_owned()),
        pitch_shift_semitones: 3.0,
        pitch_quantize: 0.12,
        expressiveness: 1.4,
        speed: 1.0,
        volume: 1.0,
        vibrato_depth: 0.1,
        vibrato_rate_hz: 5.5,
        jitter: 0.0,
        shimmer: 0.0,
        breathiness: 0.02,
        tract_warp: 0.02,
        clarity: 0.76,
        metallic_resonance: 0.32,
    };
    let pcm_bytes = session
        .audition_synthesize("Hello world!", Language::En, params)
        .expect("audition synthesize");
    assert!(!pcm_bytes.is_empty() && pcm_bytes.len() % 4 == 0);
    let mut peak = 0.0_f32;
    for chunk in pcm_bytes.chunks_exact(4) {
        let s = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        assert!(s.is_finite() && s.abs() <= 1.0);
        peak = peak.max(s.abs());
    }
    assert!(peak > 0.05, "expected audible audition PCM, got peak={peak}");

    // 7. Export standalone audio-free .msv.json and verify it loads cleanly.
    let export_path = dir.join("exported_voice.msv.json");
    let export_res = session
        .export_voice_model(export_path.to_str().unwrap())
        .expect("export voice model");
    assert!(export_res.bytes_written > 100 && export_res.bytes_written <= 512 * 1024);
    assert!(export_res.observed_phones >= 5);
    let raw_exported = fs::read_to_string(&export_path).expect("read exported");
    assert!(!raw_exported.contains(".wav"));
    let reloaded = VoiceModel::from_json_str(&raw_exported).expect("reload exported model");
    assert!(reloaded.emotion_presets.contains_key("sparkle"));

    // 8. Cancellation flag works cleanly without panicking.
    session.cancel_fitting_stage();
    let cancel_err: IdeErrorDto = session
        .run_fitting_stage(1, |_| {})
        .expect_err("expected cancelled error");
    assert_eq!(cancel_err.code, "cancelled");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ide_session_rejects_invalid_stage_and_unopened_project() {
    let session = IdeSession::new();
    let err = session
        .run_fitting_stage(1, |_| {})
        .expect_err("unopened project");
    assert_eq!(err.code, "no_project");

    let err_bad_stage = session
        .run_fitting_stage(9, |_| {})
        .expect_err("invalid stage");
    assert_eq!(err_bad_stage.code, "invalid_stage");
}
