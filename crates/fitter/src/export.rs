//! Stage 5: Multilingual `ms_engine` audit & standalone audio-free `.msv.json` export
//! (`REQ-04`, `REQ-05`, `NFR-02`, `NFR-04`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use ms_engine::{
    synthesize_text, Language, ProsodyOverrides, ProsodyParams, VoiceModel, MAX_MODEL_BYTES,
};

use crate::corpus::{fnv1a_hex, load_or_init_project_meta, save_project_meta};
use crate::error::FitterError;

/// Summary produced by Stage 5 export and multilingual stability audit.
#[derive(Debug, Clone)]
pub struct Stage5AuditReport {
    pub output_path: PathBuf,
    pub bytes_written: usize,
    pub observed_phones: usize,
    pub total_phones: usize,
    pub en_rms: f32,
    pub ja_rms: f32,
    pub es_rms: f32,
    pub peak: f32,
}

/// Audits a `VoiceModel` across English, Japanese, and Spanish through `ms_engine`,
/// returning `(en_rms, ja_rms, es_rms, max_peak)` and failing on any NaN/Inf or silence.
pub fn audit_model(model: &VoiceModel) -> Result<(f32, f32, f32, f32), FitterError> {
    model.validate()?;
    let arc = Arc::new(model.clone());
    let params = ProsodyParams::resolve(&arc, Some("neutral"), &ProsodyOverrides::default())?;

    let mut max_peak = 0.0_f32;
    let mut run_phrase = |lang: Language, text: &str| -> Result<f32, FitterError> {
        let mut stream = synthesize_text(Arc::clone(&arc), text, lang, params.clone())?;
        let mut frame = vec![0.0_f32; stream.frame_samples()];
        let mut sum_sq = 0.0_f64;
        let mut count = 0usize;
        while !stream.is_finished() {
            let n = stream.render_frame(&mut frame);
            if n == 0 {
                break;
            }
            for &s in &frame[..n] {
                if !s.is_finite() {
                    return Err(FitterError::InvalidCorpus(format!(
                        "audit synthesis produced non-finite sample in {lang:?}"
                    )));
                }
                max_peak = max_peak.max(s.abs());
                sum_sq += f64::from(s) * f64::from(s);
            }
            count += n;
        }
        let rms = (sum_sq / count.max(1) as f64).sqrt() as f32;
        if rms < 0.008 {
            return Err(FitterError::InvalidCorpus(format!(
                "audit synthesis produced near-silent output in {lang:?} (rms={rms:.5})"
            )));
        }
        Ok(rms)
    };

    let en_rms = run_phrase(Language::En, "System online and ready to speak.")?;
    let ja_rms = run_phrase(Language::Ja, "システム きどう かんりょう。")?;
    let es_rms = run_phrase(Language::Es, "Hola mundo, el sistema está listo.")?;

    Ok((en_rms, ja_rms, es_rms, max_peak))
}

/// Runs Stage 5 audit and writes standalone `<project_dir>/export/<voice_id>.msv.json`.
pub fn run_stage5(project_dir: &Path) -> Result<Stage5AuditReport, FitterError> {
    let stage4_path = project_dir.join("stage4_model.msv.json");
    let raw = fs::read_to_string(&stage4_path).map_err(|_| {
        FitterError::StagePrecondition(
            "stage4_model.msv.json missing; run Stage 4 first".to_owned(),
        )
    })?;
    let model = VoiceModel::from_json_str(&raw)?;
    let (en_rms, ja_rms, es_rms, peak) = audit_model(&model)?;

    let export_json = serde_json::to_string_pretty(&model)?;
    if export_json.len() > MAX_MODEL_BYTES {
        return Err(FitterError::InvalidCorpus(format!(
            "exported model size {} bytes exceeds hard limit {} bytes",
            export_json.len(),
            MAX_MODEL_BYTES
        )));
    }

    let safe_id: String = model
        .voice_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let export_dir = project_dir.join("export");
    fs::create_dir_all(&export_dir)?;
    let output_path = export_dir.join(format!("{safe_id}.msv.json"));
    fs::write(&output_path, &export_json)?;

    let observed_phones = model.phones.values().filter(|p| p.observed).count();
    let total_phones = model.phones.len();

    let mut meta = load_or_init_project_meta(project_dir, model.base_lang, model.sample_rate);
    meta.record_stage(5, fnv1a_hex(export_json.as_bytes()));
    save_project_meta(project_dir, &meta)?;

    Ok(Stage5AuditReport {
        output_path,
        bytes_written: export_json.len(),
        observed_phones,
        total_phones,
        en_rms,
        ja_rms,
        es_rms,
        peak,
    })
}
