//! Offline stepwise voice-fitting pipeline (`REQ-04`, `REQ-05`).
//!
//! Isolated from `ms_engine` and `ms_server` so SBC runtime binaries remain minimal.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

pub mod align;
pub mod analyze;
pub mod corpus;
pub mod error;
pub mod export;
pub mod fit;

pub use error::FitterError;
pub use export::Stage5AuditReport;

/// Configuration for running the full 5-stage fitting pipeline.
#[derive(Debug, Clone)]
pub struct FitConfig {
    pub voice_id: String,
    pub display_name: String,
    pub preemph: f32,
    pub lsp_order: Option<usize>,
}

impl Default for FitConfig {
    fn default() -> Self {
        Self {
            voice_id: "fitted_voice_v1".to_owned(),
            display_name: "Fitted Voice v1".to_owned(),
            preemph: analyze::DEFAULT_PREEMPH,
            lsp_order: None,
        }
    }
}

/// Summary returned after executing Stages 1 → 5 end-to-end.
#[derive(Debug, Clone)]
pub struct FitReport {
    pub fitted_prior_tract_warp: f32,
    pub mean_vowel_lsd_db: f32,
    pub diphone_count: usize,
    pub audit: Stage5AuditReport,
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), FitterError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(FitterError::Cancelled);
    }
    Ok(())
}

/// Executes Stages 1 → 5 sequentially inside `project_dir`, honoring an optional atomic
/// cancellation flag between stages (used by Phase 4's Tauri IDE).
pub fn run_all_stages(
    project_dir: &Path,
    config: &FitConfig,
    cancel: Option<&AtomicBool>,
) -> Result<FitReport, FitterError> {
    check_cancelled(cancel)?;
    corpus::run_stage1(project_dir)?;

    check_cancelled(cancel)?;
    align::run_stage2(project_dir)?;

    check_cancelled(cancel)?;
    analyze::run_stage3_with_options(project_dir, config.preemph, config.lsp_order)?;

    check_cancelled(cancel)?;
    let s4 = fit::run_stage4(project_dir, &config.voice_id, &config.display_name)?;

    check_cancelled(cancel)?;
    let audit = export::run_stage5(project_dir)?;

    Ok(FitReport {
        fitted_prior_tract_warp: s4.fitted_prior_tract_warp,
        mean_vowel_lsd_db: s4.mean_vowel_lsd_db,
        diphone_count: s4.diphone_count,
        audit,
    })
}
