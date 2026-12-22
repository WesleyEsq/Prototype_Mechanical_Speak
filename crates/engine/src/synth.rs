//! Pull-driven, zero-allocation-per-frame synthesis stream (`REQ-02`, `REQ-07`, `NFR-01`).

use std::sync::Arc;

use crate::error::EngineError;
use crate::model::{PhoneId, ProsodyParams, VoiceModel};

/// Timed phoneme target passed into `UtteranceStream`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhoneEvent {
    pub phone: PhoneId,
    pub duration_ms: f32,
    pub f0_hz: f32,
    pub gain_scale: f32,
}

/// Stateful mono `f32` PCM pull stream (`20 ms` frames, zero heap allocs in `render_frame`).
pub struct UtteranceStream {
    model: Arc<VoiceModel>,
    events: Vec<PhoneEvent>,
    params: ProsodyParams,
    frame_samples: usize,
    total_samples: usize,
    rendered_samples: usize,
}

impl UtteranceStream {
    /// Construct a new synthesis stream, pre-computing frame geometry once.
    pub fn new(
        model: Arc<VoiceModel>,
        events: Vec<PhoneEvent>,
        params: ProsodyParams,
    ) -> Result<Self, EngineError> {
        let params = params.sanitized();
        let sample_rate = model.sample_rate;
        let frame_samples = (sample_rate / 50) as usize; // 20 ms: 480 @ 24 kHz, 960 @ 48 kHz

        let total_ms: f32 = events
            .iter()
            .filter(|e| e.duration_ms.is_finite() && e.duration_ms > 0.0)
            .map(|e| e.duration_ms / params.speed)
            .sum();
        let total_samples = ((total_ms / 1000.0) * (sample_rate as f32)).round().max(0.0) as usize;

        Ok(Self {
            model,
            events,
            params,
            frame_samples,
            total_samples,
            rendered_samples: 0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.model.sample_rate
    }

    pub fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    pub fn is_finished(&self) -> bool {
        self.rendered_samples >= self.total_samples
    }

    pub fn model(&self) -> &VoiceModel {
        &self.model
    }

    pub fn events(&self) -> &[PhoneEvent] {
        &self.events
    }

    pub fn params(&self) -> &ProsodyParams {
        &self.params
    }

    /// Render up to `min(out.len(), frame_samples)` mono `f32` samples with zero heap allocations.
    ///
    /// Scaffold currently writes silence; LSP/LPC synthesis kernels plug in during Phase 1 TDD.
    pub fn render_frame(&mut self, out: &mut [f32]) -> usize {
        let remaining = self.total_samples.saturating_sub(self.rendered_samples);
        let to_write = out.len().min(self.frame_samples).min(remaining);
        if to_write == 0 {
            return 0;
        }
        out[..to_write].fill(0.0);
        self.rendered_samples += to_write;
        to_write
    }
}
