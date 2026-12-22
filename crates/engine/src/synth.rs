//! Pull-driven, zero-allocation-per-frame synthesis stream (`REQ-02`, `REQ-07`, `NFR-01`).

use std::f32::consts::PI;
use std::sync::Arc;

use crate::dsp::{
    enforce_lsp_stability, lsp_to_lpc_and_parcor_at_rate, prepare_postfilter, register_adaptation,
    soft_limit, warp_lsp_formants, DcBlocker, DeemphFilter, FiveBandBank, LatticeFilter,
    MetallicStage, PitchQuantizer, PostFilter, SourceParams, VoicedSource, Xorshift32,
};
use crate::error::EngineError;
use crate::model::{
    PhoneId, PhoneManner, ProsodyParams, VoiceModel, APERIODICITY_BANDS, MAX_LSP_ORDER,
};

/// Perceptual frequency weighting of runtime `breathiness` across the 5 Bark/ERB bands.
const BREATH_WEIGHTS: [f32; APERIODICITY_BANDS] = [0.01, 0.08, 0.30, 0.62, 0.82];

/// Timed phoneme target passed into `UtteranceStream` with optional intra-phone
/// 3-point `F0` curve (`f0_start_hz -> f0_hz -> f0_end_hz`) and dynamic loudness arc
/// (`gain_start -> gain_scale -> gain_end`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhoneEvent {
    pub phone: PhoneId,
    pub duration_ms: f32,
    /// Center/apex pitch target in Hz.
    pub f0_hz: f32,
    /// Peak loudness scale for this phone.
    pub gain_scale: f32,
    /// Onset pitch target in Hz (equals `f0_hz` for flat/steady events).
    pub f0_start_hz: f32,
    /// Release pitch target in Hz (equals `f0_hz` for flat/steady events).
    pub f0_end_hz: f32,
    /// Onset loudness scale (equals `gain_scale` for flat/steady events).
    pub gain_start: f32,
    /// Release loudness scale (equals `gain_scale` for flat/steady events).
    pub gain_end: f32,
}

impl PhoneEvent {
    /// Construct a constant-pitch, constant-gain phoneme event (useful for tests & CLI `--phones`).
    pub const fn steady(phone: PhoneId, duration_ms: f32, f0_hz: f32, gain_scale: f32) -> Self {
        Self {
            phone,
            duration_ms,
            f0_hz,
            gain_scale,
            f0_start_hz: f0_hz,
            f0_end_hz: f0_hz,
            gain_start: gain_scale,
            gain_end: gain_scale,
        }
    }
}

/// Pre-resolved event data built once during `UtteranceStream::new` so `render_frame`
/// performs zero heap allocations and zero string/map lookups in the hot loop.
#[derive(Debug, Clone)]
struct ResolvedEvent {
    start_sample: usize,
    end_sample: usize,
    lsp_steady: [f32; MAX_LSP_ORDER],
    lsp_glide: Option<[f32; MAX_LSP_ORDER]>,
    lsp_diphone_out: Option<[f32; MAX_LSP_ORDER]>,
    aperiodicity: [f32; APERIODICITY_BANDS],
    gain_start_lin: f32,
    gain_lin: f32,
    gain_end_lin: f32,
    f0_start_hz: f32,
    f0_hz: f32,
    f0_end_hz: f32,
    tau_ms: f32,
    burst_frac: f32,
    is_silence: bool,
    is_voiced: bool,
    is_plosive: bool,
    is_fricative: bool,
    is_trill: bool,
    is_tap: bool,
    vowel_attack: bool,
}

/// Stateful mono `f32` PCM pull stream (`20 ms` frames, zero heap allocs in `render_frame`).
pub struct UtteranceStream {
    model: Arc<VoiceModel>,
    events: Vec<PhoneEvent>,
    resolved: Vec<ResolvedEvent>,
    params: ProsodyParams,
    lsp_order: usize,
    frame_samples: usize,
    subblock_samples: usize,
    total_samples: usize,
    rendered_samples: usize,
    event_cursor: usize,
    subblock_pos: usize,

    // Interpolated LSP, PARCOR, 5-band aperiodicity, and postfilter state (zero allocs).
    cur_lsp: [f32; MAX_LSP_ORDER],
    k_prev: [f32; MAX_LSP_ORDER],
    k_curr: [f32; MAX_LSP_ORDER],
    k_interp: [f32; MAX_LSP_ORDER],
    pf_a_num_prev: [f32; MAX_LSP_ORDER],
    pf_a_num_curr: [f32; MAX_LSP_ORDER],
    pf_a_num_interp: [f32; MAX_LSP_ORDER],
    pf_k_den_prev: [f32; MAX_LSP_ORDER],
    pf_k_den_curr: [f32; MAX_LSP_ORDER],
    pf_k_den_interp: [f32; MAX_LSP_ORDER],
    pf_mu_prev: f32,
    pf_mu_curr: f32,
    pf_inv_g_den_prev: f32,
    pf_inv_g_den_curr: f32,
    gain_prev: f32,
    gain_curr: f32,
    ap_prev: [f32; APERIODICITY_BANDS],
    ap_curr: [f32; APERIODICITY_BANDS],
    f0_prev: f32,
    f0_curr: f32,
    voiced_gate_prev: f32,
    voiced_gate_curr: f32,
    reg_tilt_prev: f32,
    reg_tilt_curr: f32,

    // DSP units.
    pitch_quantizer: PitchQuantizer,
    voiced: VoicedSource,
    rng: Xorshift32,
    jitter_rng: Xorshift32,
    periodic_bank: FiveBandBank,
    noise_bank: FiveBandBank,
    lattice: LatticeFilter,
    deemph: DeemphFilter,
    postfilter: PostFilter,
    metallic: MetallicStage,
    dc: DcBlocker,
}

impl UtteranceStream {
    /// Construct a new synthesis stream, pre-resolving all phone targets and frame geometry once.
    pub fn new(
        model: Arc<VoiceModel>,
        events: Vec<PhoneEvent>,
        params: ProsodyParams,
    ) -> Result<Self, EngineError> {
        let params = params.sanitized();
        let sample_rate = model.sample_rate;
        let lsp_order = model.lsp_order;
        let frame_samples = (sample_rate / 50) as usize; // 20 ms: 480 @ 24 kHz, 960 @ 48 kHz
        let subblock_samples = (sample_rate / 400).max(1) as usize; // 2.5 ms: 60 @ 24 kHz

        let pitch_mult = 2.0_f32.powf(params.pitch_shift_semitones / 12.0);
        let mut resolved = Vec::with_capacity(events.len());
        let mut cursor_samples = 0usize;

        for (idx, ev) in events.iter().enumerate() {
            let resolved_phone = model.resolve_phone(ev.phone);
            let diphone_out = events.get(idx + 1).and_then(|next| {
                let prev_sym = ev.phone.as_symbol();
                let next_sym = next.phone.as_symbol();
                model
                    .coarticulation
                    .diphones
                    .iter()
                    .find(|d| d.prev == prev_sym && d.next == next_sym)
            });

            let dur_scale = diphone_out.map(|d| d.boundary_dur_scale).unwrap_or(1.0);
            let dur_ms = if ev.duration_ms.is_finite() && ev.duration_ms > 0.0 {
                (ev.duration_ms * dur_scale) / params.speed
            } else {
                0.0
            };
            let ev_samples = ((dur_ms / 1000.0) * (sample_rate as f32)).round().max(0.0) as usize;
            let start_sample = cursor_samples;
            cursor_samples = cursor_samples.saturating_add(ev_samples);

            let is_silence = ev.phone == PhoneId::SIL || ev.phone.as_symbol() == "Q";

            // Avoid double-warping corpus-observed phones: apply speaker.tract_warp only to
            // unobserved priors, plus runtime params.tract_warp to all phones.
            let total_warp = if resolved_phone.observed {
                params.tract_warp
            } else {
                model.speaker.tract_warp + params.tract_warp
            };

            let mut warped_steady = [0.0_f32; MAX_LSP_ORDER];
            warp_lsp_formants(
                &resolved_phone.lsp_steady[..lsp_order],
                total_warp,
                &mut warped_steady[..lsp_order],
            );

            let warped_glide = resolved_phone.lsp_glide.map(|g| {
                let mut dst = [0.0_f32; MAX_LSP_ORDER];
                warp_lsp_formants(&g[..lsp_order], total_warp, &mut dst[..lsp_order]);
                dst
            });

            let lsp_diphone_out = diphone_out.map(|d| {
                let mut dst = [0.0_f32; MAX_LSP_ORDER];
                warp_lsp_formants(&d.lsp_mid[..lsp_order], params.tract_warp, &mut dst[..lsp_order]);
                dst
            });

            let resolve_f0 = |raw: f32, fallback: f32| -> f32 {
                let base = if raw.is_finite() && raw > 0.0 {
                    raw
                } else {
                    fallback
                };
                (base * pitch_mult).clamp(50.0, 1_200.0)
            };
            let f0_hz = resolve_f0(ev.f0_hz, model.speaker.f0_mean_hz);
            let f0_start_hz = resolve_f0(ev.f0_start_hz, ev.f0_hz.max(model.speaker.f0_mean_hz));
            let f0_end_hz = resolve_f0(ev.f0_end_hz, ev.f0_hz.max(model.speaker.f0_mean_hz));

            let phone_base_lin =
                10.0_f32.powf(resolved_phone.gain_db / 20.0) * 0.10 * params.volume;
            let resolve_gain = |scale: f32, fallback: f32| -> f32 {
                if is_silence {
                    0.0
                } else {
                    let s = if scale.is_finite() && scale >= 0.0 {
                        scale
                    } else {
                        fallback
                    };
                    phone_base_lin * s
                }
            };
            let gain_lin = resolve_gain(ev.gain_scale, 1.0);
            let gain_start_lin = resolve_gain(ev.gain_start, ev.gain_scale);
            let gain_end_lin = resolve_gain(ev.gain_end, ev.gain_scale);

            let ap_floor = if resolved_phone.is_voiced && !is_silence {
                model.speaker.voiced_ap_floor.clamp(0.0, 0.25)
            } else {
                0.0
            };
            let mut ap = resolved_phone.aperiodicity;
            for b in 0..APERIODICITY_BANDS {
                ap[b] = (ap[b].max(ap_floor) + params.breathiness * BREATH_WEIGHTS[b])
                    .clamp(0.0, 1.0);
            }

            let is_vowel = matches!(ev.phone.manner(), PhoneManner::Vowel | PhoneManner::Diphthong);
            let prev_is_vowel = idx > 0
                && matches!(
                    events[idx - 1].phone.manner(),
                    PhoneManner::Vowel | PhoneManner::Diphthong
                );
            let vowel_attack = is_vowel && !prev_is_vowel;

            let burst_frac = if dur_ms > 1.0 && resolved_phone.burst_duration_ms > 0.0 {
                (resolved_phone.burst_duration_ms / dur_ms).clamp(0.08, 0.38)
            } else {
                0.18
            };

            let tau_ms = model.coarticulation.manner_tau_ms.for_manner(ev.phone.manner());

            resolved.push(ResolvedEvent {
                start_sample,
                end_sample: cursor_samples,
                lsp_steady: warped_steady,
                lsp_glide: warped_glide,
                lsp_diphone_out,
                aperiodicity: ap,
                gain_start_lin,
                gain_lin,
                gain_end_lin,
                f0_start_hz,
                f0_hz,
                f0_end_hz,
                tau_ms,
                burst_frac,
                is_silence,
                is_voiced: resolved_phone.is_voiced,
                is_plosive: resolved_phone.is_plosive,
                is_fricative: resolved_phone.is_fricative,
                is_trill: resolved_phone.is_trill,
                is_tap: ev.phone.as_symbol() == "4",
                vowel_attack,
            });
        }

        let neutral_lsp = make_neutral_lsp(lsp_order);
        let init_lsp = resolved.first().map(|r| r.lsp_steady).unwrap_or(neutral_lsp);
        let init_f0 = resolved
            .first()
            .map(|r| r.f0_start_hz)
            .unwrap_or(model.speaker.f0_mean_hz);
        let init_ap = resolved
            .first()
            .map(|r| r.aperiodicity)
            .unwrap_or([1.0; APERIODICITY_BANDS]);

        let mut a_init = [0.0_f32; MAX_LSP_ORDER];
        let mut k_init = [0.0_f32; MAX_LSP_ORDER];
        let mut pf_a_num = [0.0_f32; MAX_LSP_ORDER];
        let mut pf_k_den = [0.0_f32; MAX_LSP_ORDER];
        lsp_to_lpc_and_parcor_at_rate(
            &init_lsp[..lsp_order],
            sample_rate,
            &mut a_init[..lsp_order],
            &mut k_init[..lsp_order],
        );
        let (pf_mu, pf_inv_g_den) = prepare_postfilter(
            &a_init[..lsp_order],
            k_init[0],
            params.clarity,
            sample_rate,
            &mut pf_a_num[..lsp_order],
            &mut pf_k_den[..lsp_order],
        );

        let deemph_coeff = model.deemph_coeff;
        let chassis_freqs = model.speaker.chassis_freqs_hz;
        let chassis_bw = model.speaker.chassis_bw_hz;

        let mut pitch_quantizer = PitchQuantizer::new();
        let init_f0_q = pitch_quantizer.process(init_f0, params.pitch_quantize);

        Ok(Self {
            model,
            events,
            resolved,
            params,
            lsp_order,
            frame_samples,
            subblock_samples,
            total_samples: cursor_samples,
            rendered_samples: 0,
            event_cursor: 0,
            subblock_pos: 0,
            cur_lsp: init_lsp,
            k_prev: k_init,
            k_curr: k_init,
            k_interp: k_init,
            pf_a_num_prev: pf_a_num,
            pf_a_num_curr: pf_a_num,
            pf_a_num_interp: pf_a_num,
            pf_k_den_prev: pf_k_den,
            pf_k_den_curr: pf_k_den,
            pf_k_den_interp: pf_k_den,
            pf_mu_prev: pf_mu,
            pf_mu_curr: pf_mu,
            pf_inv_g_den_prev: pf_inv_g_den,
            pf_inv_g_den_curr: pf_inv_g_den,
            gain_prev: 0.0,
            gain_curr: 0.0,
            ap_prev: init_ap,
            ap_curr: init_ap,
            f0_prev: init_f0_q,
            f0_curr: init_f0_q,
            voiced_gate_prev: 0.0,
            voiced_gate_curr: 0.0,
            reg_tilt_prev: 0.0,
            reg_tilt_curr: 0.0,
            pitch_quantizer,
            voiced: VoicedSource::with_sample_rate(sample_rate),
            rng: Xorshift32::new(0x4D53_0001),
            jitter_rng: Xorshift32::new(0x4D53_0002),
            periodic_bank: FiveBandBank::new(sample_rate),
            noise_bank: FiveBandBank::new(sample_rate),
            lattice: LatticeFilter::new(lsp_order),
            deemph: DeemphFilter::new(deemph_coeff),
            postfilter: PostFilter::with_sample_rate(lsp_order, sample_rate),
            metallic: MetallicStage::new(sample_rate, chassis_freqs, chassis_bw),
            dc: DcBlocker::new(sample_rate),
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
    pub fn render_frame(&mut self, out: &mut [f32]) -> usize {
        let remaining = self.total_samples.saturating_sub(self.rendered_samples);
        let to_write = out.len().min(self.frame_samples).min(remaining);
        if to_write == 0 {
            return 0;
        }

        let fs = self.model.sample_rate as f32;
        let metallic_res = self.params.metallic_resonance;
        let comb_gain = self.model.speaker.metallic_comb_gain;
        let comb_detune = self.model.speaker.metallic_comb_detune;
        let comb_harmonic = self.model.speaker.metallic_comb_harmonic;
        let comb_damp = self.model.speaker.metallic_comb_damp;
        let chassis_mix = self.model.speaker.chassis_mix;
        let base_source_params = SourceParams {
            open_quotient: self.model.speaker.glottal_open_quotient,
            harmonic_tilt: self.model.speaker.harmonic_tilt,
            odd_even_balance: self.model.speaker.odd_even_balance,
            harmonic_rolloff_hz: self.model.speaker.harmonic_rolloff_hz,
        };
        let metallic_mix = (self.model.speaker.metallic_source_mix
            + 0.35 * metallic_res * (1.0 - 0.30 * self.params.breathiness))
            .clamp(0.0, 1.0);
        let jitter = self.params.jitter;
        let shimmer = self.params.shimmer;
        let clarity = self.params.clarity;
        let inv_sub = 1.0 / (self.subblock_samples as f32);

        for sample_slot in &mut out[..to_write] {
            if self.subblock_pos == 0 {
                self.advance_subblock();
            }

            let t = (self.subblock_pos as f32) * inv_sub;
            let f0 = self.f0_prev + (self.f0_curr - self.f0_prev) * t;
            let gain = self.gain_prev + (self.gain_curr - self.gain_prev) * t;
            let voiced_gate =
                (self.voiced_gate_prev + (self.voiced_gate_curr - self.voiced_gate_prev) * t)
                    .clamp(0.0, 1.0);

            for i in 0..self.lsp_order {
                self.k_interp[i] = self.k_prev[i] + (self.k_curr[i] - self.k_prev[i]) * t;
                self.pf_a_num_interp[i] =
                    self.pf_a_num_prev[i] + (self.pf_a_num_curr[i] - self.pf_a_num_prev[i]) * t;
                self.pf_k_den_interp[i] =
                    self.pf_k_den_prev[i] + (self.pf_k_den_curr[i] - self.pf_k_den_prev[i]) * t;
            }
            let pf_mu = self.pf_mu_prev + (self.pf_mu_curr - self.pf_mu_prev) * t;
            let pf_inv_g_den =
                self.pf_inv_g_den_prev + (self.pf_inv_g_den_curr - self.pf_inv_g_den_prev) * t;

            let reg_tilt = self.reg_tilt_prev + (self.reg_tilt_curr - self.reg_tilt_prev) * t;
            let source_params = SourceParams {
                harmonic_tilt: (base_source_params.harmonic_tilt + reg_tilt).clamp(-1.0, 1.0),
                ..base_source_params
            };
            let periodic = self.voiced.next_sample_modulated_shaped(
                f0,
                fs,
                metallic_mix,
                jitter,
                shimmer,
                &mut self.jitter_rng,
                source_params,
            );
            let noise = self.rng.next_unit_noise();

            let p_bands = self.periodic_bank.split(periodic);
            let w_bands = self.noise_bank.split(noise);
            let mut exc_sum = 0.0_f32;
            for b in 0..APERIODICITY_BANDS {
                let ab = (self.ap_prev[b] + (self.ap_curr[b] - self.ap_prev[b]) * t).clamp(0.0, 1.0);
                exc_sum += (1.0 - ab).sqrt() * p_bands[b] + ab.sqrt() * w_bands[b];
            }
            let exc = exc_sum * gain;

            let tract = self
                .lattice
                .process_sample(exc, &self.k_interp[..self.lsp_order]);
            let deem = self.deemph.process(tract);
            let post = self.postfilter.process(
                deem,
                &self.pf_a_num_interp[..self.lsp_order],
                &self.pf_k_den_interp[..self.lsp_order],
                pf_mu,
                pf_inv_g_den,
                clarity,
            );
            let metal = self.metallic.process_tuned(
                post,
                f0,
                comb_gain,
                comb_detune,
                comb_harmonic,
                comb_damp,
                chassis_mix,
                metallic_res,
                voiced_gate,
            );
            let clean = self.dc.process(metal);
            *sample_slot = soft_limit(clean);

            self.rendered_samples += 1;
            self.subblock_pos += 1;
            if self.subblock_pos >= self.subblock_samples {
                self.subblock_pos = 0;
            }
        }

        to_write
    }

    fn advance_subblock(&mut self) {
        while self.event_cursor + 1 < self.resolved.len()
            && self.rendered_samples >= self.resolved[self.event_cursor].end_sample
        {
            self.event_cursor += 1;
        }

        self.k_prev = self.k_curr;
        self.pf_a_num_prev = self.pf_a_num_curr;
        self.pf_k_den_prev = self.pf_k_den_curr;
        self.pf_mu_prev = self.pf_mu_curr;
        self.pf_inv_g_den_prev = self.pf_inv_g_den_curr;
        self.gain_prev = self.gain_curr;
        self.ap_prev = self.ap_curr;
        self.f0_prev = self.f0_curr;
        self.voiced_gate_prev = self.voiced_gate_curr;
        self.reg_tilt_prev = self.reg_tilt_curr;

        let Some(ev) = self.resolved.get(self.event_cursor) else {
            self.gain_curr = 0.0;
            self.voiced_gate_curr *= 0.65;
            return;
        };

        let len_samples = ev.end_sample.saturating_sub(ev.start_sample).max(1);
        let rel_samples = self.rendered_samples.saturating_sub(ev.start_sample);
        let progress = (rel_samples as f32 / len_samples as f32).clamp(0.0, 1.0);

        let mut target_lsp = ev.lsp_steady;
        let mut target_ap = ev.aperiodicity;
        let mut target_gain = eval_three_point_linear(
            ev.gain_start_lin,
            ev.gain_lin,
            ev.gain_end_lin,
            progress,
        );
        let mut smooth = (1.0 - (-2.5 / ev.tau_ms.max(4.0)).exp()).clamp(0.05, 0.85);

        // Diphthong trajectory: 30% hold -> 50% glide -> 20% settle.
        if let Some(glide) = ev.lsp_glide {
            let g_t = ((progress - 0.30) / 0.50).clamp(0.0, 1.0);
            for i in 0..self.lsp_order {
                target_lsp[i] = ev.lsp_steady[i] + g_t * (glide[i] - ev.lsp_steady[i]);
            }
        }

        // Optional sparse diphone midpoint target near the trailing transition boundary,
        // or gentle anticipatory coarticulation toward the next non-silent phone.
        if let Some(mid) = ev.lsp_diphone_out {
            if progress > 0.75 {
                let d_t = ((progress - 0.75) / 0.25).clamp(0.0, 1.0);
                for i in 0..self.lsp_order {
                    target_lsp[i] += d_t * (mid[i] - target_lsp[i]);
                }
            }
        } else if !ev.is_silence && !ev.is_plosive && progress > 0.80 {
            if let Some(next) = self.resolved.get(self.event_cursor + 1) {
                if !next.is_silence {
                    let ant_t = ((progress - 0.80) / 0.20).clamp(0.0, 1.0) * 0.35;
                    for i in 0..self.lsp_order {
                        target_lsp[i] += ant_t * (next.lsp_steady[i] - target_lsp[i]);
                    }
                }
            }
        }

        // Sub-segment phoneme mechanics: plosives, affricates, and Spanish trill.
        if ev.is_plosive && !ev.is_fricative {
            let closure_end = (0.42_f32).min(1.0 - ev.burst_frac - 0.14).max(0.22);
            let burst_end = (closure_end + ev.burst_frac).min(0.90);

            if progress < closure_end {
                if ev.is_voiced {
                    target_gain = ev.gain_lin * 0.22;
                    target_ap = [0.05, 0.85, 1.0, 1.0, 1.0];
                } else {
                    target_gain = 0.0;
                    target_ap = [1.0; APERIODICITY_BANDS];
                }
            } else if progress < burst_end {
                smooth = 0.78;
                target_gain = ev.gain_lin * if ev.is_voiced { 1.25 } else { 1.40 };
                target_ap = if ev.is_voiced {
                    [0.25, 0.78, 0.94, 1.0, 1.0]
                } else {
                    [0.80, 0.94, 0.98, 1.0, 1.0]
                };
            } else {
                let vot_t = ((progress - burst_end) / (1.0 - burst_end).max(1e-3)).clamp(0.0, 1.0);
                if let Some(next) = self.resolved.get(self.event_cursor + 1) {
                    for i in 0..self.lsp_order {
                        target_lsp[i] += vot_t * (next.lsp_steady[i] - target_lsp[i]);
                    }
                }
                if ev.is_voiced {
                    target_gain = ev.gain_lin * 0.82;
                    target_ap = [0.12, 0.30, 0.60, 0.85, 0.95];
                } else {
                    target_gain = ev.gain_lin * (0.48 - 0.22 * vot_t);
                    target_ap = [0.75, 0.85, 0.95, 1.0, 1.0];
                }
            }
        } else if ev.is_plosive && ev.is_fricative {
            // Affricate: closure -> burst -> sustained frication tail.
            if progress < 0.30 {
                if ev.is_voiced {
                    target_gain = ev.gain_lin * 0.35;
                    target_ap = [0.05, 0.85, 1.0, 1.0, 1.0];
                } else {
                    target_gain = 0.0;
                    target_ap = [1.0; APERIODICITY_BANDS];
                }
            } else if progress < 0.46 {
                smooth = 0.60;
                target_gain = ev.gain_lin * 1.10;
            }
        } else if ev.is_tap {
            // Alveolar tap (`4` /ɾ/): brisk tongue-tip contact dip followed by crisp release.
            smooth = 0.68;
            if progress >= 0.16 && progress < 0.60 {
                target_gain = ev.gain_lin * 0.22;
                target_ap = [0.18, 0.45, 0.68, 0.82, 0.92];
            } else {
                target_gain = ev.gain_lin * 0.92;
            }
        } else if ev.is_trill {
            // Spanish trill (`rr`): 28 Hz amplitude + aperiodicity modulation.
            let t_sec = (rel_samples as f32) / (self.model.sample_rate as f32);
            let lfo = 0.5 + 0.5 * (2.0 * PI * 28.0 * t_sec).sin();
            target_gain *= 0.35 + 0.65 * lfo;
            let tap_air = 0.28 * (1.0 - lfo);
            for ap_slot in &mut target_ap {
                *ap_slot = (*ap_slot + tap_air).clamp(0.0, 1.0);
            }
        }

        if ev.is_silence {
            // Relax vocal tract gently during silence so ringing tails never snap abruptly.
            smooth = 0.04;
        }

        // Smooth intra-phone C1-continuous 3-point log-F0 trajectory (start -> apex -> end),
        // plus optional speaker vowel-onset transient bite & pitch scoop.
        let mut target_f0_hz =
            eval_three_point_log_f0(ev.f0_start_hz, ev.f0_hz, ev.f0_end_hz, progress);
        if ev.vowel_attack && !ev.is_silence {
            let rel_ms = (rel_samples as f32) * 1000.0 / (self.model.sample_rate as f32);
            let bite = self.model.speaker.prosody.attack_bite.clamp(0.0, 1.0);
            if bite > 0.0 && rel_ms < 50.0 {
                target_gain *= 1.0 + 0.55 * bite * (-rel_ms / 13.0).exp();
            }
            // Only apply extra exponential scoop when PhoneEvent itself didn't already carry one.
            let has_explicit_scoop = (ev.f0_start_hz - ev.f0_hz).abs() > 2.0;
            let scoop_st = self.model.speaker.prosody.onset_scoop_st.clamp(-3.0, 2.0);
            if !has_explicit_scoop && scoop_st.abs() > 0.01 && rel_ms < 60.0 {
                let delta_st = scoop_st * (-rel_ms / 16.0).exp();
                target_f0_hz =
                    (target_f0_hz * 2.0_f32.powf(delta_st / 12.0)).clamp(50.0, 1_200.0);
            }
        }

        // Pitch-adaptive high/low register tuning (UTAU g-flag-style core stabilization).
        let (reg_warp, reg_tilt) = register_adaptation(
            target_f0_hz,
            &self.model.speaker.register,
            self.model.speaker.f0_mean_hz,
        );
        self.reg_tilt_curr = if ev.is_silence { 0.0 } else { reg_tilt };
        if !ev.is_silence && reg_warp.abs() > 1e-4 {
            let mut reg_lsp = [0.0_f32; MAX_LSP_ORDER];
            warp_lsp_formants(
                &target_lsp[..self.lsp_order],
                reg_warp,
                &mut reg_lsp[..self.lsp_order],
            );
            target_lsp[..self.lsp_order].copy_from_slice(&reg_lsp[..self.lsp_order]);
        }

        for i in 0..self.lsp_order {
            self.cur_lsp[i] += smooth * (target_lsp[i] - self.cur_lsp[i]);
        }
        enforce_lsp_stability(&mut self.cur_lsp[..self.lsp_order]);

        let mut a_tmp = [0.0_f32; MAX_LSP_ORDER];
        lsp_to_lpc_and_parcor_at_rate(
            &self.cur_lsp[..self.lsp_order],
            self.model.sample_rate,
            &mut a_tmp[..self.lsp_order],
            &mut self.k_curr[..self.lsp_order],
        );
        let (pf_mu, pf_inv_g_den) = prepare_postfilter(
            &a_tmp[..self.lsp_order],
            self.k_curr[0],
            self.params.clarity,
            self.model.sample_rate,
            &mut self.pf_a_num_curr[..self.lsp_order],
            &mut self.pf_k_den_curr[..self.lsp_order],
        );
        self.pf_mu_curr = pf_mu;
        self.pf_inv_g_den_curr = pf_inv_g_den;

        self.gain_curr = target_gain;
        self.ap_curr = target_ap;

        // Quantize continuous pitch in log-frequency, then layer vibrato LFO (+/- 1 semitone)
        // with gentle musical bloom on sustained vowels so brief syllables stay crisp.
        let f0_q = self
            .pitch_quantizer
            .process(target_f0_hz, self.params.pitch_quantize);
        let vib_mult = if self.params.vibrato_depth > 0.0 && !ev.is_silence {
            let rel_ms = (rel_samples as f32) * 1000.0 / (self.model.sample_rate as f32);
            let vib_env = ((rel_ms - 25.0) / 95.0).clamp(0.25, 1.0);
            let t_sec = (self.rendered_samples as f32) / (self.model.sample_rate as f32);
            let vib_semi = self.params.vibrato_depth
                * vib_env
                * (2.0 * PI * self.params.vibrato_rate_hz * t_sec).sin();
            2.0_f32.powf(vib_semi / 12.0)
        } else {
            1.0
        };
        self.f0_curr = (f0_q * vib_mult).clamp(50.0, 1_200.0);

        // Smooth voicing gate: high on voiced phones, 0.0 on silence & unvoiced consonants.
        let raw_gate = if ev.is_silence || !ev.is_voiced || target_gain <= 1e-4 {
            0.0
        } else {
            (1.0 - target_ap[0]).clamp(0.0, 1.0)
        };
        self.voiced_gate_curr += 0.35 * (raw_gate - self.voiced_gate_curr);
        if self.voiced_gate_curr < 1e-4 {
            self.voiced_gate_curr = 0.0;
        }
    }
}

fn eval_three_point_linear(v0: f32, v1: f32, v2: f32, u: f32) -> f32 {
    let p = u.clamp(0.0, 1.0);
    if p <= 0.5 {
        let s = 0.5 - 0.5 * (PI * (p * 2.0)).cos();
        v0 + s * (v1 - v0)
    } else {
        let s = 0.5 - 0.5 * (PI * ((p - 0.5) * 2.0)).cos();
        v1 + s * (v2 - v1)
    }
}

fn eval_three_point_log_f0(f0: f32, f1: f32, f2: f32, u: f32) -> f32 {
    if (f0 - f1).abs() < 1e-3 && (f2 - f1).abs() < 1e-3 {
        return f1;
    }
    let l0 = f0.max(40.0).ln();
    let l1 = f1.max(40.0).ln();
    let l2 = f2.max(40.0).ln();
    eval_three_point_linear(l0, l1, l2, u).exp().clamp(50.0, 1_200.0)
}

fn make_neutral_lsp(order: usize) -> [f32; MAX_LSP_ORDER] {
    let mut arr = [0.0_f32; MAX_LSP_ORDER];
    let step = PI / ((order + 1) as f32);
    for (i, w) in arr.iter_mut().take(order).enumerate() {
        *w = step * ((i + 1) as f32);
    }
    arr
}
