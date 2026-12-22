//! Prosody, duration elasticity, and F0 contour planning (`REQ-01`, `REQ-03`).
//!
//! Converts `G2pToken` streams into timed `PhoneEvent`s with smooth syllable-level
//! F0 arcs (declination, lexical stress hills, Japanese H/L pitch accent, `. , ? !`
//! boundary melodies), consonant-cluster compression, and plosive/vowel speed elasticity.

use crate::g2p::{Boundary, G2pToken, Stress};
use crate::model::{PhoneId, PhoneManner, ProsodyParams, VoiceModel};
use crate::synth::PhoneEvent;

/// Convert linguistic `G2pToken`s into timed `PhoneEvent`s ready for `UtteranceStream`.
pub fn plan_prosody(
    tokens: &[G2pToken],
    model: &VoiceModel,
    params: &ProsodyParams,
) -> Vec<PhoneEvent> {
    if tokens.is_empty() {
        return Vec::new();
    }

    let f0_base = model.speaker.f0_mean_hz.clamp(70.0, 700.0);
    let speed = params.speed.clamp(0.5, 2.0);
    let mut events = Vec::with_capacity(tokens.len() + 4);

    // Split token stream into prosodic phrases delimited by Clause / Statement / Question.
    let mut phrase_start = 0usize;
    while phrase_start < tokens.len() {
        let mut phrase_end = phrase_start;
        while phrase_end < tokens.len() {
            let b = tokens[phrase_end].boundary_after;
            phrase_end += 1;
            if matches!(
                b,
                Boundary::Clause | Boundary::Statement | Boundary::Question
            ) {
                break;
            }
        }
        let phrase = &tokens[phrase_start..phrase_end];
        let phrase_boundary = phrase
            .last()
            .map(|t| t.boundary_after)
            .unwrap_or(Boundary::Statement);

        plan_phrase(phrase, phrase_boundary, f0_base, speed, model, &mut events);
        phrase_start = phrase_end;
    }

    // Ensure every utterance ends with a short decay silence tail.
    let trailing_sil = events.last().map(|e| e.phone == PhoneId::SIL).unwrap_or(false);
    if !trailing_sil {
        events.push(PhoneEvent {
            phone: PhoneId::SIL,
            duration_ms: 80.0,
            f0_hz: f0_base,
            gain_scale: 1.0,
        });
    }

    events
}

fn is_consonant_manner(manner: PhoneManner) -> bool {
    matches!(
        manner,
        PhoneManner::Plosive
            | PhoneManner::Affricate
            | PhoneManner::Fricative
            | PhoneManner::Nasal
            | PhoneManner::Liquid
            | PhoneManner::Glide
    )
}

fn plan_phrase(
    phrase: &[G2pToken],
    phrase_boundary: Boundary,
    f0_base: f32,
    speed: f32,
    model: &VoiceModel,
    out: &mut Vec<PhoneEvent>,
) {
    let n = phrase.len();
    if n == 0 {
        return;
    }
    let denom = (n.saturating_sub(1)).max(1) as f32;

    // Pass 1: compute raw linguistic semitone targets scaled by speaker prosody style.
    let style = &model.speaker.prosody;
    let range_scale = if style.pitch_range_scale.is_finite() {
        style.pitch_range_scale.clamp(0.2, 2.5)
    } else {
        1.0
    };
    let declination = if style.declination_st.is_finite() {
        style.declination_st.clamp(0.0, 6.0)
    } else {
        2.0
    };
    let stress_boost = if style.stress_boost_st.is_finite() {
        style.stress_boost_st.clamp(0.0, 5.0)
    } else {
        1.5
    };
    let question_rise = if style.question_rise_st.is_finite() {
        style.question_rise_st.clamp(0.0, 8.0)
    } else {
        3.2
    };

    let mut semis = vec![0.0_f32; n];
    for (i, tok) in phrase.iter().enumerate() {
        let pos = (i as f32) / denom;
        let remaining_from_end = n - 1 - i;

        // Speaker-scaled base phrase declination (centered near 0.0 -> -0.2 st).
        let mut semi = (0.4 * declination) - declination * pos;

        if let Some(high) = tok.pitch_high {
            // Japanese H/L mora accent.
            semi += if high { 1.35 } else { -1.10 };
        } else {
            match tok.stress {
                Stress::Primary => semi += stress_boost,
                Stress::Secondary => semi += stress_boost * 0.34,
                Stress::Unstressed => {
                    if tok.phone.as_symbol() == "@" {
                        semi -= 0.4;
                    }
                }
            }
        }

        // Gradual phrase-final intonation across the last 4 phones.
        if remaining_from_end <= 3 {
            let tail_t = 1.0 - (remaining_from_end as f32) / 4.0; // 0.25 -> 1.0
            match phrase_boundary {
                Boundary::Question => semi += question_rise * tail_t,
                Boundary::Clause => semi += 0.7 * tail_t,
                Boundary::Statement => semi -= 1.6 * tail_t,
                Boundary::None | Boundary::Word => {}
            }
        }
        semis[i] = semi * range_scale;
    }

    // Pass 2: smooth semitone contour ([0.25, 0.50, 0.25] x passes) so lexical stress forms
    // natural melodic hills while allowing crisp voices (smooth_passes=1) to stay snappy.
    let is_ja_phrase = phrase.iter().any(|t| t.pitch_high.is_some());
    let base_passes = usize::from(style.smooth_passes.min(4));
    let smooth_passes = if is_ja_phrase {
        base_passes.min(1)
    } else {
        base_passes
    };
    let mut tmp = vec![0.0_f32; n];
    for _ in 0..smooth_passes {
        for i in 0..n {
            let prev = if i > 0 { semis[i - 1] } else { semis[i] };
            let next = if i + 1 < n { semis[i + 1] } else { semis[i] };
            tmp[i] = 0.25 * prev + 0.50 * semis[i] + 0.25 * next;
        }
        semis.copy_from_slice(&tmp);
    }

    // Pass 3: emit timed PhoneEvents with cluster compression & duration elasticity.
    for (i, tok) in phrase.iter().enumerate() {
        let remaining_from_end = n - 1 - i;
        let f0_hz = (f0_base * 2.0_f32.powf(semis[i] / 12.0)).clamp(60.0, 900.0);

        let mut dur = model.base_duration_ms(tok.phone);
        dur *= (tok.dur_scale_x100 as f32) / 100.0;

        let manner = tok.phone.manner();
        match tok.stress {
            Stress::Primary => dur *= 1.22,
            Stress::Secondary => dur *= 1.05,
            Stress::Unstressed => {
                if tok.phone.as_symbol() == "@" {
                    dur *= 0.70;
                } else if matches!(manner, PhoneManner::Vowel) {
                    dur *= 0.80;
                }
            }
        }

        // Consonant-cluster tightening (e.g., "s t", "s p", "b l") prevents broken words.
        if is_consonant_manner(manner) {
            let prev_is_c = i > 0 && is_consonant_manner(phrase[i - 1].phone.manner());
            let next_is_c = i + 1 < n && is_consonant_manner(phrase[i + 1].phone.manner());
            if prev_is_c || next_is_c {
                dur *= 0.76;
            }
        } else if i > 0 && phrase[i - 1].phone == tok.phone {
            // Adjacent identical vowels across word boundary (e.g. "para hablar"): shorten slightly.
            dur *= 0.82;
        }

        // Pre-pausal lengthening on final 2 phones of a clause/sentence.
        if remaining_from_end <= 1
            && matches!(
                phrase_boundary,
                Boundary::Clause | Boundary::Statement | Boundary::Question
            )
        {
            dur *= 1.15;
        }

        // Compensate plosives/taps so `UtteranceStream`'s `/ speed` stretches vowels more than stops.
        if matches!(manner, PhoneManner::Plosive | PhoneManner::Affricate)
            || tok.phone.as_symbol() == "4"
        {
            dur *= speed.powf(0.45);
        }

        let gain_scale = match tok.stress {
            Stress::Primary => 1.08,
            Stress::Secondary => 1.02,
            Stress::Unstressed => {
                if tok.phone.as_symbol() == "@" {
                    0.88
                } else if matches!(manner, PhoneManner::Vowel) {
                    0.93
                } else {
                    1.0
                }
            }
        };

        out.push(PhoneEvent {
            phone: tok.phone,
            duration_ms: dur.clamp(22.0, 480.0),
            f0_hz,
            gain_scale,
        });
    }

    // Insert punctuation pause.
    let pause_ms = match phrase_boundary {
        Boundary::Clause => 130.0,
        Boundary::Statement => 200.0,
        Boundary::Question => 200.0,
        Boundary::None | Boundary::Word => 0.0,
    };
    if pause_ms > 0.0 {
        out.push(PhoneEvent {
            phone: PhoneId::SIL,
            duration_ms: pause_ms,
            f0_hz: f0_base,
            gain_scale: 1.0,
        });
    }
}
