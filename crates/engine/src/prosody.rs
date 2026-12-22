//! Charismatic prosody, intra-phone F0 contours, dynamic loudness arcs, and duration
//! elasticity (`REQ-01`, `REQ-03`).
//!
//! Converts `G2pToken` streams into timed `PhoneEvent`s with expressive phrase melodies
//! (`. , ! ?`), smooth syllable-level F0 curves (onset scoops, melodic peaks, portamento
//! glides), Japanese H/L pitch accent, dynamic syllable loudness arcs, consonant-cluster
//! compression, and plosive/vowel speed elasticity.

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
    let expressiveness = params.expressiveness.clamp(0.0, 2.0);
    let mut events = Vec::with_capacity(tokens.len() + 4);

    // Split token stream into prosodic phrases delimited by Clause / Statement / Exclamation / Question.
    let mut phrase_start = 0usize;
    while phrase_start < tokens.len() {
        let mut phrase_end = phrase_start;
        while phrase_end < tokens.len() {
            let b = tokens[phrase_end].boundary_after;
            phrase_end += 1;
            if matches!(
                b,
                Boundary::Clause | Boundary::Statement | Boundary::Exclamation | Boundary::Question
            ) {
                break;
            }
        }
        let phrase = &tokens[phrase_start..phrase_end];
        let phrase_boundary = phrase
            .last()
            .map(|t| t.boundary_after)
            .unwrap_or(Boundary::Statement);

        plan_phrase(
            phrase,
            phrase_boundary,
            f0_base,
            speed,
            expressiveness,
            model,
            &mut events,
        );
        phrase_start = phrase_end;
    }

    // Ensure every utterance ends with a short decay silence tail.
    let trailing_sil = events.last().map(|e| e.phone == PhoneId::SIL).unwrap_or(false);
    if !trailing_sil {
        events.push(PhoneEvent::steady(PhoneId::SIL, 80.0, f0_base, 1.0));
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

fn is_vowel_manner(manner: PhoneManner) -> bool {
    matches!(manner, PhoneManner::Vowel | PhoneManner::Diphthong)
}

#[allow(clippy::too_many_arguments)]
fn plan_phrase(
    phrase: &[G2pToken],
    phrase_boundary: Boundary,
    f0_base: f32,
    speed: f32,
    expressiveness: f32,
    model: &VoiceModel,
    out: &mut Vec<PhoneEvent>,
) {
    let n = phrase.len();
    if n == 0 {
        return;
    }
    let denom = (n.saturating_sub(1)).max(1) as f32;

    // Pass 1: compute linguistic semitone targets scaled by speaker style + runtime expressiveness.
    let style = &model.speaker.prosody;
    let base_range_scale = if style.pitch_range_scale.is_finite() {
        style.pitch_range_scale.clamp(0.2, 2.5)
    } else {
        1.0
    };
    let expr_pitch = 0.25 + 0.75 * expressiveness;
    let range_scale = (base_range_scale * expr_pitch).clamp(0.15, 3.2);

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
    let excl_boost = if style.exclamation_boost_st.is_finite() {
        style.exclamation_boost_st.clamp(0.0, 6.0)
    } else {
        2.6
    };
    let question_rise = if style.question_rise_st.is_finite() {
        style.question_rise_st.clamp(0.0, 8.0)
    } else {
        3.2
    };
    let dyn_range = if style.dynamic_range.is_finite() {
        (style.dynamic_range.clamp(0.0, 1.0) * (0.25 + 0.75 * expressiveness)).clamp(0.0, 0.90)
    } else {
        0.38
    };
    let onset_scoop = if style.onset_scoop_st.is_finite() {
        style.onset_scoop_st.clamp(-3.0, 2.0) * (0.35 + 0.65 * expressiveness)
    } else {
        0.0
    };

    // Locate first and nuclear (last) primary stress indices to shape lively phrase focus arcs.
    let first_primary = phrase.iter().position(|t| t.stress == Stress::Primary);
    let last_primary = phrase.iter().rposition(|t| t.stress == Stress::Primary);
    let is_ja_phrase = phrase.iter().any(|t| t.pitch_high.is_some());

    let mut semis = vec![0.0_f32; n];
    for (i, tok) in phrase.iter().enumerate() {
        let pos = (i as f32) / denom;
        let remaining_from_end = n - 1 - i;

        // Phrase baseline: energetic arch on exclamations, gentle declination on statements.
        let mut semi = match phrase_boundary {
            Boundary::Exclamation => (0.55 * excl_boost) - (0.35 * declination) * pos,
            _ => (0.45 * declination) - declination * pos,
        };

        if let Some(high) = tok.pitch_high {
            // Japanese H/L mora accent with natural upbeat/downstep charisma.
            semi += if high { 1.45 } else { -1.15 };
            if phrase_boundary == Boundary::Exclamation && high {
                semi += 0.35 * excl_boost;
            }
        } else {
            match tok.stress {
                Stress::Primary => {
                    semi += stress_boost;
                    // Focus prominence on opening accent & nuclear (climax) accent.
                    if first_primary == Some(i) {
                        semi += 0.55;
                    }
                    if last_primary == Some(i) {
                        semi += if phrase_boundary == Boundary::Exclamation {
                            0.70 * excl_boost
                        } else {
                            0.65
                        };
                    }
                }
                Stress::Secondary => semi += stress_boost * 0.38,
                Stress::Unstressed => {
                    if tok.phone.as_symbol() == "@" {
                        semi -= 0.55;
                    } else if is_vowel_manner(tok.phone.manner()) {
                        semi -= 0.28;
                    }
                }
            }
        }

        // Expressive phrase-final intonation across the last 4 phones.
        if remaining_from_end <= 3 {
            let tail_t = 1.0 - (remaining_from_end as f32) / 4.0; // 0.25 -> 1.0
            match phrase_boundary {
                Boundary::Question => {
                    // Brief expressive setup dip before soaring question rise.
                    if remaining_from_end == 3 {
                        semi -= 0.55;
                    } else {
                        let rise_t = (1.0 - (remaining_from_end as f32) / 3.0).clamp(0.0, 1.0);
                        semi += question_rise * (0.25 + 0.75 * rise_t);
                    }
                }
                Boundary::Exclamation => {
                    // Buoyant energetic lift that stays bright instead of drooping.
                    semi += 0.35 * excl_boost * (1.0 - 0.35 * tail_t);
                }
                Boundary::Clause => semi += 1.05 * tail_t,
                Boundary::Statement => semi -= 1.85 * tail_t,
                Boundary::None | Boundary::Word => {}
            }
        }
        // Smooth soft-limiting keeps expressive contours musical and intelligible
        // (max ~[-4.8, +5.4] st within a phrase) without erratic multi-octave warbles.
        let scaled = semi * range_scale;
        semis[i] = if scaled >= 0.0 {
            5.4 * (scaled / 5.4).tanh()
        } else {
            4.8 * (scaled / 4.8).tanh()
        };
    }

    // Pass 2: smooth semitone contour ([0.25, 0.50, 0.25] x passes) so lexical stress forms
    // natural melodic hills while keeping snappy synthetic/anime cadence.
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

    // Pass 3: emit timed PhoneEvents with intra-phone F0 curves, dynamic loudness arcs,
    // consonant-cluster compression, and duration elasticity.
    let semi_to_hz = |st: f32| -> f32 { (f0_base * 2.0_f32.powf(st / 12.0)).clamp(60.0, 960.0) };

    for (i, tok) in phrase.iter().enumerate() {
        let remaining_from_end = n - 1 - i;
        let manner = tok.phone.manner();
        let is_vowel = is_vowel_manner(manner);

        let cur_st = semis[i];
        let prev_st = if i > 0 { semis[i - 1] } else { cur_st };
        let next_st = if i + 1 < n { semis[i + 1] } else { cur_st };

        // Intra-phone curved F0: smooth portamento entry + expressive onset scoop on accented
        // vowels, melodic apex at center, and smooth portamento / phrase-final glide on exit.
        let mut start_st = 0.45 * prev_st + 0.55 * cur_st;
        let mut end_st = 0.60 * cur_st + 0.40 * next_st;

        if is_vowel {
            let prev_is_vowel = i > 0 && is_vowel_manner(phrase[i - 1].phone.manner());
            let accented = tok.stress == Stress::Primary
                || tok.pitch_high == Some(true)
                || phrase_boundary == Boundary::Exclamation;

            // Onset pitch scoop (しゃくり): lively upward scoop into accented vowel onsets,
            // kept subtle enough that short syllables remain effortless to understand.
            if !prev_is_vowel && accented {
                let scoop = if onset_scoop.abs() > 0.05 {
                    onset_scoop
                } else {
                    -0.65 * expressiveness
                };
                start_st = cur_st + scoop.clamp(-1.45, 0.85);
            } else if i == 0 && expressiveness > 0.3 {
                start_st = cur_st - (0.45 * expressiveness).min(0.8);
            }

            // Phrase-final vowel inflection glide (last 2 phones).
            if remaining_from_end <= 1 {
                match phrase_boundary {
                    Boundary::Question => {
                        end_st = cur_st + (1.25 * expr_pitch).clamp(0.35, 2.4);
                    }
                    Boundary::Clause => {
                        end_st = cur_st + (0.55 * expr_pitch).clamp(0.15, 1.3);
                    }
                    Boundary::Exclamation => {
                        end_st = cur_st + (0.35 * expr_pitch).clamp(0.1, 0.95);
                    }
                    Boundary::Statement => {
                        end_st = cur_st - (0.95 * expr_pitch).clamp(0.25, 1.9);
                    }
                    Boundary::None | Boundary::Word => {}
                }
            }
        }

        let f0_start_hz = semi_to_hz(start_st);
        let f0_hz = semi_to_hz(cur_st);
        let f0_end_hz = semi_to_hz(end_st);

        let mut dur = model.base_duration_ms(tok.phone);
        dur *= (tok.dur_scale_x100 as f32) / 100.0;

        match tok.stress {
            Stress::Primary => dur *= 1.24,
            Stress::Secondary => dur *= 1.06,
            Stress::Unstressed => {
                if tok.phone.as_symbol() == "@" {
                    dur *= 0.68;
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
            // Adjacent identical vowels across word boundary: shorten slightly.
            dur *= 0.82;
        }

        // Pre-pausal lengthening on final 2 phones of a clause/sentence.
        if remaining_from_end <= 1
            && matches!(
                phrase_boundary,
                Boundary::Clause | Boundary::Statement | Boundary::Exclamation | Boundary::Question
            )
        {
            dur *= if phrase_boundary == Boundary::Exclamation {
                1.20
            } else {
                1.15
            };
        }

        // Compensate plosives/taps so `UtteranceStream`'s `/ speed` stretches vowels more than stops.
        if matches!(manner, PhoneManner::Plosive | PhoneManner::Affricate)
            || tok.phone.as_symbol() == "4"
        {
            dur *= speed.powf(0.45);
        }

        // Dynamic syllable & phrase loudness arcs (replaces flat brick-wall amplitude).
        let mut gain_peak = match tok.stress {
            Stress::Primary => 1.0 + 0.24 * dyn_range,
            Stress::Secondary => 1.0 + 0.06 * dyn_range,
            Stress::Unstressed => {
                if tok.phone.as_symbol() == "@" {
                    1.0 - 0.30 * dyn_range
                } else if matches!(manner, PhoneManner::Vowel) {
                    1.0 - 0.16 * dyn_range
                } else {
                    1.0
                }
            }
        };
        if phrase_boundary == Boundary::Exclamation {
            gain_peak *= 1.0 + 0.14 * dyn_range;
        } else if phrase_boundary == Boundary::Statement && remaining_from_end == 0 {
            gain_peak *= 1.0 - 0.14 * dyn_range;
        }
        gain_peak = gain_peak.clamp(0.62, 1.32);

        let (gain_start, gain_end) = if is_vowel {
            let start_drop = 0.34 * dyn_range;
            let end_drop = if remaining_from_end <= 1 && phrase_boundary == Boundary::Statement {
                0.56 * dyn_range
            } else if remaining_from_end <= 1 && phrase_boundary == Boundary::Exclamation {
                0.22 * dyn_range
            } else {
                0.36 * dyn_range
            };
            (
                (gain_peak * (1.0 - start_drop)).clamp(0.42, gain_peak),
                (gain_peak * (1.0 - end_drop)).clamp(0.35, gain_peak),
            )
        } else {
            (gain_peak, gain_peak)
        };

        let min_dur = if is_vowel { 38.0 } else { 24.0 };
        out.push(PhoneEvent {
            phone: tok.phone,
            duration_ms: dur.clamp(min_dur, 480.0),
            f0_hz,
            gain_scale: gain_peak,
            f0_start_hz,
            f0_end_hz,
            gain_start,
            gain_end,
        });
    }

    // Insert punctuation pause.
    let pause_ms = match phrase_boundary {
        Boundary::Clause => 125.0,
        Boundary::Statement => 195.0,
        Boundary::Exclamation => 175.0,
        Boundary::Question => 200.0,
        Boundary::None | Boundary::Word => 0.0,
    };
    if pause_ms > 0.0 {
        out.push(PhoneEvent::steady(PhoneId::SIL, pause_ms, f0_base, 1.0));
    }
}
