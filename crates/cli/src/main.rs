//! Thin WAV audition CLI shell for Mechanical_Speak (Phase 1).

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use ms_engine::g2p::text_to_tokens;
use ms_engine::prosody::plan_prosody;
use ms_engine::{
    Language, PhoneEvent, PhoneId, ProsodyOverrides, ProsodyParams, UtteranceStream, VoiceModel,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return if args.is_empty() {
            ExitCode::from(2)
        } else {
            ExitCode::SUCCESS
        };
    }

    if args[0] == "--check" {
        if let Some(path) = args.get(1) {
            return check_model(path);
        }
        eprintln!("error: --check requires a model path");
        return ExitCode::from(2);
    }

    run_render(&args)
}

fn check_model(path: &str) -> ExitCode {
    match load_model(path) {
        Ok(model) => {
            println!(
                "ok: {} ({}) | lang={} | {} Hz | lsp_order={} | phones={}/56 | presets={}",
                model.voice_id,
                model.display_name,
                model.base_lang.as_code(),
                model.sample_rate,
                model.lsp_order,
                model.phones.len(),
                model.emotion_presets.len()
            );
            ExitCode::SUCCESS
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn parse_f32_flag(flag: &str, v: &str) -> Result<f32, ExitCode> {
    v.parse::<f32>().map_err(|_| {
        eprintln!("error: invalid {flag} value '{v}'");
        ExitCode::from(2)
    })
}

fn run_render(args: &[String]) -> ExitCode {
    let mut model_path = "voices/mech_starter.msv.json".to_owned();
    let mut phones_arg: Option<String> = None;
    let mut text_arg: Option<String> = None;
    let mut lang_arg: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut preset_arg: Option<String> = None;
    let mut f0_override: Option<f32> = None;
    let mut dur_override: Option<f32> = None;
    let mut show_phones = false;
    let mut overrides = ProsodyOverrides::default();

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if flag == "--show-phones" {
            show_phones = true;
            i += 1;
            continue;
        }
        let next = args.get(i + 1);
        match (flag, next) {
            ("--model", Some(v)) => model_path = v.clone(),
            ("--phones", Some(v)) => phones_arg = Some(v.clone()),
            ("--text", Some(v)) => text_arg = Some(v.clone()),
            ("--lang", Some(v)) => lang_arg = Some(v.clone()),
            ("--out", Some(v)) => out_path = Some(v.clone()),
            ("--preset", Some(v)) => preset_arg = Some(v.clone()),
            ("--f0", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => f0_override = Some(n),
                Err(code) => return code,
            },
            ("--dur", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => dur_override = Some(n),
                Err(code) => return code,
            },
            ("--pitch", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.pitch_shift_semitones = Some(n),
                Err(code) => return code,
            },
            ("--quantize", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.pitch_quantize = Some(n),
                Err(code) => return code,
            },
            ("--expressiveness", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.expressiveness = Some(n),
                Err(code) => return code,
            },
            ("--speed", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.speed = Some(n),
                Err(code) => return code,
            },
            ("--volume", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.volume = Some(n),
                Err(code) => return code,
            },
            ("--vibrato", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.vibrato_depth = Some(n),
                Err(code) => return code,
            },
            ("--vibrato-rate", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.vibrato_rate_hz = Some(n),
                Err(code) => return code,
            },
            ("--jitter", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.jitter = Some(n),
                Err(code) => return code,
            },
            ("--shimmer", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.shimmer = Some(n),
                Err(code) => return code,
            },
            ("--breathiness", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.breathiness = Some(n),
                Err(code) => return code,
            },
            ("--warp", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.tract_warp = Some(n),
                Err(code) => return code,
            },
            ("--clarity", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.clarity = Some(n),
                Err(code) => return code,
            },
            ("--metallic", Some(v)) => match parse_f32_flag(flag, v) {
                Ok(n) => overrides.metallic_resonance = Some(n),
                Err(code) => return code,
            },
            _ => {
                eprintln!("error: unknown or incomplete option '{flag}'");
                print_usage();
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    if phones_arg.is_none() && text_arg.is_none() {
        eprintln!("error: either --text or --phones is required");
        print_usage();
        return ExitCode::from(2);
    }
    let Some(out_file) = out_path else {
        eprintln!("error: --out is required");
        print_usage();
        return ExitCode::from(2);
    };

    let model = match load_model(&model_path) {
        Ok(m) => Arc::new(m),
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    let params = match ProsodyParams::resolve(&model, preset_arg.as_deref(), &overrides) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::from(2);
        }
    };

    let events = if let Some(text) = text_arg {
        let lang = match lang_arg.as_deref() {
            Some(code) => match Language::parse(code) {
                Ok(l) => l,
                Err(err) => {
                    eprintln!("error: {err}");
                    return ExitCode::from(2);
                }
            },
            None => model.base_lang,
        };
        let tokens = match text_to_tokens(&text, lang) {
            Ok(t) => t,
            Err(err) => {
                eprintln!("error: {err}");
                return ExitCode::from(2);
            }
        };
        if show_phones {
            let line: Vec<&str> = tokens.iter().map(|t| t.phone.as_symbol()).collect();
            println!("phones ({}): {}", lang.as_code(), line.join(" "));
        }
        plan_prosody(&tokens, &model, &params)
    } else {
        let phones_str = phones_arg.unwrap_or_default();
        let f0 = f0_override.unwrap_or(model.speaker.f0_mean_hz);
        let mut evs = Vec::new();
        for sym in phones_str.split_whitespace() {
            let Some(phone) = PhoneId::from_symbol(sym) else {
                eprintln!("error: unknown X-SAMPA phone symbol '{sym}'");
                return ExitCode::from(2);
            };
            let duration_ms = dur_override.unwrap_or_else(|| model.base_duration_ms(phone));
            evs.push(PhoneEvent::steady(phone, duration_ms, f0, 1.0));
        }
        evs.push(PhoneEvent::steady(PhoneId::SIL, 80.0, f0, 1.0));
        evs
    };

    let start = Instant::now();
    let mut stream = match UtteranceStream::new(Arc::clone(&model), events, params) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut pcm = Vec::new();
    let mut frame = vec![0.0_f32; stream.frame_samples()];
    while !stream.is_finished() {
        let n = stream.render_frame(&mut frame);
        if n == 0 {
            break;
        }
        pcm.extend_from_slice(&frame[..n]);
    }
    let elapsed_s = start.elapsed().as_secs_f64();

    if let Err(err) = write_wav_pcm16(Path::new(&out_file), stream.sample_rate(), &pcm) {
        eprintln!("error: failed to write WAV '{out_file}': {err}");
        return ExitCode::FAILURE;
    }

    let audio_s = (pcm.len() as f64) / (stream.sample_rate() as f64);
    let peak = pcm.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    let rms = if pcm.is_empty() {
        0.0
    } else {
        (pcm.iter().map(|&s| s * s).sum::<f32>() / (pcm.len() as f32)).sqrt()
    };
    let rtf = if audio_s > 0.0 {
        elapsed_s / audio_s
    } else {
        0.0
    };
    println!(
        "wrote {out_file} | {:.2}s @ {} Hz | peak={:.3} | rms={:.3} | rtf={:.4}",
        audio_s,
        stream.sample_rate(),
        peak,
        rms,
        rtf
    );
    ExitCode::SUCCESS
}

fn load_model(path: &str) -> Result<VoiceModel, String> {
    let bytes = fs::read(path).map_err(|err| format!("failed to read '{path}': {err}"))?;
    VoiceModel::from_json_bytes(&bytes).map_err(|err| err.to_string())
}

/// Minimal pure-std 16-bit mono RIFF PCM WAV writer.
fn write_wav_pcm16(path: &Path, sample_rate: u32, samples: &[f32]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36_u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;

    w.write_all(b"RIFF")?;
    w.write_all(&riff_size.to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16_u32.to_le_bytes())?;
    w.write_all(&1_u16.to_le_bytes())?;
    w.write_all(&1_u16.to_le_bytes())?;
    w.write_all(&sample_rate.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&2_u16.to_le_bytes())?;
    w.write_all(&16_u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        w.write_all(&q.to_le_bytes())?;
    }
    w.flush()
}

fn print_usage() {
    println!(
        "ms_cli (Mechanical_Speak Phase 1 audition runner)\n\
         Usage:\n\
         \tms_cli --check <voice.msv.json>\n\
         \tms_cli --text \"System online.\" --lang en --out <out.wav> [options]\n\
         \tms_cli --phones \"k a s a t a\" --out <out.wav> [options]\n\
         Options:\n\
         \t--model <path>         Voice model JSON (default: voices/mech_starter.msv.json)\n\
         \t--lang <en|ja|es>      Language for --text (default: model base_lang)\n\
         \t--show-phones          Print resolved X-SAMPA phone sequence\n\
         \t--preset <name>        Emotion preset (neutral | expressive | cheerful_high | cool_low | deadpan | soft | singing | robotic)\n\
         \t--f0 <hz>              Base pitch in Hz (--phones mode)\n\
         \t--dur <ms>             Override phone duration (--phones mode)\n\
         \t--pitch <-12..12>      Pitch shift in semitones\n\
         \t--quantize <0..1>      12-TET pitch quantization\n\
         \t--expressiveness <0..2> Pitch & dynamic expressiveness scale\n\
         \t--speed <0.5..2.0>     Speaking speed multiplier\n\
         \t--volume <0..1.5>      Master output gain\n\
         \t--vibrato <0..1>       Vibrato depth\n\
         \t--vibrato-rate <3..8>  Vibrato LFO frequency in Hz\n\
         \t--jitter <0..1>        Pitch micro-variation\n\
         \t--shimmer <0..1>       Amplitude micro-variation\n\
         \t--breathiness <0..1>   Upper-band aspiration air\n\
         \t--warp <-0.35..0.35>   Vocal-tract frequency warp\n\
         \t--clarity <0..1>       Adaptive postfilter strength\n\
         \t--metallic <0..1>      Metallic comb/chassis/source sheen"
    );
}
