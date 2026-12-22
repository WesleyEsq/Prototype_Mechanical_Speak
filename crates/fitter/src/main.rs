//! `ms_fit` CLI — offline 5-stage voice fitter for Mechanical_Speak (`REQ-04`, `REQ-05`).

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use ms_engine::VoiceModel;
use ms_fitter::{align, analyze, corpus, export, fit, run_all_stages, FitConfig};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help") {
        print_help();
        return ExitCode::SUCCESS;
    }

    match args[0].as_str() {
        "run" => cmd_run(&args[1..]),
        "stage" => cmd_stage(&args[1..]),
        "audit" => cmd_audit(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand '{other}'");
            print_help();
            ExitCode::FAILURE
        }
    }
}

fn parse_common_flags(args: &[String]) -> Result<(PathBuf, FitConfig), String> {
    let mut project_dir: Option<PathBuf> = None;
    let mut cfg = FitConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--voice-id" => {
                i += 1;
                cfg.voice_id = args
                    .get(i)
                    .ok_or("--voice-id requires a value")?
                    .to_owned();
            }
            "--name" => {
                i += 1;
                cfg.display_name = args.get(i).ok_or("--name requires a value")?.to_owned();
            }
            "--preemph" => {
                i += 1;
                let raw = args.get(i).ok_or("--preemph requires a float")?;
                cfg.preemph = raw
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --preemph '{raw}'"))?;
            }
            "--lsp-order" => {
                i += 1;
                let raw = args.get(i).ok_or("--lsp-order requires an even integer")?;
                let ord = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --lsp-order '{raw}'"))?;
                cfg.lsp_order = Some(ord);
            }
            val if !val.starts_with('-') && project_dir.is_none() => {
                project_dir = Some(PathBuf::from(val));
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }
    let dir = project_dir.ok_or("missing <project_dir>")?;
    Ok((dir, cfg))
}

fn cmd_run(args: &[String]) -> ExitCode {
    let (dir, cfg) = match parse_common_flags(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    match run_all_stages(&dir, &cfg, None) {
        Ok(rep) => {
            println!(
                "exported {} ({} bytes | observed={}/{} phones | diphones={} | prior_warp={:+.3} | vowel_lsd={:.2} dB)",
                rep.audit.output_path.display(),
                rep.audit.bytes_written,
                rep.audit.observed_phones,
                rep.audit.total_phones,
                rep.diphone_count,
                rep.fitted_prior_tract_warp,
                rep.mean_vowel_lsd_db
            );
            println!(
                "audit rms: en={:.3} | ja={:.3} | es={:.3} | peak={:.3}",
                rep.audit.en_rms, rep.audit.ja_rms, rep.audit.es_rms, rep.audit.peak
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_stage(args: &[String]) -> ExitCode {
    let Some(stage_str) = args.first() else {
        eprintln!("error: usage: ms_fit stage <1..5> <project_dir> [OPTIONS]");
        return ExitCode::FAILURE;
    };
    let Ok(stage_num) = stage_str.parse::<u8>() else {
        eprintln!("error: invalid stage '{stage_str}', expected 1..=5");
        return ExitCode::FAILURE;
    };
    let (dir, cfg) = match parse_common_flags(&args[1..]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let res = match stage_num {
        1 => corpus::run_stage1(&dir).map(|m| {
            println!(
                "stage 1 complete: {} clips @ {} Hz",
                m.clips.len(),
                m.sample_rate
            );
        }),
        2 => align::run_stage2(&dir).map(|s| {
            println!("stage 2 complete: {} aligned clips", s.clips.len());
        }),
        3 => analyze::run_stage3_with_options(&dir, cfg.preemph, cfg.lsp_order).map(|f| {
            println!(
                "stage 3 complete: {} clips (lsp_order={}, chassis=[{:.0}, {:.0}] Hz, oq={:.2}, tilt={:+.2}, oe={:.2})",
                f.clips.len(),
                f.lsp_order,
                f.chassis_freqs_hz[0],
                f.chassis_freqs_hz[1],
                f.source_character.open_quotient,
                f.source_character.harmonic_tilt,
                f.source_character.odd_even_balance
            );
        }),
        4 => fit::run_stage4(&dir, &cfg.voice_id, &cfg.display_name).map(|s4| {
            println!(
                "stage 4 complete: observed={} phones, diphones={}, prior_warp={:+.3}, vowel_lsd={:.2} dB",
                s4.observed_phones, s4.diphone_count, s4.fitted_prior_tract_warp, s4.mean_vowel_lsd_db
            );
        }),
        5 => export::run_stage5(&dir).map(|a| {
            println!(
                "stage 5 complete: {} ({} bytes, peak={:.3})",
                a.output_path.display(),
                a.bytes_written,
                a.peak
            );
        }),
        _ => {
            eprintln!("error: stage must be in 1..=5");
            return ExitCode::FAILURE;
        }
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_audit(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("error: usage: ms_fit audit <model.msv.json>");
        return ExitCode::FAILURE;
    };
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read '{path}': {e}");
            return ExitCode::FAILURE;
        }
    };
    let model = match VoiceModel::from_json_str(&raw) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: invalid voice model: {e}");
            return ExitCode::FAILURE;
        }
    };
    match export::audit_model(&model) {
        Ok((en, ja, es, peak)) => {
            println!(
                "audit ok ({}): en_rms={en:.3} | ja_rms={ja:.3} | es_rms={es:.3} | peak={peak:.3}",
                model.voice_id
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("audit failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_help() {
    println!(
        "ms_fit — Mechanical_Speak offline 5-stage voice fitter\n\n\
         USAGE:\n  \
           ms_fit run <project_dir> [--voice-id <id>] [--name <display_name>] [--preemph <0..0.95>] [--lsp-order <12..48>]\n  \
           ms_fit stage <1..5> <project_dir> [OPTIONS]\n  \
           ms_fit audit <model.msv.json>"
    );
}
