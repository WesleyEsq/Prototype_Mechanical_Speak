//! Thin WAV audition CLI shell for Mechanical_Speak (Phase 1).

use std::env;
use std::fs;
use std::process::ExitCode;

use ms_engine::VoiceModel;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.as_slice() {
        [flag, path] if flag == "--check" => check_model(path),
        [flag] if flag == "--help" || flag == "-h" => {
            print_usage();
            ExitCode::SUCCESS
        }
        _ => {
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn check_model(path: &str) -> ExitCode {
    let bytes = match fs::read(path) {
        Ok(data) => data,
        Err(err) => {
            eprintln!("error: failed to read '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };

    match VoiceModel::from_json_bytes(&bytes) {
        Ok(model) => {
            println!(
                "ok: {} ({}) | lang={} | {} Hz | lsp_order={} | phones={}/56",
                model.voice_id,
                model.display_name,
                model.base_lang.as_code(),
                model.sample_rate,
                model.lsp_order,
                model.phones.len()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_usage() {
    println!(
        "ms_cli (Mechanical_Speak Phase 1 scaffold)\n\
         Usage:\n\
         \tms_cli --check <voice.msv.json>   Validate a voice model file\n\
         \tms_cli --help                     Show this help message"
    );
}
