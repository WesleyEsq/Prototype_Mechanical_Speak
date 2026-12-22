//! `ms_server` binary entry point — serves progressive Ogg Opus TTS API and chat web SPA.

use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use ms_server::routes::{build_router, AppState};
use tokio::net::TcpListener;

const DEFAULT_BIND: &str = "127.0.0.1:8080";
const DEFAULT_VOICES_DIR: &str = "voices";
const DEFAULT_STATIC_DIR: &str = "apps/chat-web/dist";

#[tokio::main]
async fn main() -> ExitCode {
    let mut bind_addr = DEFAULT_BIND.to_string();
    let mut voices_dir = PathBuf::from(DEFAULT_VOICES_DIR);
    let mut static_dir = Some(PathBuf::from(DEFAULT_STATIC_DIR));

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bind" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --bind requires an address (e.g. 127.0.0.1:8080)");
                    return ExitCode::FAILURE;
                };
                bind_addr = val;
            }
            "--voices-dir" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --voices-dir requires a directory path");
                    return ExitCode::FAILURE;
                };
                voices_dir = PathBuf::from(val);
            }
            "--static-dir" => {
                let Some(val) = args.next() else {
                    eprintln!("error: --static-dir requires a directory path");
                    return ExitCode::FAILURE;
                };
                static_dir = Some(PathBuf::from(val));
            }
            "--no-static" => {
                static_dir = None;
            }
            "-h" | "--help" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("error: unknown argument '{other}'");
                print_help();
                return ExitCode::FAILURE;
            }
        }
    }

    let addr: SocketAddr = match bind_addr.parse() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("error: invalid --bind address '{bind_addr}': {err}");
            return ExitCode::FAILURE;
        }
    };

    let state = match AppState::load_from_dir(&voices_dir) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let voices_loaded = state.voices_loaded();
    let serving_static = static_dir.as_ref().is_some_and(|p| p.is_dir());
    let app = build_router(state, static_dir.clone());

    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(err) => {
            eprintln!("error: failed to bind {addr}: {err}");
            return ExitCode::FAILURE;
        }
    };

    eprintln!(
        "ms_server listening on http://{addr} (voices={voices_loaded}, static={})",
        if serving_static {
            static_dir
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default()
        } else {
            "disabled".to_string()
        }
    );

    if let Err(err) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        eprintln!("server error: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

fn print_help() {
    println!(
        "ms_server — Mechanical_Speak progressive Ogg Opus HTTP server\n\n\
         USAGE:\n  ms_server [OPTIONS]\n\n\
         OPTIONS:\n  \
           --bind <ADDR>         Listen address [default: {DEFAULT_BIND}]\n  \
           --voices-dir <DIR>    Directory containing *.msv.json voice models [default: {DEFAULT_VOICES_DIR}]\n  \
           --static-dir <DIR>    Compiled chat-web SPA directory [default: {DEFAULT_STATIC_DIR}]\n  \
           --no-static           Disable static web UI serving\n  \
           -h, --help            Show this help message"
    );
}
