mod analytics;
mod cli;
mod conversion;
mod disk_cache;
mod draft;
mod gpu_benchmark;
mod kv_cache;
mod local_model;
mod local_resource_planning;
#[cfg(unix)]
mod managed;
mod model_source;
mod multi_model;
mod native_logging;
mod onnx;
mod receipts;
mod residency;
mod runtime;
mod serve;
mod serve_settings;
mod speech;
mod startup_receipt;
mod tuning;

use anyhow::Context;
use anyhow::Result;
use cli::{Cli, Command, OutputFormat};
use std::io::IsTerminal;
use std::sync::Arc;

/// Stack for the thread that drives the application future. The process main
/// thread gets 1 MiB on Windows (8 MiB on Linux), which an unoptimized build
/// overflows when model preparation needs deeply nested native calls.
const APPLICATION_STACK_SIZE: usize = 8 * 1024 * 1024;

fn main() -> std::process::ExitCode {
    let startup_warnings = prepare_model_download_directories();
    let cli = match parse_cli() {
        Ok(Some(cli)) => cli,
        Ok(None) => return std::process::ExitCode::SUCCESS,
        Err(error) => {
            let _ = skippy_commands::console::failure(&error);
            return std::process::ExitCode::FAILURE;
        }
    };
    // Spawned only after the environment above is prepared: no other thread
    // may exist while it is mutated.
    let application = std::thread::Builder::new()
        .name("skippy-main".to_string())
        .stack_size(APPLICATION_STACK_SIZE)
        .spawn(move || run_application(cli, startup_warnings));
    match application {
        Ok(handle) => handle
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic)),
        Err(error) => {
            let _ = skippy_commands::console::failure(&error.into());
            std::process::ExitCode::FAILURE
        }
    }
}

fn run_application(cli: Cli, startup_warnings: Vec<String>) -> std::process::ExitCode {
    let capture = matches!(&cli.command, Command::Serve(args) if args.native_startup_receipt)
        .then(|| Arc::new(startup_receipt::StartupCapture::new()));
    let native_logs = Arc::new(native_logging::NativeDiagnostics::new(cli.debug, capture));
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = skippy_commands::console::failure(&error.into());
            return std::process::ExitCode::FAILURE;
        }
    };
    let result = runtime.block_on(run_main(cli, startup_warnings, native_logs.clone()));
    runtime.shutdown_timeout(std::time::Duration::from_secs(1));
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            native_logs.flush_on_error();
            let _ = skippy_commands::console::failure(&error);
            // a receipt audit that did not pass names its own exit code
            receipts::audit_exit_code(&error).unwrap_or(std::process::ExitCode::FAILURE)
        }
    }
}

fn prepare_model_download_directories() -> Vec<String> {
    let _ = skippy_model_hf::configure_hf_tls_provider();
    match skippy_model_hf::prepare_cli_download_directories() {
        Ok(prepared) => {
            let warnings = prepared
                .fallbacks
                .iter()
                .map(|fallback| format!("⚠ {fallback}"))
                .collect();
            // SAFETY: This runs in synchronous main before Tokio creates worker threads.
            unsafe { prepared.apply_to_process_environment() };
            warnings
        }
        Err(error) => vec![format!(
            "⚠ Unable to prepare model download directories: {error:#}. Model downloads may fail; set SKIPPY_DATA_DIR to a writable directory."
        )],
    }
}

async fn run_main(
    cli: Cli,
    startup_warnings: Vec<String>,
    native_logs: Arc<native_logging::NativeDiagnostics>,
) -> Result<()> {
    let output = match (&cli.command, cli.output) {
        (Command::Serve(args), OutputFormat::Auto) if args.print_effective_config => {
            OutputFormat::Json
        }
        (Command::Models { command }, _) if command.json() => OutputFormat::Json,
        (Command::Serve(_), OutputFormat::Auto) if !std::io::stdout().is_terminal() => {
            OutputFormat::Jsonl
        }
        (Command::Models { .. } | Command::Prompt(_), OutputFormat::Auto) => OutputFormat::Human,
        _ => cli.output,
    };
    skippy_commands::console::install(output.into());
    for warning in startup_warnings {
        skippy_commands::console::status(&warning)?;
    }
    analytics::init(&cli.command);
    let family = analytics::family(&cli.command);
    let result = run_command(cli, native_logs).await;
    if !matches!(family, "serve" | "analytics" | "tune_trial") {
        analytics::record_command(family, result.is_ok());
    }
    skippy_analytics::shutdown().await;
    result
}

async fn run_command(cli: Cli, native_logs: Arc<native_logging::NativeDiagnostics>) -> Result<()> {
    if matches!(&cli.command, Command::Prompt(_))
        && skippy_commands::console::mode() != skippy_commands::console::OutputMode::Human
    {
        anyhow::bail!("interactive prompt requires human output; agents should call the API");
    }
    if let Command::Serve(args) = &cli.command {
        serve::validate(args)?;
    }
    #[cfg(feature = "dynamic-native-runtime")]
    let automatic_runtime = cli.native_runtime.bundle_dirs.is_empty()
        && cli.native_runtime.release.is_none()
        && cli.native_runtime.selection.is_none();
    let native_options = runtime::resolve_options(cli.native_runtime)?;
    #[cfg(feature = "dynamic-native-runtime")]
    if matches!(
        &cli.command,
        Command::PlanSplit(_) | Command::AuditReceipt(_) | Command::RecheckReceipt(_)
    ) {
        runtime::prepare_native_runtime(&native_options, automatic_runtime).await?;
    }
    let startup_receipt = native_logs.startup_receipt();
    // The serve path loads the native runtime later, inside `serve`; keep a handle so the log
    // callbacks can be installed once that load has happened.
    #[cfg(feature = "dynamic-native-runtime")]
    let native_logs_for_serve = native_logs.clone();
    skippy_runtime::logging::set_native_log_sink(native_logs);
    match cli.command {
        Command::Doctor { device_inventory } => runtime::doctor(&native_options, device_inventory),
        Command::GpuBenchmark { timeout_secs } => {
            gpu_benchmark::run(&native_options, timeout_secs).await
        }
        Command::KvCache(args) => kv_cache::run(args).await,
        Command::Prompt(args) => {
            tokio::task::spawn_blocking(move || {
                skippy_commands::prompt::run(skippy_commands::prompt::PromptCommand {
                    endpoint: args.endpoint,
                    model: args.model,
                    max_new_tokens: args.max_new_tokens,
                    raw: args.raw,
                    no_think: args.no_think,
                    history_path: args.history_path,
                })
            })
            .await?
        }
        Command::Serve(args) => {
            let session = analytics::ServeSession::start(args.stage_transport.is_some());
            #[cfg(feature = "dynamic-native-runtime")]
            let needs_native_runtime = !args.print_effective_config || args.public.config.is_none();
            let prepare_native = async {
                #[cfg(feature = "dynamic-native-runtime")]
                if needs_native_runtime {
                    runtime::prepare_native_runtime(&native_options, automatic_runtime).await?;
                    // Installing the sink before the native libraries are loaded does nothing:
                    // the callbacks can only be set on a loaded library. Install again now that
                    // serving has loaded it, so native logs reach the diagnostic buffer and the
                    // startup receipt instead of going raw to stderr.
                    skippy_runtime::logging::set_native_log_sink(native_logs_for_serve);
                }
                Ok(())
            };
            let served = serve::run(*args, prepare_native, startup_receipt).await;
            session.finish(served.is_ok());
            skippy_serving::telemetry::finish_process_telemetry();
            served
        }
        #[cfg(unix)]
        Command::ServeManaged(args) => managed::serve(args, native_options).await,
        #[cfg(unix)]
        Command::Manage(args) => managed::manage(args).await,
        Command::Tune(args) => tuning::run(args).await,
        Command::TuneTrial { input } => tuning::run_trial(input).await,
        Command::Models { command } => skippy_commands::models::run_standalone(&command).await,
        Command::PlanSplit(args) => skippy_commands::split::run(args.into()),
        Command::AuditReceipt(args) => receipts::audit(args).await,
        Command::RecheckReceipt(args) => receipts::recheck(args).await,
        Command::Runtime { command } => {
            skippy_commands::runtime::run(
                command.into(),
                &runtime::command_options(&native_options),
            )
            .await
        }
        Command::ExampleConfig => {
            skippy_commands::console::write_json(&skippy_config::example_config())
        }
        Command::Analytics { command } => analytics::run(command),
    }
}

fn parse_cli() -> Result<Option<Cli>> {
    match serve_settings::parse(std::env::args_os()) {
        Ok(cli) => Ok(Some(cli)),
        Err(error)
            if matches!(
                error.downcast_ref::<clap::Error>().map(clap::Error::kind),
                Some(clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion)
            ) =>
        {
            error
                .downcast_ref::<clap::Error>()
                .context("expected clap help")?
                .print()?;
            Ok(None)
        }
        Err(error) => {
            if requested_jsonl_output() {
                skippy_commands::console::install(skippy_commands::console::OutputMode::Jsonl);
            }
            Err(error)
        }
    }
}

fn requested_jsonl_output() -> bool {
    let args = std::env::args_os().collect::<Vec<_>>();
    args.windows(2)
        .any(|pair| pair[0] == "--output" && pair[1] == "jsonl")
        || args.iter().any(|arg| arg == "--output=jsonl")
}

fn shutdown_signal() -> Result<impl std::future::Future<Output = ()> + Send + 'static> {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .context("install SIGTERM handler")?;
        let mut interrupt =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
                .context("install SIGINT handler")?;
        Ok(async move {
            tokio::select! {
                _ = interrupt.recv() => {}
                _ = terminate.recv() => {}
            }
        })
    }
    #[cfg(windows)]
    {
        // Subscribe before serving starts: supervisors stop Windows process
        // groups with CTRL_BREAK_EVENT, while interactive users send Ctrl-C.
        let mut interrupt = tokio::signal::windows::ctrl_c().context("install Ctrl-C handler")?;
        let mut terminate =
            tokio::signal::windows::ctrl_break().context("install Ctrl-Break handler")?;
        Ok(async move {
            tokio::select! {
                _ = interrupt.recv() => {}
                _ = terminate.recv() => {}
            }
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        Ok(async {
            if let Err(error) = tokio::signal::ctrl_c().await {
                let _ = skippy_events::diagnostics::emit(
                    skippy_events::diagnostics::ServingDiagnostic::Warning {
                        message: format!("interrupt handler failed: {error}"),
                        context: None,
                    },
                );
            }
        })
    }
}
