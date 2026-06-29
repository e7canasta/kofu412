// mana-launch — Pipeline orchestrator
// =======================================================
// Reads a generic TOML launch file, spawns all enabled
// components as child processes, monitors health, restarts.
//
// The launch file format is pipeline-agnostic. Any binary
// with `--config <path>` can be a component. mana-launch
// has zero knowledge of what the components do.
//
// ADR-0008: Each child receives a per-component config generated
// by the supervisor — [stream] + [bus] + params at the named section.
//
// Platform syscalls for MP-0001 process-group guarantees are
// encapsulated in process.rs with SAFETY invariants documented there.
#![deny(unsafe_code)]

use anyhow::Context;
use clap::Parser;

mod blackbox;
mod config;
mod process;
mod supervisor;

#[derive(Parser)]
#[command(name = "mana-launch", about = "Process supervisor: launches components from TOML config")]
struct Args {
    /// Path to launch TOML file (required unless --force-clean / --recover is used alone)
    #[arg(long)]
    config: Option<String>,

    /// Dry-run: print what would be launched without executing
    #[arg(long)]
    dry_run: bool,

    /// Nuclear cleanup: remove ALL leftover iceoryx2 state before launching.
    /// Only safe when no other pipeline shares this host (it deletes every
    /// /dev/shm/iox2_* segment, including live ones). Prefer --recover.
    #[arg(long)]
    force_clean: bool,

    /// Reclaim only the resources of dead nodes (crashed/SIGKILLed processes)
    /// and exit. Safe alongside other live pipelines. Without this flag the
    /// same dead-node recovery runs automatically before launching.
    #[arg(long)]
    recover: bool,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    if args.force_clean {
        // Nuclear option: remove ALL iceoryx2 state. Deletes live segments too,
        // so only safe when no other pipeline shares this host.
        tracing::info!("force-clean: removing ALL leftover iceoryx2 state");
        let removed = force_clean_shm();
        tracing::info!(segments = removed, "force-clean: done");
        if args.config.is_none() {
            return Ok(());
        }
    } else if args.recover {
        // Explicit recovery: reclaim only dead-node resources, report to stdout
        // (regardless of log level, like --dry-run), and exit if run alone.
        let report = mana_bus::cleanup_dead_nodes();
        println!("recover: reclaimed {} dead-node resource set(s)", report.cleaned);
        if report.failed > 0 {
            println!(
                "recover: {} dead node(s) could not be cleaned (try --force-clean)",
                report.failed
            );
        }
        if args.config.is_none() {
            return Ok(());
        }
    } else if !args.dry_run {
        // Automatic recovery before a real launch: reclaim resources of nodes
        // whose owning process has died (crash / SIGKILL without graceful
        // shutdown), which would otherwise surface as ServiceInCorruptedState.
        // Unlike force-clean this only touches confirmed-dead nodes, so it is
        // safe even when other pipelines share the host — a clinical box
        // recovers from an ungraceful crash with no operator step. Skipped on
        // --dry-run (which must not mutate system state).
        let report = mana_bus::cleanup_dead_nodes();
        if report.cleaned > 0 || report.failed > 0 {
            tracing::info!(
                cleaned = report.cleaned,
                failed = report.failed,
                "recover: reclaimed stale resources from dead iceoryx2 nodes"
            );
        }
        if report.failed > 0 {
            tracing::warn!(
                failed = report.failed,
                "some dead nodes could not be cleaned; if launch fails with \
                 ServiceInCorruptedState, run --force-clean."
            );
        }
    }

    let config_path = args
        .config
        .as_ref()
        .context("--config is required (or use --force-clean / --recover alone to clean)")?;
    let cfg = config::LaunchConfig::from_file(config_path)?;
    let streams = cfg.normalized_streams();

    if args.dry_run {
        for stream in &streams {
            let pipeline = supervisor::Pipeline::from_stream(stream, config_path)?;
            println!("{}", pipeline.describe());
        }
        return Ok(());
    }

    let runtime =
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;

    runtime.block_on(async {
        let mut handles = Vec::new();

        for stream in &streams {
            let pipeline = supervisor::Pipeline::from_stream(stream, config_path)?;
            let prefix = stream.bus_prefix.clone();
            let lifecycle = stream.lifecycle.clone();

            tracing::info!(
                stream = %pipeline.stream_id,
                bus_prefix = %prefix,
                processes = pipeline.count(),
                "mana-launch starting stream"
            );

            handles.push(tokio::spawn(async move {
                let mut sup = supervisor::Supervisor::new(pipeline, lifecycle, &prefix);
                sup.run().await
            }));
        }

        // Run all streams concurrently. Any stream failure (returned Err)
        // is logged; shutdown of remaining streams proceeds normally.
        for handle in handles {
            match handle.await {
                Ok(Ok(())) => {}
                Ok(Err(e)) => tracing::error!(error = %e, "stream supervisor exited with error"),
                Err(e) => tracing::error!(error = %e, "stream supervisor panicked"),
            }
        }

        Ok::<(), anyhow::Error>(())
    })
}

/// Remove ALL iceoryx2 state in-process — no `sh -c "rm -rf …"`. Shelling out
/// for a destructive op depends on `sh`/PATH, swallows errors, and is harder to
/// audit; a `read_dir` + `remove_file` over the `iox2_` prefix is explicit and
/// self-contained. Returns the number of `/dev/shm` segments removed.
fn force_clean_shm() -> usize {
    let _ = std::fs::remove_dir_all("/tmp/iceoryx2");
    let mut removed = 0;
    if let Ok(entries) = std::fs::read_dir("/dev/shm") {
        for entry in entries.flatten() {
            if entry.file_name().to_string_lossy().starts_with("iox2_")
                && std::fs::remove_file(entry.path()).is_ok()
            {
                removed += 1;
            }
        }
    }
    removed
}
