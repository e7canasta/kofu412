// mana-ctl — Control plane for mana pipelines.
// ===============================================
// Subscribes to {prefix}/Pulse and reports aggregate system health.
// Future: restart/stop commands via /Ctl topic.


use anyhow::Result;
use clap::Parser;
use mana_bus::{current_node, SlicePublisher, SliceSubscriber, Topic};
use mana_types::ctl::{CtlCommandV1, CtlReplyV1};
use mana_types::pulse::{PulseReady, PulseSnapshotV1};
use std::collections::BTreeMap;
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(name = "mana-ctl", about = "Control plane: health dashboard for mana pipelines")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
enum Command {
    /// Show aggregate health of all nodes on the bus
    Status {
        /// Service prefix (default: "mana" → subscribes to mana/Pulse)
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Heartbeat timeout in seconds — nodes unseen this long are marked stale
        #[arg(long, default_value = "10")]
        heartbeat_timeout: u32,

        /// Output machine-readable JSON (suitable for shell scripts, monitoring)
        #[arg(long)]
        json: bool,

        /// Continuous polling mode — refresh every `--interval` seconds (Ctrl-C to exit)
        #[arg(long)]
        watch: bool,

        /// Refresh interval in seconds for --watch mode (default: 2)
        #[arg(long, default_value = "2")]
        interval: u32,
    },
    /// Restart a specific node
    Restart {
        /// Service prefix (default: "mana")
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Node name (source_id) to restart
        name: String,
    },
    /// Stop a specific node (supervisor won't auto-restart)
    Stop {
        /// Service prefix (default: "mana")
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Node name (source_id) to stop
        name: String,
    },
    /// Gracefully shut down the entire pipeline — stops all nodes and exits the supervisor
    Shutdown {
        /// Service prefix (default: "mana")
        #[arg(long, default_value = "mana")]
        prefix: String,
    },
    /// Pause a specific node (SIGSTOP — freezes execution)
    Pause {
        /// Service prefix (default: "mana")
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Node name (source_id) to pause
        name: String,
    },
    /// Resume a paused node (SIGCONT)
    Resume {
        /// Service prefix (default: "mana")
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Node name (source_id) to resume
        name: String,
    },
    /// Hot-reconfigure a node (SIGUSR1 — reload TOML config without restart)
    Reconfigure {
        /// Service prefix (default: "mana")
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Node name (source_id) to reconfigure
        name: String,
    },
    /// Run a diagnostic pass over the pipeline — liveness + per-node metrics
    Doctor {
        /// Service prefix (default: "mana")
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Heartbeat timeout in seconds — nodes unseen this long are marked stale
        #[arg(long, default_value = "10")]
        heartbeat_timeout: u32,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Show ALL counter indices including zeros (default: only non-zero)
        #[arg(long)]
        verbose: bool,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    match args.command {
        Command::Status { prefix, heartbeat_timeout, json, watch, interval } => run_status(&prefix, heartbeat_timeout, json, watch, interval),
        Command::Restart { prefix, name } => run_restart(&prefix, &name),
        Command::Stop { prefix, name } => run_stop(&prefix, &name),
        Command::Shutdown { prefix } => run_shutdown(&prefix),
        Command::Pause { prefix, name } => run_pause(&prefix, &name),
        Command::Resume { prefix, name } => run_resume(&prefix, &name),
        Command::Reconfigure { prefix, name } => run_reconfigure(&prefix, &name),
        Command::Doctor { prefix, heartbeat_timeout, json, verbose } => run_doctor(&prefix, heartbeat_timeout, json, verbose),
    }
}
fn run_status(prefix: &str, heartbeat_timeout: u32, json: bool, watch: bool, interval: u32) -> Result<()> {
    let running = mana_utils::ctrl_c_handler();
    let mut first_run = true;
    let refresh = Duration::from_secs(interval.max(1) as u64);

    loop {
        let latest = match collect_status(prefix) {
            Ok(m) => m,
            Err(e) => {
                if !watch || first_run { return Err(e); }
                tracing::warn!(error = %e, "status collection failed, retrying...");
                std::thread::sleep(refresh);
                continue;
            }
        };
        first_run = false;

        if json {
            display_status_json(prefix, heartbeat_timeout, &latest);
        } else {
            display_status_text(prefix, heartbeat_timeout, &latest);
        }

        if !watch {
            // One-shot: exit code reflects health
            if latest.is_empty() || !all_running(&latest, heartbeat_timeout) {
                process::exit(1);
            }
            break;
        }

        if !running.load(Ordering::Acquire) {
            break;
        }
        std::thread::sleep(refresh);
        if !json {
            print!("\x1B[2J\x1B[H");
        }
    }

    Ok(())
}

fn collect_status(prefix: &str) -> Result<BTreeMap<String, (PulseSnapshotV1, Instant)>> {
    mana_pulse::collect_snapshots(prefix, Duration::from_secs(3))
}

fn display_status_json(prefix: &str, heartbeat_timeout: u32, latest: &BTreeMap<String, (PulseSnapshotV1, Instant)>) {
    let timeout = Duration::from_secs(heartbeat_timeout as u64);
    let mut healthy = true;

    let node_entries: Vec<serde_json::Value> = latest
        .iter()
        .map(|(name, (snap, when))| {
            let age = when.elapsed();
            let status = if age < timeout { "running" } else { healthy = false; "stale" };
            serde_json::json!({
                "name": name,
                "status": status,
                "ready": snap.ready_state().is_ready(),
                "age_secs": age.as_secs_f64(),
                "sequence": snap.sequence,
            })
        })
        .collect();

    let health = if latest.is_empty() { "no_nodes" } else if healthy { "healthy" } else { "degraded" };
    let report = serde_json::json!({
        "stream": prefix,
        "status": health,
        "node_count": latest.len(),
        "heartbeat_timeout_secs": heartbeat_timeout,
        "nodes": node_entries,
    });
    println!("{}", serde_json::to_string_pretty(&report).expect("json! macro always produces valid JSON"));
}

fn display_status_text(prefix: &str, heartbeat_timeout: u32, latest: &BTreeMap<String, (PulseSnapshotV1, Instant)>) {
    if latest.is_empty() {
        println!("Stream: {prefix}");
        println!("Status: NO NODES RUNNING");
        return;
    }

    let timeout = Duration::from_secs(heartbeat_timeout as u64);
    let mut healthy = true;

    println!("Stream: {prefix}");
    println!("Nodes : {}", latest.len());
    println!();

    for (name, (snap, when)) in latest {
        let age = when.elapsed();
        let status = if age < timeout { "running" } else { healthy = false; "stale" };
        let ready = snap.ready_state().label();
        println!(
            "  {:<32}  {:>8}  {:>9}  age={:>5.1}s  seq={}",
            name, status, ready, age.as_secs_f64(), snap.sequence
        );
    }

    println!();
    if healthy {
        println!("Status: HEALTHY");
    } else {
        println!("Status: DEGRADED (some nodes are stale)");
    }
}

fn run_doctor(prefix: &str, heartbeat_timeout: u32, json: bool, verbose: bool) -> Result<()> {
    let latest = collect_status(prefix)?;

    if json {
        display_doctor_json(prefix, heartbeat_timeout, &latest);
    } else {
        display_doctor_text(prefix, heartbeat_timeout, &latest, verbose);
    }

    if latest.is_empty() || !all_running(&latest, heartbeat_timeout) {
        process::exit(1);
    }
    Ok(())
}

fn display_doctor_text(
    prefix: &str,
    heartbeat_timeout: u32,
    latest: &BTreeMap<String, (PulseSnapshotV1, Instant)>,
    verbose: bool,
) {
    if latest.is_empty() {
        println!("Stream: {prefix}");
        println!("Diagnosis: NO NODES RUNNING");
        return;
    }

    let timeout = Duration::from_secs(heartbeat_timeout as u64);
    let mut healthy = true;
    let mut warnings = Vec::new();

    println!("=== mana-ctl doctor ===");
    println!("Stream: {prefix}");
    println!("Nodes : {}", latest.len());
    println!();

    for (name, (snap, when)) in latest {
        let age = when.elapsed();
        let status = if age < timeout { "running" } else { healthy = false; "stale" };

        let ready_state = snap.ready_state();
        let ready_label = ready_state.label();

        println!("── {name} ──");
        println!("  status: {status}  ready: {ready_label}  age: {:.1}s  seq: {}",
            age.as_secs_f64(), snap.sequence);

        // Counters
        let counters: Vec<_> = snap.counters
            .iter()
            .take(snap.counter_count as usize)
            .enumerate()
            .filter(|(_, v)| verbose || **v > 0)
            .collect();
        if !counters.is_empty() {
            println!("  counters (index = registration order):");
            for (i, v) in counters {
                println!("    [{}] {v}", i);
            }
        }

        // Histograms
        for (i, h) in snap.histograms
            .iter()
            .take(snap.histogram_count as usize)
            .enumerate()
        {
            if h.count > 0 {
                let avg = h.sum.checked_div(h.count).unwrap_or(0);
                println!(
                    "  histogram[{}]: count={}  avg={}  min={}  max={}",
                    i, h.count, avg, h.min, h.max
                );
            }
        }

        if ready_state == PulseReady::NotReady {
            warnings.push(format!("{name}: alive but not ready (stale data)"));
        } else if ready_state.is_supervisor_escalation() {
            warnings.push(format!("{name}: supervisor escalation state ({})", ready_state.label()));
        }

        println!();
    }

    if !warnings.is_empty() {
        println!("⚠ Warnings:");
        for w in &warnings {
            println!("  - {w}");
        }
        println!();
    }

    match (healthy, !warnings.is_empty(), latest.is_empty()) {
        (_, _, true) => println!("Diagnosis: NO NODES"),
        (true, false, _) => println!("Diagnosis: HEALTHY"),
        (true, true, _) => println!("Diagnosis: HEALTHY with warnings"),
        (false, _, _) => println!("Diagnosis: DEGRADED (stale nodes)"),
    }

    println!();
    println!("Counter/histogram indices follow registration order per component.");
    println!("See each component's `mana_pulse::counter(\"name\")` calls for the mapping.");
}

fn display_doctor_json(
    prefix: &str,
    heartbeat_timeout: u32,
    latest: &BTreeMap<String, (PulseSnapshotV1, Instant)>,
) {
    let timeout = Duration::from_secs(heartbeat_timeout as u64);
    let mut healthy = true;

    let nodes: Vec<serde_json::Value> = latest
        .iter()
        .map(|(name, (snap, when))| {
            let age = when.elapsed();
            let status = if age < timeout { "running" } else { healthy = false; "stale" };

            let counters: Vec<u64> = snap.counters
                .iter()
                .take(snap.counter_count as usize)
                .copied()
                .collect();

            let histograms: Vec<serde_json::Value> = snap.histograms
                .iter()
                .take(snap.histogram_count as usize)
                .map(|h| serde_json::json!({
                    "sum": h.sum,
                    "count": h.count,
                    "min": h.min,
                    "max": h.max,
                }))
                .collect();

            serde_json::json!({
                "name": name,
                "status": status,
                "ready": snap.ready_state().label(),
                "age_secs": age.as_secs_f64(),
                "sequence": snap.sequence,
                "timestamp_ns": snap.timestamp_ns,
                "counters": counters,
                "histograms": histograms,
            })
        })
        .collect();

    let diagnosis = if latest.is_empty() { "no_nodes" }
        else if healthy { "healthy" }
        else { "degraded" };

    let report = serde_json::json!({
        "stream": prefix,
        "diagnosis": diagnosis,
        "node_count": latest.len(),
        "heartbeat_timeout_secs": heartbeat_timeout,
        "nodes": nodes,
    });
    println!("{}", serde_json::to_string_pretty(&report).expect("json! always valid"));
}

fn all_running(latest: &BTreeMap<String, (PulseSnapshotV1, Instant)>, heartbeat_timeout: u32) -> bool {
    let timeout = Duration::from_secs(heartbeat_timeout as u64);
    !latest.is_empty() && latest.values().all(|(_, when)| when.elapsed() < timeout)
}

static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

fn next_request_id() -> u64 {
    NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed)
}

fn run_restart(prefix: &str, target: &str) -> Result<()> {
    run_ctl_command(prefix, target, CtlCommandV1::RESTART, "restart")
}

fn run_stop(prefix: &str, target: &str) -> Result<()> {
    run_ctl_command(prefix, target, CtlCommandV1::STOP, "stop")
}

fn run_pause(prefix: &str, target: &str) -> Result<()> {
    run_ctl_command(prefix, target, CtlCommandV1::PAUSE, "pause")
}

fn run_resume(prefix: &str, target: &str) -> Result<()> {
    run_ctl_command(prefix, target, CtlCommandV1::RESUME, "resume")
}

fn run_reconfigure(prefix: &str, target: &str) -> Result<()> {
    run_ctl_command(prefix, target, CtlCommandV1::RECONFIGURE, "reconfigure")
}

fn run_shutdown(prefix: &str) -> Result<()> {
    // SHUTDOWN is a stream-level command — it doesn't target a specific node.
    // Send it to the supervisor itself (empty target name).
    run_ctl_command(prefix, "(supervisor)", CtlCommandV1::SHUTDOWN, "shutdown")
}

fn run_ctl_command(prefix: &str, target: &str, command: u8, verb: &str) -> Result<()> {
    // The wire field `target_name` is [u8; 32]. Refuse rather than let
    // CtlCommandV1::new silently truncate (which could split a multibyte char
    // and address the wrong node — or no node). Component source_ids are ≤32 by
    // the same mana_pulse::init convention.
    if target.len() > 32 {
        anyhow::bail!(
            "node name '{target}' is {} bytes; the control wire field holds at most 32",
            target.len()
        );
    }

    let cmd_service = Topic::<CtlCommandV1>::service(prefix).name().to_string();
    let rpy_service = Topic::<CtlReplyV1>::service(prefix).name().to_string();

    let request_id = next_request_id();
    let cmd = CtlCommandV1::new(request_id, command, target);

    let node = current_node();

    let publisher = SlicePublisher::for_type::<CtlCommandV1>(node, &cmd_service, 0)
        .map_err(|e| anyhow::anyhow!("open /CtlCommand: {e}"))?;

    let subscriber = SliceSubscriber::for_type::<CtlReplyV1>(node, &rpy_service)
        .map_err(|e| anyhow::anyhow!("open /CtlReply: {e}"))?;

    // CtlCommandV1 is Pod — safe to bytes_of.
    let cmd_bytes = bytemuck::bytes_of(&cmd);
    let mut sample = publisher
        .loan_slice(cmd_bytes.len())
        .map_err(|e| anyhow::anyhow!("command loan: {e}"))?;
    sample.payload_mut().copy_from_slice(cmd_bytes);
    sample.send().map_err(|e| anyhow::anyhow!("command send: {e}"))?;
    eprintln!("Sent {} command for '{}' (request_id={})", verb, target, request_id);

    // Wait for the reply with a 10s timeout
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if Instant::now() > deadline {
            anyhow::bail!("timeout waiting for {} reply from supervisor", verb);
        }
        match subscriber.receive() {
            Ok(Some(sample)) => {
                let payload: &[u8] = sample.payload();
                let reply = match bytemuck::try_from_bytes::<CtlReplyV1>(payload) {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::warn!(error = %e, length = payload.len(), "malformed CtlReply payload");
                        continue;
                    }
                };
                if reply.request_id != request_id {
                    continue;
                }
                match reply.status {
                    CtlReplyV1::ACK => {
                        println!("Node '{}' {}ed successfully", target, verb);
                        return Ok(());
                    }
                    CtlReplyV1::UNKNOWN_NODE => {
                        anyhow::bail!("node '{}' not found — is the supervisor running?", target);
                    }
                    _ => {
                        anyhow::bail!("{} failed: supervisor returned error", verb);
                    }
                }
            }
            Ok(None) => {
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => {
                anyhow::bail!("reply subscriber error: {e}");
            }
        }
    }
}
