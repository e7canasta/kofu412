// mana-node — Process lifecycle introspection.
// ==============================================
// Subscribes to {prefix}/Pulse and lists every running node that
// publishes on that service, keyed by source_id.
//
// Each pipeline component calls mana_pulse::init(name, "{prefix}/Pulse")
// at startup. The pulse publisher sends a PulseSnapshotV1 every ~1s.
// This tool collects snapshots via mana_pulse::collect_snapshots() and
// displays a table.


use anyhow::Result;
use clap::Parser;
use mana_types::pulse::PulseSnapshotV1;
use mana_utils::source_id_to_str;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(name = "mana-node", about = "Process lifecycle introspection")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
enum Command {
    /// List running nodes from /Pulse heartbeats
    List {
        /// Service prefix (default: "mana" → subscribes to mana/Pulse)
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Show counter and histogram values per node
        #[arg(long)]
        verbose: bool,

        /// Continuous polling mode — refresh every `--interval` seconds (Ctrl-C to exit)
        #[arg(long)]
        watch: bool,

        /// Refresh interval in seconds for --watch mode (default: 2)
        #[arg(long, default_value = "2")]
        interval: u32,
    },
    /// Show detailed health metrics for a specific node
    Info {
        /// Service prefix (default: "mana" → subscribes to mana/Pulse)
        #[arg(long, default_value = "mana")]
        prefix: String,

        /// Node name (source_id) to inspect
        name: String,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    match args.command {
        Command::List { prefix, verbose, watch, interval } => run_list(&prefix, verbose, watch, interval),
        Command::Info { prefix, name } => run_info(&prefix, &name),
    }
}

fn run_list(prefix: &str, verbose: bool, watch: bool, interval: u32) -> Result<()> {
    let running = mana_utils::ctrl_c_handler();
    let refresh = Duration::from_secs(interval.max(1) as u64);

    loop {
        let latest = mana_pulse::collect_snapshots(prefix, Duration::from_secs(3))?;

        if latest.is_empty() {
            println!("No nodes running");
        } else {
            display_list(&latest, verbose);
        }

        if !watch {
            break;
        }

        if !running.load(Ordering::Acquire) {
            break;
        }
        std::thread::sleep(refresh);
        print!("\x1B[2J\x1B[H");
    }

    Ok(())
}

fn display_list(latest: &BTreeMap<String, (PulseSnapshotV1, Instant)>, verbose: bool) {
    let now_ns = mana_types::now_ns();

    println!(
        "{:<32} {:>10} {:>10} {:>6} {:>8} {:>8}",
        "Node Name", "Sequence", "Last Seen", "Ready", "Cntrs", "Hists"
    );
    println!("{:-<84}", "");

    for (name, (snap, _when)) in latest {
        let age_s = ((now_ns - snap.timestamp_ns) as f64 / 1_000_000_000.0).max(0.0);
        println!(
            "{:<32} {:>10} {:>9.1}s {:>6} {:>8} {:>8}",
            name,
            snap.sequence,
            age_s,
            if snap.ready_state().is_ready() { "yes" } else { "no" },
            snap.counter_count,
            snap.histogram_count,
        );

        if verbose {
            for i in 0..(snap.counter_count as usize) {
                println!("    c{}: {}", i, snap.counters[i]);
            }
            for i in 0..(snap.histogram_count as usize) {
                let h = &snap.histograms[i];
                println!(
                    "    h{}: sum={} count={} min={} max={}",
                    i, h.sum, h.count, h.min, h.max
                );
            }
        }
    }

    if verbose {
        println!();
        println!("Counter/histogram labels are fixed per component registration order.");
        println!("To map indices to labels: grep -r 'mana_pulse::counter\\|mana_pulse::histogram' \\");
        println!("  crates/subsystems/ crates/inference/");
    }
}

fn run_info(prefix: &str, target_name: &str) -> Result<()> {
    let latest = mana_pulse::collect_snapshots(prefix, Duration::from_secs(3))?;

    let mut matched_snap: Option<PulseSnapshotV1> = None;
    for (snap, _when) in latest.values() {
        if source_id_to_str(&snap.source_id) == target_name {
            matched_snap = Some(*snap);
            break;
        }
    }

    let snap = match matched_snap {
        Some(s) => s,
        None => {
            println!("Node \"{}\" not found", target_name);
            return Ok(());
        }
    };

    let now_ns = mana_types::now_ns();

    let age_ns = (now_ns - snap.timestamp_ns).max(0);
    let age_s = age_ns as f64 / 1_000_000_000.0;
    let uptime_s = snap.sequence as f64;

    println!("═══ Node: {} ═══", target_name);
    println!("  Source ID:       {}", source_id_to_str(&snap.source_id));
    println!("  Schema Version:  {}", snap.schema_version);
    println!("  Sequence:        {} (~{:.0}s uptime)", snap.sequence, uptime_s);
    println!("  Ready:           {}", if snap.ready_state().is_ready() { "yes" } else { "no" });
    println!("  Last Heartbeat:  {:.1}s ago", age_s);
    println!();
    println!("  Counters: {} ({} of {} populated)",
        snap.counter_count,
        snap.counter_count,
        mana_types::pulse::MAX_PULSE_COUNTERS
    );
    println!("  {:-<50}", "");

    let mut has_counters = false;
    for i in 0..(snap.counter_count as usize) {
        if snap.counters[i] > 0 {
            has_counters = true;
            println!("    [{:2}] {:>20}", i, snap.counters[i]);
        }
    }
    if !has_counters {
        println!("    (all counters at zero)");
    }

    println!();
    println!("  Histograms: {} ({} of {} populated)",
        snap.histogram_count,
        snap.histogram_count,
        mana_types::pulse::MAX_PULSE_HISTOGRAMS
    );
    println!("  {:-<50}", "");

    let mut has_hists = false;
    for i in 0..(snap.histogram_count as usize) {
        let h = &snap.histograms[i];
        if h.count > 0 {
            has_hists = true;
            let avg = h.sum as f64 / h.count as f64;
            println!(
                "    [{:2}] count={:<8} sum={:<14} min={:<10} max={:<10} avg={:>10.1}",
                i, h.count, h.sum, h.min, h.max, avg
            );
        }
    }
    if !has_hists {
        println!("    (all histograms empty)");
    }

    println!();
    println!("Note: PID and restart counts are supervisor-internal —");
    println!("not available from the pulse wire format. Use mana-ctl");
    println!("status for aggregate system health.");

    Ok(())
}
