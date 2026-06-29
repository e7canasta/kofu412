// mana-topic — Bus introspection and monitoring.
// ==============================================
// Subcommands:
//   list   List all services published on the mana bus
//   echo   Subscribe and print samples in real-time
//   hz     Measure publishing frequency

use anyhow::Result;
use clap::Parser;
use iceoryx2::prelude::*;
use mana_types::ctl::{CtlCommandV1, CtlReplyV1};
use mana_types::detection::DetectionBatchV1;
use mana_types::entity::EntityBatchV1;
use mana_types::pulse::PulseSnapshotV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::PoseBatchV1;
use mana_types::scene_msg::SceneMsgV1;
use mana_types::segmentation::SegmentationBatchV1;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(name = "mana-topic", about = "Bus introspection and monitoring")]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
enum Command {
    /// List services published on the bus
    List {
        #[arg(long, default_value = "")]
        prefix: String,
        #[arg(long)]
        verbose: bool,
        /// Show resolved Rust type name for each service
        #[arg(long)]
        types: bool,
    },
    /// Subscribe to a service and print samples
    Echo {
        /// Service name (e.g. mana/Frame)
        service: String,

        /// Stop after N samples
        #[arg(long, default_value = "0")]
        count: u64,

        /// Print raw bytes without parsing
        #[arg(long)]
        raw: bool,

        /// Output as JSON (one object per sample)
        #[arg(long)]
        json: bool,

        /// Extract a specific field using dot-path syntax (e.g., "parsed.timestamp_ns"
        /// or "parsed.detections.0.confidence"). Prints one value per sample line,
        /// suitable for piping to other CLI tools.
        #[arg(long)]
        filter: Option<String>,

        /// Wait up to N seconds for the service to appear (retry every 500ms)
        #[arg(long, default_value = "0")]
        wait: u64,
    },
    /// Measure publishing frequency on a service
    Hz {
        /// Service name (e.g. mana/Frame)
        service: String,

        /// Sliding window size in seconds
        #[arg(long, default_value = "5")]
        window: u64,

        /// Wait up to N seconds for a publisher to register
        #[arg(long, default_value = "0")]
        wait: u64,
    },
    /// Show service metadata and configuration
    Info {
        /// Service name (e.g. mana/Frame)
        service: String,

        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();

    match args.command {
        Command::List { prefix, verbose, types } => run_list(&prefix, verbose, types),
        Command::Echo { service, count, raw, json, filter, wait } => run_echo(&service, count, raw, json, filter, wait),
        Command::Hz { service, window, wait } => run_hz(&service, window, wait),
        Command::Info { service, json } => run_info(&service, json),
    }
}

fn run_list(prefix: &str, verbose: bool, show_types: bool) -> Result<()> {
    let mut services: Vec<iceoryx2::service::ServiceDetails<ipc::Service>> = Vec::new();
    match ipc::Service::list(Config::global_config(), |details| {
        services.push(details);
        CallbackProgression::Continue
    }) {
        Ok(()) => {}
        Err(e) => {
            tracing::warn!(error = %e, "service discovery failed");
            println!("No services found (bus may be empty or iceoryx2 not running)");
            return Ok(());
        }
    }

    // Apply prefix filter
    if !prefix.is_empty() {
        services.retain(|s| s.static_details.name().as_bytes().starts_with(prefix.as_bytes()));
    }

    // Filter out services with zero connected nodes (zombie registrations)
    services.retain(|s| node_count(s) > 0);

    if services.is_empty() {
        if prefix.is_empty() {
            println!("No services with active nodes");
        } else {
            println!("No services with prefix '{}' and active nodes", prefix);
        }
        return Ok(());
    }

    if verbose {
        for svc in &services {
            let name = svc.static_details.name();
            println!("{}", name);
            if let Some(ref dyn_details) = svc.dynamic_details {
                for node in &dyn_details.nodes {
                    let (state, label) = match node {
                        iceoryx2::node::NodeState::Alive(_) => ("alive", ""),
                        iceoryx2::node::NodeState::Dead(_) => ("dead", " (stale)"),
                        iceoryx2::node::NodeState::Inaccessible(_) => ("inaccessible", ""),
                        iceoryx2::node::NodeState::Undefined(_) => ("undefined", ""),
                    };
                    println!("  [{state}] {:?}{label}", node.node_id());
                }
            }
        }
    } else {
        if show_types {
            println!("{:<48} {:>10}  Resolved Type", "Service", "Nodes");
            println!("{:-<74}", "");
        } else {
            println!("{:<48} {:>10}", "Service", "Nodes");
            println!("{:-<60}", "");
        }
        for svc in &services {
            let name = svc.static_details.name().to_string();
            let nodes = node_count(svc);
            if show_types {
                let resolved = resolve_type_for_service(&name);
                println!("{:<48} {:>10}  {}", name, nodes, resolved);
            } else {
                println!("{:<48} {:>10}", name, nodes);
            }
        }
    }

    Ok(())
}

/// Resolve the known Rust type for a service name by matching its suffix
/// against the `ServiceKind` convention.
fn resolve_type_for_service(service: &str) -> &'static str {
    let kind = service.rsplit('/').next().unwrap_or(service);
    match kind {
        "Frame"        => "mana_types::RawFrameV1",
        "Detection"    => "mana_types::DetectionBatchV1",
        "Pose"         => "mana_types::PoseBatchV1",
        "Segmentation" => "mana_types::SegmentationBatchV1",
        "Entity"       => "mana_types::EntityBatchV1",
        "Scene"        => "mana_types::SceneMsgV1",
        "SceneEvent"   => "mana_types::SceneEventV1",
        "Pulse"        => "mana_types::PulseSnapshotV1",
        "CtlCommand"   => "mana_types::CtlCommandV1",
        "CtlReply"     => "mana_types::CtlReplyV1",
        _ if kind.starts_with("Health/") => "mana_types::HeartbeatV1",
        _ => "?",
    }
}

fn run_echo(service: &str, max_count: u64, raw: bool, json: bool, filter: Option<String>, wait_secs: u64) -> Result<()> {
    wait_for_publisher(service, wait_secs)?;

    // Subscribe pattern (same as hz). The subscriber type is iceoryx2-internal
    // (ipc::port::subscriber::Subscriber<…>), unnamable from outside the crate.
    let node = NodeBuilder::new().create::<ipc::Service>()?;
    let name = ServiceName::new(service)?;
    let svc = node
        .service_builder(&name)
        .publish_subscribe::<[u8]>()
        .open()?;
    let sub = svc.subscriber_builder().create()?;

    let running = mana_utils::ctrl_c_handler();

    tracing::info!(service, "subscribed — Ctrl-C to stop");

    let mut counter: u64 = 0;
    let mut last_recv: Option<Instant> = None;

    while running.load(Ordering::Acquire) {
        if max_count > 0 && counter >= max_count {
            break;
        }
        match sub.receive() {
            Ok(Some(sample)) => {
                counter += 1;
                let now = Instant::now();
                let delta_ms = last_recv.map(|prev| now.duration_since(prev).as_millis() as u64);
                last_recv = Some(now);

                let payload: &[u8] = sample.payload();
                if let Some(ref filter_expr) = filter {
                    print_filtered(counter, payload, service, filter_expr, &now, delta_ms);
                } else if json {
                    print_json(counter, payload, service, &now, delta_ms);
                } else if raw {
                    print_raw(counter, payload, delta_ms);
                } else {
                    print_parsed(counter, payload, service, delta_ms);
                }
            }
            Ok(None) => {
                std::thread::sleep(Duration::from_micros(500));
            }
            Err(e) => {
                tracing::warn!(error = %e, "receive error");
                break;
            }
        }
    }

    tracing::info!(samples = counter, service, "echo stopped");
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared helpers (used by echo and hz)
// ---------------------------------------------------------------------------

fn wait_for_publisher(service: &str, wait_secs: u64) -> Result<()> {
    if wait_secs == 0 {
        return Ok(());
    }
    let deadline = Instant::now() + Duration::from_secs(wait_secs);
    loop {
        let mut found = false;
        let _ = ipc::Service::list(Config::global_config(), |details| {
            if details.static_details.name().as_bytes() == service.as_bytes() {
                let nodes = details.dynamic_details.as_ref()
                    .map(|d| d.nodes.len()).unwrap_or(0);
                if nodes > 0 {
                    found = true;
                    return CallbackProgression::Stop;
                }
            }
            CallbackProgression::Continue
        });
        if found {
            return Ok(());
        }
        if Instant::now() >= deadline {
            anyhow::bail!("service '{}' not available after {}s — no publisher found", service, wait_secs);
        }
        tracing::debug!(service, "waiting for publisher...");
        std::thread::sleep(Duration::from_millis(500));
    }
}

// ---------------------------------------------------------------------------
// Hz subcommand
// ---------------------------------------------------------------------------

fn run_hz(service: &str, window_secs: u64, wait_secs: u64) -> Result<()> {
    wait_for_publisher(service, wait_secs)?;

    // Subscribe pattern (same as echo).
    let node = NodeBuilder::new().create::<ipc::Service>()?;
    let name = ServiceName::new(service)?;
    let svc = node
        .service_builder(&name)
        .publish_subscribe::<[u8]>()
        .open()?;
    let sub = svc.subscriber_builder().create()?;

    let running = mana_utils::ctrl_c_handler();

    let window = Duration::from_secs(window_secs);
    let mut timestamps: VecDeque<Instant> = VecDeque::new();
    let mut next_report = Instant::now() + Duration::from_secs(1);

    tracing::info!(service, window = window_secs, "measuring frequency — Ctrl-C to stop");

    // Initial line to show window info
    println!("window: {}s", window_secs);

    while running.load(Ordering::Acquire) {
        match sub.receive() {
            Ok(Some(_sample)) => {
                timestamps.push_back(Instant::now());
            }
            Ok(None) => {
                std::thread::sleep(Duration::from_micros(500));
            }
            Err(e) => {
                tracing::warn!(error = %e, "receive error");
                break;
            }
        }

        // Report every second
        if Instant::now() >= next_report {
            next_report = Instant::now() + Duration::from_secs(1);

            // Prune samples older than the window
            let cutoff = Instant::now() - window;
            while timestamps.front().is_some_and(|t| *t < cutoff) {
                timestamps.pop_front();
            }

            let count = timestamps.len();
            if count < 2 {
                if count == 0 {
                    println!("  no samples in window");
                } else {
                    println!("  avg: 0.00 Hz  (1 sample in window, need 2+ for stats)");
                }
                continue;
            }

            // Compute inter-arrival gaps (VecDeque doesn't have `.windows()`)
            let (slice1, slice2) = timestamps.as_slices();
            let all: Vec<&Instant> = slice1.iter().chain(slice2.iter()).collect();
            let gaps: Vec<f64> = all
                .windows(2)
                .map(|w| w[1].duration_since(*w[0]).as_secs_f64() * 1000.0)
                .collect();

            let min_gap = gaps.iter().cloned().fold(f64::INFINITY, f64::min);
            let max_gap = gaps.iter().cloned().fold(0.0, f64::max);
            let sum: f64 = gaps.iter().sum();
            let avg_gap = sum / gaps.len() as f64;
            let variance: f64 = gaps.iter().map(|g| (g - avg_gap).powi(2)).sum::<f64>() / gaps.len() as f64;
            let stddev = variance.sqrt();

            // Average rate = count of samples / window duration (capped at elapsed time)
            let back = match timestamps.back() {
                Some(b) => b,
                None => continue,
            };
            let front = match timestamps.front() {
                Some(f) => f,
                None => continue,
            };
            let elapsed = back.duration_since(*front);
            let elapsed_s = elapsed.as_secs_f64();
            let avg_hz = if elapsed_s > 0.0 {
                // Rate = (count - 1) gaps / elapsed time
                // or equivalently: count / elapsed (if we count the full span)
                (count - 1) as f64 / elapsed_s
            } else {
                0.0
            };

            println!(
                "  avg: {hz:.2} Hz  min: {min:.0}ms  max: {max:.0}ms  stddev: {std:.1}ms  ({n} samples in {s:.2}s)",
                hz = avg_hz,
                min = min_gap,
                max = max_gap,
                std = stddev,
                n = count,
                s = elapsed_s,
            );
        }
    }

    let total = timestamps.len();
    tracing::info!(samples = total, service, "hz stopped");
    Ok(())
}

// ---------------------------------------------------------------------------
// Info subcommand
// ---------------------------------------------------------------------------

fn run_info(service: &str, json: bool) -> Result<()> {
    // First, check if the service exists via list (no side effects).
    let mut found = false;
    let _ = ipc::Service::list(Config::global_config(), |details| {
        if details.static_details.name().as_bytes() == service.as_bytes() {
            found = true;
            CallbackProgression::Stop
        } else {
            CallbackProgression::Continue
        }
    });

    if !found {
        if json {
            println!("{{\"error\":\"service '{}' not found\",\"exists\":false}}", service);
        } else {
            println!("Service '{}' not found", service);
        }
        return Ok(());
    }

    // Try to open the service to get full static config.
    // Uses [u8] payload — may fail if the service uses a different type.
    let node = NodeBuilder::new().create::<ipc::Service>()?;
    let name = ServiceName::new(service)?;
    let open_result = node.service_builder(&name).publish_subscribe::<[u8]>().open();

    match open_result {
        Ok(svc) => {
            let cfg = svc.static_config();
            let msg = cfg.message_type_details();

            if json {
                let output = serde_json::json!({
                    "service": service,
                    "service_id": svc.service_id().as_str(),
                    "messaging_pattern": "PublishSubscribe",
                    "message_type": {
                        "header": {
                            "name": msg.header.type_name.to_string(),
                            "size": msg.header.size,
                            "alignment": msg.header.alignment,
                            "variant": format!("{:?}", msg.header.variant),
                        },
                        "user_header": {
                            "name": msg.user_header.type_name.to_string(),
                            "size": msg.user_header.size,
                            "alignment": msg.user_header.alignment,
                            "variant": format!("{:?}", msg.user_header.variant),
                        },
                        "payload": {
                            "name": msg.payload.type_name.to_string(),
                            "size": msg.payload.size,
                            "alignment": msg.payload.alignment,
                            "variant": format!("{:?}", msg.payload.variant),
                        },
                    },
                    "qos": {
                        "max_nodes": cfg.max_nodes(),
                        "max_publishers": cfg.max_publishers(),
                        "max_subscribers": cfg.max_subscribers(),
                        "history_size": cfg.history_size(),
                        "subscriber_max_buffer_size": cfg.subscriber_max_buffer_size(),
                        "subscriber_max_borrowed_samples": cfg.subscriber_max_borrowed_samples(),
                        "safe_overflow": cfg.has_safe_overflow(),
                    },
                    "disclaimer": "info opens the service briefly to read config; a transient node registration may appear in 'list'",
                });
                println!("{}", serde_json::to_string_pretty(&output)?);
            } else {
                println!("Service:        {}", service);
                println!("ID:             {}", svc.service_id().as_str());
                println!("Pattern:        PublishSubscribe");
                println!();
                println!("--- Message Type ---");
                println!("  header:       {}  (size: {}, align: {}, {:?})",
                    msg.header.type_name, msg.header.size, msg.header.alignment, msg.header.variant);
                println!("  user_header:  {}  (size: {}, align: {}, {:?})",
                    msg.user_header.type_name, msg.user_header.size, msg.user_header.alignment, msg.user_header.variant);
                println!("  payload:      {}  (size: {}, align: {}, {:?})",
                    msg.payload.type_name, msg.payload.size, msg.payload.alignment, msg.payload.variant);
                println!();
                println!("--- QoS ---");
                println!("  max nodes:             {}", cfg.max_nodes());
                println!("  max publishers:        {}", cfg.max_publishers());
                println!("  max subscribers:       {}", cfg.max_subscribers());
                println!("  history size:          {}", cfg.history_size());
                println!("  subscriber buffer:     {}", cfg.subscriber_max_buffer_size());
                println!("  subscriber borrowed:   {}", cfg.subscriber_max_borrowed_samples());
                println!("  safe overflow:         {}", cfg.has_safe_overflow());
                println!();
                println!("--- Connected Nodes ---");
                let mut node_count = 0;
                let _ = svc.nodes(|node_state| {
                    node_count += 1;
                    let (state, marker) = match &node_state {
                        iceoryx2::node::NodeState::Alive(_) => ("alive", ""),
                        iceoryx2::node::NodeState::Dead(_) => ("dead", " (stale)"),
                        iceoryx2::node::NodeState::Inaccessible(_) => ("inaccessible", ""),
                        iceoryx2::node::NodeState::Undefined(_) => ("undefined", ""),
                    };
                    println!("  [{state}] {:?}{marker}", node_state.node_id());
                    CallbackProgression::Continue
                });
                if node_count == 0 {
                    println!("  (none)");
                }
            }
        }
        Err(e) => {
            // Fallback: service exists but we can't open it (type mismatch, permissions, etc.)
            if json {
                let output = serde_json::json!({
                    "service": service,
                    "exists": true,
                    "open_error": format!("{e}"),
                    "detail": "Cannot access full config — the service may use a different wire type than [u8]",
                });
                println!("{}", serde_json::to_string_pretty(&output)?);
            } else {
                println!("Service '{}' exists but could not be opened.", service);
                println!("Error: {e}");
                println!("(The service may use a different wire type than [u8])");
            }
        }
    }

    Ok(())
}

/// JSON output — one object per sample, suitable for `jq` downstream.
fn print_json(n: u64, payload: &[u8], service: &str, _now: &std::time::Instant, delta_ms: Option<u64>) {
    let kind = service.rsplit('/').next().unwrap_or(service);
    let size = payload.len();
    let parsed = parse_to_json(kind, payload);

    let mut obj = serde_json::json!({
        "n": n,
        "service": service,
        "size": size,
        "delta_ms": delta_ms,
        "parsed": parsed,
    });

    if let Some(map) = obj.as_object_mut() {
        if delta_ms.is_none() {
            map.remove("delta_ms");
        }
    }

    println!("{}", serde_json::to_string(&obj).unwrap_or_default());
}

/// Walk a serde_json::Value using dot-path notation.
/// "n" → top-level key. "parsed.timestamp_ns" → drills into the object.
/// "parsed.detections.0.confidence" → handles array indices.
fn extract_by_path<'a>(value: &'a serde_json::Value, path: &str) -> Option<&'a serde_json::Value> {
    let mut current = value;
    for segment in path.split('.') {
        match current {
            serde_json::Value::Object(map) => {
                current = map.get(segment)?;
            }
            serde_json::Value::Array(arr) => {
                let idx: usize = segment.parse().ok()?;
                current = arr.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(current)
}

/// Print a single field extracted via dot-path from the JSON representation.
/// Output format mirrors `jq --raw-output`: strings without quotes, numbers
/// as plain text, nulls as "null". One value per line.
fn print_filtered(
    n: u64,
    payload: &[u8],
    service: &str,
    filter_expr: &str,
    _now: &Instant,
    delta_ms: Option<u64>,
) {
    let kind = service.rsplit('/').next().unwrap_or(service);
    let parsed = parse_to_json(kind, payload);

    let mut obj = serde_json::json!({
        "n": n,
        "service": service,
        "size": payload.len(),
        "delta_ms": delta_ms,
        "parsed": parsed,
    });
    if let Some(map) = obj.as_object_mut() {
        if delta_ms.is_none() {
            map.remove("delta_ms");
        }
    }

    match extract_by_path(&obj, filter_expr) {
        Some(v) => match v {
            serde_json::Value::String(s) => println!("{s}"),
            serde_json::Value::Null => println!("null"),
            other => println!("{other}"),
        },
        None => {
            let preview = if payload.len() > 16 { &payload[..16] } else { payload };
            eprintln!("#{n:05}  filter '{filter_expr}' not found ({preview:02x?}...)");
        }
    }
}

/// Parse a known service type into a JSON value. Returns a JSON null for
/// unrecognised or malformed payloads.
fn parse_to_json(kind: &str, payload: &[u8]) -> serde_json::Value {
    // KEEP IN SYNC with print_parsed() — both functions enumerate the same
    // wire-type fields. When a field is renamed/added in mana_types, update
    // both functions.
    match kind {
        "Frame" => {
            if let Ok(h) = bytemuck::try_from_bytes::<RawFrameV1>(&payload[..32.min(payload.len())]) {
                serde_json::json!({
                    "type": "RawFrameV1",
                    "frame_id": h.frame_id,
                    "width": h.width,
                    "height": h.height,
                    "pixel_format": h.pixel_format,
                    "timestamp_ns": h.timestamp_ns,
                    "byte_size": h.byte_size(),
                })
            } else {
                serde_json::Value::Null
            }
        }
        "Detection" => {
            if let Ok(b) = bytemuck::try_from_bytes::<DetectionBatchV1>(payload) {
                let valid = b.valid();
                serde_json::json!({
                    "type": "DetectionBatchV1",
                    "frame_id": b.frame_id,
                    "schema_version": b.schema_version,
                    "timestamp_ns": b.timestamp_ns,
                    "count": b.count,
                    "valid": valid.len(),
                    "detections": valid.iter().map(|d| serde_json::json!({
                        "cx": d.cx,
                        "cy": d.cy,
                        "w": d.w,
                        "h": d.h,
                        "confidence": d.confidence,
                        "class_id": d.class_id,
                    })).collect::<Vec<_>>(),
                })
            } else {
                serde_json::Value::Null
            }
        }
        "Pose" => {
            if let Ok(b) = bytemuck::try_from_bytes::<PoseBatchV1>(payload) {
                serde_json::json!({
                    "type": "PoseBatchV1",
                    "frame_id": b.frame_id,
                    "schema_version": b.schema_version,
                    "timestamp_ns": b.timestamp_ns,
                    "count": b.count,
                    "poses": b.valid().iter().map(|p| serde_json::json!({
                        "confidence": p.confidence,
                        "num_valid_keypoints": p.count,
                        "keypoints": p.keypoints.iter().enumerate().filter(|(_, k)| k.x != 0.0 || k.y != 0.0).map(|(i, k)| serde_json::json!({
                            "idx": i,
                            "x": k.x,
                            "y": k.y,
                            "conf": k.confidence,
                        })).collect::<Vec<_>>(),
                    })).collect::<Vec<_>>(),
                })
            } else {
                serde_json::Value::Null
            }
        }
        "Segmentation" => {
            if let (Some(h), Some(snap)) = (
                bytemuck::try_from_bytes::<SegmentationBatchV1>(&payload[..616.min(payload.len())]).ok(),
                bytemuck::try_from_bytes::<PulseSnapshotV1>(payload).ok(), // fallback
            ) {
                let _ = snap; // only Segmentation fields
                serde_json::json!({
                    "type": "SegmentationBatchV1",
                    "frame_id": h.frame_id,
                    "schema_version": h.schema_version,
                    "timestamp_ns": h.timestamp_ns,
                    "count": h.count,
                    "size": payload.len(),
                })
            } else {
                serde_json::Value::Null
            }
        }
        "Pulse" => {
            if let Ok(snap) = bytemuck::try_from_bytes::<PulseSnapshotV1>(payload) {
                let src = std::str::from_utf8(&snap.source_id).unwrap_or("?").trim_end_matches('\0').to_string();
                let non_zero = snap.counters.iter().take(snap.counter_count as usize).filter(|&&c| c > 0).count();
                serde_json::json!({
                    "type": "PulseSnapshotV1",
                    "source_id": src,
                    "sequence": snap.sequence,
                    "counter_count": snap.counter_count,
                    "histogram_count": snap.histogram_count,
                    "active_counters": non_zero,
                    "timestamp_ns": snap.timestamp_ns,
                })
            } else {
                serde_json::Value::Null
            }
        }
        "Scene" => {
            if let Ok(sm) = bytemuck::try_from_bytes::<SceneMsgV1>(payload) {
                serde_json::json!({
                    "type": "SceneMsgV1",
                    "frame_id": sm.frame_id,
                    "schema_version": sm.schema_version,
                    "timestamp_ns": sm.timestamp_ns,
                    "entity_count": sm.entity_count,
                    "source_id": std::str::from_utf8(&sm.source_id).unwrap_or("?").trim_end_matches('\0'),
                })
            } else {
                serde_json::Value::Null
            }
        }
        "SceneEvent" => {
            // SceneEventV1 contains a union — not Pod. Read manually.
            if payload.len() >= 48 {
                let frame_id = u64::from_le_bytes(payload[0..8].try_into().unwrap_or([0; 8]));
                let ts = i64::from_le_bytes(payload[8..16].try_into().unwrap_or([0; 8]));
                let tag = u32::from_le_bytes(payload[16..20].try_into().unwrap_or([0; 4]));
                serde_json::json!({
                    "type": "SceneEventV1",
                    "frame_id": frame_id,
                    "timestamp_ns": ts,
                    "event_tag": tag,
                })
            } else {
                serde_json::Value::Null
            }
        }
        "Entity" => {
            if let Ok(b) = bytemuck::try_from_bytes::<EntityBatchV1>(&payload[..4824.min(payload.len())]) {
                serde_json::json!({
                    "type": "EntityBatchV1",
                    "frame_id": b.frame_id,
                    "schema_version": b.schema_version,
                    "timestamp_ns": b.timestamp_ns,
                    "entity_count": b.entity_count,
                    "frame_w": b.frame_w,
                    "frame_h": b.frame_h,
                    "pipeline_ms": b.pipeline_ms,
                })
            } else {
                serde_json::Value::Null
            }
        }
        _ => serde_json::Value::Null,
    }
}

fn print_raw(n: u64, payload: &[u8], delta_ms: Option<u64>) {
    let preview = payload.iter().take(32)
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ");
    let suffix = if payload.len() > 32 { "..." } else { "" };
    let delta = match delta_ms {
        Some(d) => format!("+{d}ms"),
        None => "first".to_string(),
    };
    println!("#{n:05}  [{:5} bytes]  {delta}  {preview}{suffix}", payload.len());
}

fn print_parsed(n: u64, payload: &[u8], service: &str, delta_ms: Option<u64>) {
    // KEEP IN SYNC with parse_to_json() — both functions enumerate the same
    // wire-type fields. When a field is renamed/added in mana_types, update
    // both functions.
    let delta = match delta_ms {
        Some(d) => format!("+{d}ms"),
        None => "first".to_string(),
    };

    // Match on the service suffix to pick the correct wire type.
    if let Some(kind) = service.rsplit('/').next() {
        match kind {
            "Frame" => {
                let hdr_sz = std::mem::size_of::<RawFrameV1>();
                if let Some(frame) = payload.get(..hdr_sz)
                    .and_then(|h| bytemuck::try_from_bytes::<RawFrameV1>(h).ok())
                {
                    println!(
                        "#{n:05}  frame_id={:6}  {}x{}  {:?}  ts={:.3}s  [{size} bytes]  {delta}",
                        frame.frame_id,
                        frame.width,
                        frame.height,
                        frame.pixel_format(),
                        frame.timestamp_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "Detection" => {
                if let Ok(batch) = bytemuck::try_from_bytes::<DetectionBatchV1>(payload) {
                    let count = batch.count.min(128);
                    let top = batch.detections.iter()
                        .take(count as usize)
                        .filter(|d| d.confidence > 0.0)
                        .count();
                    println!(
                        "#{n:05}  frame_id={:6}  detections={top}/{count}  ts={:.3}s  [{size} bytes]  {delta}",
                        batch.frame_id,
                        batch.timestamp_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "Pose" => {
                if let Ok(batch) = bytemuck::try_from_bytes::<PoseBatchV1>(payload) {
                    let count = batch.count.min(32);
                    let top = batch.poses.iter()
                        .take(count as usize)
                        .filter(|p| p.confidence > 0.0)
                        .count();
                    println!(
                        "#{n:05}  frame_id={:6}  poses={top}/{count}  ts={:.3}s  [{size} bytes]  {delta}",
                        batch.frame_id,
                        batch.timestamp_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "Segmentation" => {
                let hdr_sz = std::mem::size_of::<SegmentationBatchV1>();
                if let Some(batch) = payload.get(..hdr_sz)
                    .and_then(|h| bytemuck::try_from_bytes::<SegmentationBatchV1>(h).ok())
                {
                    let count = batch.count.min(16);
                    println!(
                        "#{n:05}  frame_id={:6}  segments={count}  {}x{}  ts={:.3}s  [{size} bytes]  {delta}",
                        batch.frame_id,
                        batch.frame_w,
                        batch.frame_h,
                        batch.timestamp_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "Entity" => {
                if let Ok(batch) = bytemuck::try_from_bytes::<EntityBatchV1>(payload) {
                    let count = batch.entity_count.min(16);
                    println!(
                        "#{n:05}  frame_id={:6}  entities={count}  v{}  ts={:.3}s  [{size} bytes]  {delta}",
                        batch.frame_id,
                        batch.schema_version,
                        batch.timestamp_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "SceneEvent" => {
                // SceneEventV1 is repr(C) with a union — not Pod, so parse manually.
                if payload.len() >= 48 {
                    let frame_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    let ts_ns = i64::from_le_bytes(payload[8..16].try_into().unwrap());
                    let ev_type = u32::from_le_bytes(payload[24..28].try_into().unwrap());
                    let name = match ev_type {
                        0 => "PatientInBed",
                        1 => "PatientLeftBed",
                        2 => "PatientEnteredBathroom",
                        3 => "PatientLeftBathroom",
                        4 => "PersonEnteredRoom",
                        5 => "PersonLeftRoom",
                        6 => "FallDetected",
                        7 => "BedCalibrated",
                        8 => "CameraDisplaced",
                        9 => "RoomEmpty",
                        _ => "Unknown",
                    };
                    println!(
                        "#{n:05}  frame_id={frame_id:6}  {name}  ts={:.3}s  [{size} bytes]  {delta}",
                        ts_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "Pulse" => {
                if let Ok(snap) = bytemuck::try_from_bytes::<PulseSnapshotV1>(payload) {
                    let src = std::str::from_utf8(&snap.source_id)
                        .unwrap_or("?")
                        .trim_end_matches('\0');
                    let non_zero = snap.counters.iter()
                        .take(snap.counter_count as usize)
                        .filter(|&&c| c > 0)
                        .count();
                    println!(
                        "#{n:05}  [{src}]  seq={}  counters={non_zero}/{}  ts={:.3}s  [{size} bytes]  {delta}",
                        snap.sequence,
                        snap.counter_count,
                        snap.timestamp_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "Health" => {
                // HeartbeatV1 is repr(C) but doesn't derive Pod — parse manually.
                if payload.len() >= 16 {
                    let frame_id = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    let ts_ns = i64::from_le_bytes(payload[8..16].try_into().unwrap());
                    println!(
                        "#{n:05}  frame_id={frame_id:6}  ts={:.3}s  [{size} bytes]  {delta}",
                        ts_ns as f64 / 1_000_000_000.0,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "CtlCommand" => {
                if let Ok(cmd) = bytemuck::try_from_bytes::<CtlCommandV1>(payload) {
                    let target = std::str::from_utf8(&cmd.target_name)
                        .unwrap_or("?")
                        .trim_end_matches('\0');
                    println!(
                        "#{n:05}  CtlCommand  rid={}  cmd={}  target={target}  [{size} bytes]  {delta}",
                        cmd.request_id,
                        cmd.command,
                        size = payload.len(),
                    );
                    return;
                }
            }
            "CtlReply" => {
                if let Ok(rpy) = bytemuck::try_from_bytes::<CtlReplyV1>(payload) {
                    println!(
                        "#{n:05}  CtlReply  rid={}  status={}  [{size} bytes]  {delta}",
                        rpy.request_id,
                        rpy.status,
                        size = payload.len(),
                    );
                    return;
                }
            }
            _ => {}
        }
    }

    // Unknown type — show hex preview
    print_raw(n, payload, delta_ms);
}

fn node_count(svc: &iceoryx2::service::ServiceDetails<ipc::Service>) -> usize {
    svc.dynamic_details.as_ref()
        .map(|d| d.nodes.len())
        .unwrap_or(0)
}
