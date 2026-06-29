// mana-bag/src/record.rs — Bus recorder ("rosbag record").
// ==========================================================
// Subscribes to services and persists every sample to disk:
//   Frame       → frame_NNNNN.jpg + frame_NNNNN.raw
//   Entity      → entity_NNNNN.json
//   SceneEvent  → events.jsonl (append)
//   annotated   → annotated_NNNNN.jpg (Frame + Entity combined)

use anyhow::Result;
use clap::Parser;
use iceoryx2::prelude::*;
use mana_bus::EntityBatch;
use mana_types::entity::EntityBatchV1;
use mana_types::event::SceneEventV1;
use mana_types::frame::RawFrameV1;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Run a receive call. On Ok(None) → do nothing. On Err → warn, continue.
/// On Ok(Some(sample)) → bind to `$sample` and execute `$body`.
macro_rules! try_recv {
    ($sub:expr, $sample:ident, $label:literal, $body:block) => {
        match $sub.receive() {
            Ok(Some($sample)) => $body,
            Ok(None) => {}
            Err(e) => {
                tracing::warn!(error = %e, "receive error on {} — skipping iteration", $label);
            }
        }
    };
}

#[derive(Parser)]
pub struct Args {
    /// Services to subscribe to (e.g. Frame,Entity,SceneEvent).
    /// Can be specified multiple times: `--subscribe Frame --subscribe Entity`
    /// or comma-separated: `--subscribe Frame,Entity,SceneEvent`.
    #[arg(long, value_delimiter = ',')]
    pub subscribe: Vec<String>,

    #[arg(long, default_value = "/tmp/mana-bag")]
    pub out: PathBuf,

    #[arg(long, default_value = "mana")]
    pub prefix: String,

    #[arg(long)]
    pub annotate: bool,

    /// Stop after N seconds (0 = run until Ctrl-C).
    #[arg(long, default_value = "0")]
    pub duration: u64,

    /// Overwrite a single pair of output files (output.jpg / output.raw)
    /// instead of frame_NNNNN numbering. Useful for quick testing, CI, and workshops.
    #[arg(long)]
    pub single_output: bool,

    /// Recording output format.
    ///
    /// * `raw` — standard bag layout (frame_*.raw/.jpg, entity_*.json, events.jsonl).
    /// * `rrd` — self-contained rerun .rrd file, openable directly in Rerun Viewer.
    /// * `both` — write both formats simultaneously.
    #[arg(long, default_value = "raw")]
    pub format: String,

    /// DEPRECATED: use `--format both` instead.
    #[arg(long, hide = true)]
    #[cfg_attr(not(feature = "rrd"), arg(hide = true))]
    pub rrd: bool,
}

pub async fn run(args: Args) -> Result<()> {
    std::fs::create_dir_all(&args.out)?;

    // resolve and validate recording format
    let format_str = args.format.to_lowercase();
    let format = if args.rrd {
        tracing::warn!("--rrd is deprecated; use --format=both");
        "both"
    } else {
        format_str.as_str()
    };

    match format {
        "raw" => {}
        "rrd" | "both" => {
            #[cfg(not(feature = "rrd"))]
            anyhow::bail!(
                "--format={} requires the `rrd` feature. Rebuild with: cargo build --features rrd",
                format
            );
        }
        other => anyhow::bail!(
            "unknown format '{other}'. Valid formats: raw, rrd, both"
        ),
    }

    let write_raw = format == "raw" || format == "both";
    #[cfg_attr(not(feature = "rrd"), allow(unused_variables))]
    let enable_rrd = format == "rrd" || format == "both";

    #[cfg(feature = "rrd")]
    let rrd_rec = if enable_rrd {
        let rrd_path = args.out.join("recording.rrd");
        tracing::info!(path = %rrd_path.display(), "rerun .rrd recording enabled");
        let rec = rerun::RecordingStreamBuilder::new("mana-bag")
            .save(rrd_path)
            .map_err(|e| anyhow::anyhow!("failed to create rerun recording: {e}"))?;
        Some(rec)
    } else {
        None
    };
    #[cfg(not(feature = "rrd"))]
    let _rrd_rec: Option<()> = None;

    // ── Raw bag metadata ───────────────────────────────────────
    let subscribe_frame = args.subscribe.iter().any(|s| s == "Frame");
    let subscribe_entity = args.subscribe.iter().any(|s| s == "Entity");
    let subscribe_scene = args.subscribe.iter().any(|s| s == "SceneEvent");
    if write_raw {
        let mut topics = serde_json::Map::new();
        if subscribe_frame {
            topics.insert("Frame".into(), serde_json::json!({
                "wire_type": "RawFrameV1",
                "serialization": "bytemuck::Pod + raw_pixels"
            }));
        }
        if subscribe_entity {
            topics.insert("Entity".into(), serde_json::json!({
                "wire_type": "EntityBatchV1",
                "serialization": "HeaderTail"
            }));
        }
        if subscribe_scene {
            topics.insert("SceneEvent".into(), serde_json::json!({
                "wire_type": "SceneEventV1",
                "serialization": "bytemuck::Pod"
            }));
        }
        let bag_info = serde_json::json!({
            "mana_version": env!("CARGO_PKG_VERSION"),
            "created": format_now(),
            "topics": topics,
        });
        std::fs::write(
            args.out.join("bag_info.json"),
            serde_json::to_string_pretty(&bag_info)?,
        )?;
    }

    let node = NodeBuilder::new().create::<ipc::Service>()?;

    let _pulse = mana_pulse::init("mana-bag", &format!("{}/Pulse", args.prefix));

    let mut frame_sub: Option<iceoryx2::port::subscriber::Subscriber<ipc::Service, [u8], ()>> = None;
    let mut entity_sub: Option<mana_bus::SliceSubscriber> = None;
    let mut scene_sub: Option<mana_bus::SliceSubscriber> = None;

    let frame_dir = args.out.join("Frame");
    let entity_dir = args.out.join("Entity");
    let scene_dir = args.out.join("SceneEvent");
    let annotated_dir = args.out.join("annotated");
    let mut scene_file: Option<std::fs::File> = None;

    if subscribe_frame {
        if write_raw {
            std::fs::create_dir_all(&frame_dir)?;
        }
        let name = ServiceName::new(&format!("{}/Frame", args.prefix))?;
        let svc = node
            .service_builder(&name)
            .publish_subscribe::<[u8]>()
            .open_or_create()?;
        frame_sub = Some(svc.subscriber_builder().create()?);
        tracing::info!("subscribed to {}/Frame", args.prefix);
    }

    if subscribe_entity {
        if write_raw {
            std::fs::create_dir_all(&entity_dir)?;
        }
        entity_sub = Some(mana_bus::SliceSubscriber::for_type::<EntityBatchV1>(
            &node,
            &format!("{}/Entity", args.prefix),
        )?);
        tracing::info!("subscribed to {}/Entity", args.prefix);
    }

    if subscribe_scene {
        if write_raw {
            std::fs::create_dir_all(&scene_dir)?;
        }
        scene_sub = Some(mana_bus::SliceSubscriber::for_type::<SceneEventV1>(
            &node,
            &format!("{}/SceneEvent", args.prefix),
        )?);
        if write_raw {
            scene_file = Some(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(scene_dir.join("events.jsonl"))?,
            );
        }
        tracing::info!("subscribed to {}/SceneEvent", args.prefix);
    }

    if args.annotate && write_raw {
        std::fs::create_dir_all(&annotated_dir)?;
    }

    type BoxTuple = (f32, f32, f32, f32, f32, u16);
    type FrameBoxes = (u64, Vec<BoxTuple>);
    let mut last_entities: Vec<FrameBoxes> = Vec::new();
    let mut dropped_entity_frames: u64 = 0;
    let class_names: HashMap<u16, String> =
        [(0, "person"), (56, "chair"), (57, "sillon"), (59, "bed"), (61, "sillon")]
            .into_iter()
            .map(|(k, v)| (k, v.to_string()))
            .collect();

    let started = Instant::now();
    let duration_limit = if args.duration > 0 {
        Some(Duration::from_secs(args.duration))
    } else {
        None
    };

    let mut frame_count: u64 = 0;
    let mut entity_count: u64 = 0;
    let mut event_count: u64 = 0;
    let mut last_report = Instant::now();
    let mut last_frame = Instant::now();
    let mut last_entity = Instant::now();
    let mut last_event = Instant::now();
    const RECONNECT_TIMEOUT: Duration = Duration::from_secs(5);

    loop {
        if let Some(limit) = duration_limit {
            if started.elapsed() >= limit {
                tracing::info!(duration_s = args.duration, "duration reached, stopping");
                break;
            }
        }

        // Poll subscriptions every 500 µs; break on Ctrl-C
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = tokio::time::sleep(Duration::from_micros(500)) => {}
        }

        if let Some(ref sub) = frame_sub {
            try_recv!(sub, sample, "Frame", {
                let payload: &[u8] = sample.payload();
                let header = match RawFrameV1::try_from_bytes(payload) {
                    Some(h) => h,
                    None => {
                        tracing::warn!("malformed Frame payload — skipping");
                        continue;
                    }
                };
                let header_size = std::mem::size_of::<RawFrameV1>();
                let pixels = &payload[header_size..];

                frame_count += 1;
                let stem = if args.single_output {
                    "output".to_string()
                } else {
                    format!("frame_{:05}", frame_count - 1)
                };

                let pixel_copy = pixels.to_vec();

                if write_raw {
                    let raw_path = frame_dir.join(format!("{stem}.raw"));
                    std::fs::write(&raw_path, pixels)?;

                    let jpg_path = frame_dir.join(format!("{stem}.jpg"));
                    if let Some(img) =
                        image::RgbImage::from_raw(header.width, header.height, pixel_copy.clone())
                    {
                        if let Err(e) = img.save(&jpg_path) {
                            tracing::warn!(error = %e, path = %jpg_path.display(), "jpg save failed");
                        }
                    }

                    if args.annotate && !last_entities.is_empty() {
                        let (_fid, boxes) = last_entities.last().expect("non-empty last_entities");
                        if let Some(rgb) =
                            image::RgbImage::from_raw(header.width, header.height, pixel_copy.clone())
                        {
                            let dyn_img = image::DynamicImage::ImageRgb8(rgb);
                            let annotated =
                                mana_annotate::annotator::annotate_detections(
                                    &dyn_img,
                                    boxes,
                                    &class_names,
                                );
                            if let Err(e) = annotated.save(annotated_dir.join(format!("{stem}.jpg"))) {
                                tracing::warn!(error = %e, stem = %stem, "annotated jpg save failed");
                            }
                        }
                    }
                }

                tracing::trace!(frame_id = header.frame_id, "recorded Frame {}", frame_count - 1);
                last_frame = Instant::now();

                // ── Rerun: log camera image ────────────────────
                #[cfg(feature = "rrd")]
                if let Some(ref rec) = rrd_rec {
                    rec.set_time_sequence("timestamp_ns", header.timestamp_ns);
                    let img = rerun::Image::from_rgb24(
                        pixel_copy.clone(),
                        [header.width, header.height],
                    );
                    if let Err(e) = rec.log("world/camera/image", &img) {
                        tracing::warn!(error = %e, frame_id = header.frame_id, ".rrd image log failed");
                    }
                }
            });
        }

        if let Some(ref sub) = entity_sub {
            try_recv!(sub, sample, "Entity", {
                let payload: &[u8] = sample.payload();
                'entity: {
                    let ht = match EntityBatch::parse(payload) {
                        Ok(ht) => ht,
                        Err(e) => {
                            dropped_entity_frames += 1;
                            if dropped_entity_frames == 1 || dropped_entity_frames.is_multiple_of(100) {
                                tracing::warn!(error = %e, dropped_entity_frames,
                                    "skipping malformed /Entity sample");
                            }
                            break 'entity;
                        }
                    };
                    let batch = ht.header();

                    let boxes: Vec<BoxTuple> = batch
                        .valid()
                        .iter()
                        .map(|e| (e.cx, e.cy, e.w, e.h, e.confidence, e.class_id))
                        .collect();

                    if write_raw {
                        let path = entity_dir.join(format!("entity_{:05}.json", batch.frame_id));
                        let json = serde_json::to_string_pretty(&serde_json::json!({
                            "frame_id": batch.frame_id,
                            "timestamp_ns": batch.timestamp_ns,
                            "schema_version": batch.schema_version,
                            "entity_count": batch.entity_count,
                            "entities": batch.valid().iter().map(|e| serde_json::json!({
                                "track_id": e.track_id,
                                "class_id": e.class_id,
                                "confidence": e.confidence,
                                "cx": e.cx,
                                "cy": e.cy,
                                "w": e.w,
                                "h": e.h,
                                "status": e.status,
                                "missed_frames": e.missed_frames,
                                "vx": e.vx,
                                "vy": e.vy,
                            })).collect::<Vec<_>>(),
                        }))?;
                        std::fs::write(&path, &json)?;

                        last_entities.push((batch.frame_id, boxes));
                        if last_entities.len() > 4 {
                            last_entities.remove(0);
                        }
                    }
                    entity_count += 1;
                    tracing::trace!(frame_id = batch.frame_id, entities = batch.entity_count, "recorded Entity");
                    last_entity = Instant::now();

                    // ── Rerun: log detection boxes ────────────
                    #[cfg(feature = "rrd")]
                    if let Some(ref rec) = rrd_rec {
                        let entities = batch.valid();
                        if !entities.is_empty() {
                            let n = entities.len();
                            let mut half_sizes = Vec::with_capacity(n);
                            let mut centers = Vec::with_capacity(n);
                            let mut class_ids = Vec::with_capacity(n);
                            let mut labels = Vec::with_capacity(n);
                            for e in entities.iter() {
                                half_sizes.push(rerun::datatypes::Vec2D([e.w / 2.0, e.h / 2.0]));
                                centers.push(rerun::datatypes::Vec2D([e.cx, e.cy]));
                                class_ids.push(e.class_id);
                                labels.push(format!("id:{} cls:{}", e.track_id, e.class_id));
                            }
                            let boxes = rerun::Boxes2D::from_centers_and_half_sizes(centers, half_sizes)
                                .with_class_ids(class_ids)
                                .with_labels(labels);
                            if let Err(e) = rec.log("world/entities", &boxes) {
                                tracing::warn!(error = %e, ".rrd entity log failed");
                            }
                        }
                    }
                }
            });
        }

        if let Some(ref sub) = scene_sub {
            try_recv!(sub, sample, "SceneEvent", {
                let payload: &[u8] = sample.payload();
                // SAFETY: SceneEventV1 is #[repr(C)] with deterministic layout
                // at 48 bytes. The SHM slice is aligned by for_type::<SceneEventV1>().
                let event: &SceneEventV1 = unsafe { &*(payload.as_ptr() as *const SceneEventV1) };
                if let Some(ref mut f) = scene_file {
                    use std::io::Write;
                    let json = serde_json::to_string(&serde_json::json!({
                        "event_type": event.event_type as u8,
                        "frame_id": event.frame_id,
                        "timestamp_ns": event.timestamp_ns,
                    }))?;
                    writeln!(f, "{json}")?;
                }
                event_count += 1;
                tracing::trace!(event_type = ?event.event_type, "recorded SceneEvent");
                last_event = Instant::now();

                // ── Rerun: log clinical event ──────────────────
                #[cfg(feature = "rrd")]
                if let Some(ref rec) = rrd_rec {
                    use mana_types::event::SceneEventType;
                    let event_name = match event.event_type {
                        SceneEventType::PatientInBed => "PatientInBed",
                        SceneEventType::PatientLeftBed => "PatientLeftBed",
                        SceneEventType::PatientEnteredBathroom => "PatientEnteredBathroom",
                        SceneEventType::PatientLeftBathroom => "PatientLeftBathroom",
                        SceneEventType::PersonEnteredRoom => "PersonEnteredRoom",
                        SceneEventType::PersonLeftRoom => "PersonLeftRoom",
                        SceneEventType::FallDetected => "FallDetected",
                        SceneEventType::BedCalibrated => "BedCalibrated",
                        SceneEventType::CameraDisplaced => "CameraDisplaced",
                        SceneEventType::RoomEmpty => "RoomEmpty",
                    };
                    if let Err(e) = rec.log(
                        "world/events",
                        &rerun::TextLog::new(format!(
                            "[{event_name}] frame_id={}",
                            event.frame_id
                        )),
                    ) {
                        tracing::warn!(error = %e, event = event_name, ".rrd event log failed");
                    }
                }
            });
        }

        // Auto-reconnect on publisher restart: if we haven't received a frame
        // in RECONNECT_TIMEOUT seconds, drop and re-create the subscriber so
        // it picks up the new service instance the publisher created after restart.
        //
        // Frame
        if subscribe_frame
            && last_frame.elapsed() >= RECONNECT_TIMEOUT
            && frame_sub.is_some()
        {
            tracing::warn!(
                "no Frame received for {}s — subscriber may be stale, reconnecting",
                RECONNECT_TIMEOUT.as_secs()
            );
            frame_sub = None;
            let name = ServiceName::new(&format!("{}/Frame", args.prefix))?;
            match node
                .service_builder(&name)
                .publish_subscribe::<[u8]>()
                .open_or_create()
            {
                Ok(svc) => {
                    frame_sub = Some(svc.subscriber_builder().create()?);
                    last_frame = Instant::now();
                    tracing::info!("re-subscribed to {}/Frame", args.prefix);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "reconnect to {}/Frame failed — retrying", args.prefix);
                }
            }
        }

        // Entity
        if subscribe_entity
            && last_entity.elapsed() >= RECONNECT_TIMEOUT
            && entity_sub.is_some()
        {
            tracing::warn!(
                "no Entity received for {}s — subscriber may be stale, reconnecting",
                RECONNECT_TIMEOUT.as_secs()
            );
            entity_sub = None;
            match mana_bus::SliceSubscriber::for_type::<EntityBatchV1>(
                &node,
                &format!("{}/Entity", args.prefix),
            ) {
                Ok(sub) => {
                    entity_sub = Some(sub);
                    last_entity = Instant::now();
                    tracing::info!("re-subscribed to {}/Entity", args.prefix);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "reconnect to {}/Entity failed — retrying", args.prefix);
                }
            }
        }

        // SceneEvent
        if subscribe_scene
            && last_event.elapsed() >= RECONNECT_TIMEOUT
            && scene_sub.is_some()
        {
            tracing::warn!(
                "no SceneEvent received for {}s — subscriber may be stale, reconnecting",
                RECONNECT_TIMEOUT.as_secs()
            );
            scene_sub = None;
            match mana_bus::SliceSubscriber::for_type::<SceneEventV1>(
                &node,
                &format!("{}/SceneEvent", args.prefix),
            ) {
                Ok(sub) => {
                    scene_sub = Some(sub);
                    last_event = Instant::now();
                    tracing::info!("re-subscribed to {}/SceneEvent", args.prefix);
                }
                Err(e) => {
                    tracing::warn!(error = %e, "reconnect to {}/SceneEvent failed — retrying", args.prefix);
                }
            }
        }

        // Periodic heartbeat so the operator knows recording is alive
        if last_report.elapsed() >= Duration::from_secs(5) {
            let elapsed = started.elapsed().as_secs_f32();
            let msg = format!(
                "[mana-bag] {} frames, {} entities, {} events — {:.0}s elapsed",
                frame_count, entity_count, event_count, elapsed,
            );
            tracing::info!("{}", msg);
            eprintln!("{}", msg);
            last_report = Instant::now();
        }
    }

    let elapsed = started.elapsed();
    let summary = format!(
        "[mana-bag] recorded {} frames, {} entities, {} events in {:.1}s ({}) → {}",
        frame_count,
        entity_count,
        event_count,
        elapsed.as_secs_f32(),
        format,
        args.out.display(),
    );
    tracing::info!("{}", summary);
    eprintln!("{}", summary);

    Ok(())
}

fn format_now() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    let secs = now.as_secs();
    // ISO 8601 UTC with seconds precision (good enough for bag metadata)
    let (y, m, d, h, min, s) = unix_to_utc(secs);
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{min:02}:{s:02}Z")
}

fn unix_to_utc(ts: u64) -> (u64, u64, u64, u64, u64, u64) {
    let days = ts / 86400;
    let time = ts % 86400;
    let h = time / 3600;
    let min = (time % 3600) / 60;
    let s = time % 60;
    // Days since 1970-01-01 → year/month/day
    let mut y = 1970u64;
    let mut remaining = days;
    loop {
        let year_days = if is_leap(y) { 366 } else { 365 };
        if remaining < year_days {
            break;
        }
        remaining -= year_days;
        y += 1;
    }
    let months_days: [u64; 12] = if is_leap(y) {
        [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    } else {
        [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    };
    let mut m = 1u64;
    for &md in &months_days {
        if remaining < md {
            break;
        }
        remaining -= md;
        m += 1;
    }
    let d = remaining + 1;
    (y, m, d, h, min, s)
}

fn is_leap(y: u64) -> bool {
    (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400)
}
