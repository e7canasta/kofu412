// mana-runtime/src/engine.rs — The Engine superloop.
// ===================================================
// One canonical loop drives every vision service:
//   Frame → [crop ROI] → preprocess → Driver.infer → decode → publish.
//
// [`run_engine`] owns everything that is identical across services (subscriber
// setup, heartbeat, metrics, staleness, queue policy, error backoff, throughput
// logging). The ONLY thing that varies between a typed-message service and the
// segmentation byte-slice service is *how the decoded output is serialized and
// published* — that variation is injected as an [`OutputSink`] closure. The two
// public entry points (`run_dialect_service`, `run_segment_service`) are thin
// wrappers that build their publisher + sink and hand the rest to `run_engine`.

use std::time::Instant;

use iceoryx2::prelude::*;
use mana_bus::{SlicePublisher, SliceSubscriber};
use mana_driver::InferenceDriver;
use mana_types::health::HeartbeatV1;
use mana_types::frame::RawFrameV1;
use mana_types::segmentation::SegmentationBatchV1;

use crate::clock::now_wall_ns;
use crate::config::{health_service_name, QueuePolicy, ServiceConfig};
use crate::dialect::{Dialect, SegmentDialect};
use crate::pipeline::{infer_frame, InferenceTiming, ScratchBufs};

/// Worst-case packed segmentation chunk: the fixed header plus every segment at
/// the maximum mask size. Used as the initial slice capacity for the segment
/// `[u8]` publisher. The decode path does not cap individual mask payloads, so the
/// publisher pairs this with `AllocationStrategy::PowerOfTwo` to grow if a
/// pathological mask ever exceeds it (instead of failing with `ExceedsMaxLoanSize`).
const MAX_SEGMENT_CHUNK_BYTES: usize = core::mem::size_of::<SegmentationBatchV1>()
    + mana_types::segmentation::MAX_SEGMENTS * mana_types::segmentation::MAX_MASK_BYTES;

/// Outcome of an [`OutputSink`] call, telling the loop whether to finish the
/// iteration (heartbeat + throughput log) or skip straight to the next frame.
enum SinkOutcome {
    /// Output was loaned and a send attempted — run the tail of the loop.
    Published,
    /// Could not even loan a chunk (back-pressure) — drop the frame, skip the tail.
    Dropped,
}

/// Vision service superloop (the Engine): Driver × Dialect on the iceoryx2 bus.
///
/// Subscribes to `Frame`, crops the configured ROI (MECHANISM), runs the dialect's
/// preprocess, the driver's inference, the dialect's decode, then hands the
/// decoded output to `sink` for serialization + publication.
///
/// `sink` receives `(&mut Dia, &Dia::Output, &overflow_counter)` and reports
/// whether the frame was published or dropped under back-pressure.
fn run_engine<D, Dia, Sink>(
    node: &Node<ipc::Service>,
    driver: &mut D,
    dialect: &mut Dia,
    config: &ServiceConfig,
    running_label: &str,
    mut sink: Sink,
) -> anyhow::Result<()>
where
    D: InferenceDriver + ?Sized,
    Dia: Dialect + ?Sized,
    Sink: FnMut(&mut Dia, &Dia::Output, &mana_pulse::CounterHandle) -> SinkOutcome,
{
    // Frame input via mana-bus (ADR-016): same path as every other bus
    // participant — pins safe-overflow, applies the [qos.topics.Frame] profile,
    // declares align_of::<RawFrameV1> for the HeaderTail cast, and gives the
    // buffer-aware keep-last drain. Previously this was a raw iceoryx2 subscriber
    // that bypassed all of that and relied on ingest creating the service first.
    let subscriber = SliceSubscriber::new_with_qos(
        node,
        &config.frame_service,
        std::mem::align_of::<RawFrameV1>(),
        config.frame_qos,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    let health_name = health_service_name(config);
    let hb_publisher = SlicePublisher::for_type::<HeartbeatV1>(
        node,
        &health_name,
        16, // slack
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    tracing::info!(
        frame = %config.frame_service,
        output = %config.output_service,
        roi = ?config.roi,
        heads = dialect.output_heads(),
        budget_ms = config.latency_budget_ns / 1_000_000,
        queue = ?config.queue_policy,
        health = %health_name,
        "{running_label}"
    );

    let pulse_received = mana_pulse::counter("frames.received");
    let pulse_published = mana_pulse::counter("frames.published");
    let pulse_stale = mana_pulse::counter("frames.stale_dropped");
    let pulse_errors = mana_pulse::counter("inference.errors");
    let pulse_overflow = mana_pulse::counter("loan.overflow");
    let pulse_latency = mana_pulse::histogram("inference.latency_us");
    let pulse_e2e = mana_pulse::histogram("e2e.frame_to_detect_us");
    let pulse_preprocess = mana_pulse::histogram("inference.preprocess_us");
    let pulse_infer = mana_pulse::histogram("inference.infer_us");
    let pulse_decode = mana_pulse::histogram("inference.decode_us");
    let mut consecutive_errors: u32 = 0;
    const MAX_CONSECUTIVE_ERRORS: u32 = 5;
    let mut last_frame_ns: i64 = now_wall_ns();
    let mut bufs = ScratchBufs { crop: Vec::new(), tensor: Vec::new() };

    // Heartbeat: publish liveness on the Health topic at most once per second.
    // Errors are logged but never propagated — heartbeat is diagnostic, not
    // mission-critical. The main subscriber/publisher loop is the liveness signal.
    let mut last_hb_ns: i64 = 0;
    let mut beat = |frame_id: u64, now_ns: i64| {
        if now_ns.saturating_sub(last_hb_ns) > 1_000_000_000 {
            last_hb_ns = now_ns;
            let hb = HeartbeatV1 { frame_id, timestamp_ns: now_ns };
            let hb_bytes: &[u8] = bytemuck::bytes_of(&hb);
            match hb_publisher.loan_slice(hb_bytes.len()) {
                Ok(mut s) => {
                    s.payload_mut().copy_from_slice(hb_bytes);
                    if let Err(e) = s.send() {
                        tracing::warn!("heartbeat send error: {e:#}");
                    }
                }
                Err(e) => {
                    tracing::warn!("heartbeat loan error: {e:#}");
                }
            }
        }
    };

    loop {
        if mana_pulse::is_shutdown_requested() {
            tracing::info!("shutdown requested — stopping inference");
            break Ok(());
        }
        // Per-iteration safety guard: on Drop it pings the watchdog
        // (liveness) and, if `produced()` was called, records readiness.
        // An idle/starved loop keeps pinging (alive) but goes not-ready
        // after the readiness window — exactly the starvation signal the
        // graduated watchdog needs.
        let mut tick = mana_pulse::Tick::begin();
        // Realtime-native keep-last: `receive_latest` drains to the FRESHEST
        // queued frame (mana-bus bounds the drain by the configured buffer) so we
        // process the newest, not the oldest. `All` mode takes them in order.
        let received = match config.queue_policy {
            QueuePolicy::Latest => subscriber.receive_latest()?,
            QueuePolicy::All => subscriber.receive()?,
        };
        let sample = match received {
            Some(s) => s,
            None => {
                let now_ns = now_wall_ns();
                let idle_ms = (now_ns.saturating_sub(last_frame_ns)) / 1_000_000;
                if idle_ms > 5_000 && pulse_received.get() > 0 {
                    tracing::warn!(idle_ms, "no frames received — possible stall");
                }
                // Still alive, just starved: keep beating so the watchdog
                // doesn't restart a healthy-but-idle service.
                beat(pulse_received.get(), now_ns);
                std::thread::sleep(std::time::Duration::from_millis(1));
                continue;
            }
        };

        pulse_received.inc();
        let now_ns = now_wall_ns();
        last_frame_ns = now_ns;
        let payload = sample.payload();
        let frame = match mana_bus::FrameBatch::new(payload) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(error = %e, "malformed frame payload — skipping");
                continue;
            }
        };
        let header = frame.header();
        let pixels = frame.tail();

        // Clamp at 0: if the wall clock stepped backwards (NTP / RTC fix) the
        // raw delta goes negative and `as u64` would wrap to a huge "age",
        // dropping every fresh frame as stale. A backward step means "treat as
        // fresh", not "ancient".
        let age_ns = now_ns.saturating_sub(header.timestamp_ns).max(0);
        if (age_ns as u64) > config.latency_budget_ns && config.latency_budget_ns != u64::MAX {
            pulse_stale.inc();
            let stale = pulse_stale.get();
            if stale.is_multiple_of(100) {
                tracing::warn!(
                    frame = header.frame_id,
                    age_ms = age_ns / 1_000_000,
                    total_stale_dropped = stale,
                    "stale frame dropped"
                );
            }
            continue;
        }

        let t0 = Instant::now();
        let timing = InferenceTiming {
            preprocess: Some(pulse_preprocess.clone()),
            infer: Some(pulse_infer.clone()),
            decode: Some(pulse_decode.clone()),
        };
        let result = infer_frame(driver, dialect, config, header, pixels, &mut bufs, &timing);
        let elapsed_us = t0.elapsed().as_micros() as u64;
        pulse_latency.observe(elapsed_us);
        match result {
            Ok(Some(output)) => {
                consecutive_errors = 0;
                pulse_published.inc();
                // Cross-process e2e latency: skip the sample on a clock step
                // rather than poison the histogram with a false 0 / huge spike.
                if let Some(e2e_us) = mana_types::elapsed_us_since(header.timestamp_ns) {
                    pulse_e2e.observe(e2e_us);
                }
                if let SinkOutcome::Dropped = sink(dialect, &output, &pulse_overflow) {
                    continue;
                }
                tick.produced();
            }
            Ok(None) => { /* too few output heads — skip */ }
            Err(e) => {
                pulse_errors.inc();
                consecutive_errors += 1;
                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                    tracing::error!(consecutive = consecutive_errors, "inference failed repeatedly, exiting");
                    return Err(e);
                }
                tracing::warn!(error = %e, consecutive = consecutive_errors, "inference error — skipping frame");
                continue;
            }
        }

        beat(header.frame_id, now_ns);

        let r = pulse_received.get();
        if r.is_multiple_of(100) {
            let p = pulse_published.get();
            let s = pulse_stale.get();
            tracing::info!(
                frames_received = r,
                frames_published = p,
                stale_dropped = s,
                skipped = r.saturating_sub(p).saturating_sub(s),
                frame_age_ms = age_ns / 1_000_000,
                "throughput"
            );
        }
        // `tick` drops here → main_loop_ping() (+ mark_produced() on publish).
    }
}

/// Vision service for typed POD messages (`DetectionBatchV1`, `PoseBatchV1`, …).
///
/// Publishes each decoded [`Dialect::Output`] as a zero-copy byte slice. The
/// fixed-size header travels alone; this is the common case for detect/pose.
pub fn run_dialect_service<D, Dia>(
    node: &Node<ipc::Service>,
    driver: &mut D,
    dialect: &mut Dia,
    config: &ServiceConfig,
) -> anyhow::Result<()>
where
    D: InferenceDriver + ?Sized,
    Dia: Dialect + ?Sized,
{
    let out_publisher = SlicePublisher::for_type_with_qos::<Dia::Output>(
        node,
        &config.output_service,
        64, // slack: worst-case tail beyond the fixed header
        config.output_qos,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    run_engine(
        node,
        driver,
        dialect,
        config,
        "vision service running",
        |_dialect, output, pulse_overflow| {
            let output_bytes: &[u8] = bytemuck::bytes_of(output);
            let mut sample = match out_publisher.loan_slice(output_bytes.len()) {
                Ok(s) => s,
                Err(e) => {
                    pulse_overflow.inc();
                    tracing::warn!(error = %e, "output loan overflow — frame dropped");
                    return SinkOutcome::Dropped;
                }
            };
            sample.payload_mut().copy_from_slice(output_bytes);
            if let Err(e) = sample.send() {
                pulse_overflow.inc();
                tracing::warn!(error = %e, "output send failed — frame dropped");
            }
            SinkOutcome::Published
        },
    )
}

/// Segmentation-specific vision service. Packs the [`SegmentationBatchV1`] header
/// plus per-segment compact mask payloads inline in a byte-slice iceoryx2 chunk,
/// so the variable-length masks travel alongside the fixed header in shared memory.
pub fn run_segment_service<D, Dia>(
    node: &Node<ipc::Service>,
    driver: &mut D,
    dialect: &mut Dia,
    config: &ServiceConfig,
) -> anyhow::Result<()>
where
    D: InferenceDriver + ?Sized,
    Dia: SegmentDialect + ?Sized,
{
    // Variable-length packed chunks: declare the worst-case slice up front.
    // SlicePublisher uses the default PowerOfTwo allocation strategy so a
    // pathological mask can grow without re-creating the publisher.
    let publisher = SlicePublisher::new_with_qos(
        node,
        &config.output_service,
        std::mem::align_of::<SegmentationBatchV1>(),
        Some(MAX_SEGMENT_CHUNK_BYTES),
        config.output_qos,
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;

    run_engine(
        node,
        driver,
        dialect,
        config,
        "segment service running (byte-slice publisher)",
        |dialect, batch, pulse_overflow| {
            let payloads = dialect.take_payloads();
            let size = batch.chunk_size();
            let mut sample = match publisher.loan_slice(size) {
                Ok(s) => s,
                Err(e) => {
                    pulse_overflow.inc();
                    tracing::warn!(error = %e, size, "segment loan overflow — frame dropped");
                    return SinkOutcome::Dropped;
                }
            };
            batch.write_packed_chunk(&payloads, sample.payload_mut());
            if let Err(e) = sample.send() {
                pulse_overflow.inc();
                tracing::warn!(error = %e, "segment send failed — frame dropped");
            }
            SinkOutcome::Published
        },
    )
}
