// mana-viz/src/viewer.rs — Rerun integration
// ==========================================
// Manages the Rerun recording session. Logs all entity types
// with proper entity paths and timestamps for the timeline view.
//
// Rerun .rrd files can be replayed later for offline pipeline
// testing without running the full stack.

use crate::config::VizConfig;
use anyhow::{bail, Result};
use mana_types::event::SceneEventType;
use mana_types::entity::EntityBatchV1;
use mana_types::frame::RawFrameV1;
use mana_types::pose::PoseBatchV1;
use mana_types::segmentation::SegmentationBatchV1;

pub struct RerunViewer {
    rec: rerun::RecordingStream,
    stream_path: String,
    /// Reusable buffer for segmentation class-id overlay (frame_w × frame_h).
    /// Avoids 2 MB alloc per frame at 1080p.
    seg_overlay: Vec<u8>,
}

impl RerunViewer {
    pub fn new(cfg: &VizConfig) -> Result<Self> {
        let rec = if cfg.record() && !cfg.recording.path.is_empty() {
            // Save to .rrd file for offline replay
            rerun::RecordingStreamBuilder::new("mana-viz")
                .save(&cfg.recording.path)
                .map_err(|e| anyhow::anyhow!("rerun save failed: {e}"))?
        } else {
            // Connect to running Rerun Viewer via TCP
            let addr: std::net::SocketAddr = cfg.rerun_addr().parse()
                .map_err(|e| anyhow::anyhow!("invalid rerun_addr '{}': {e}", cfg.rerun_addr()))?;
            rerun::RecordingStreamBuilder::new("mana-viz")
                .connect_tcp_opts(addr, None)
                .map_err(|e| anyhow::anyhow!(
                    "rerun connect to {addr} failed: {e}. Is 'rerun' running?"
                ))?
        };

        let stream_path = format!("stream/{}", cfg.stream.id);
        tracing::info!(
            stream = %cfg.stream.id,
            addr = %cfg.rerun_addr(),
            record = cfg.record(),
            "Rerun viewer connected"
        );

        Ok(Self { rec, stream_path, seg_overlay: Vec::new() })
    }

    /// Called by the subscriber loop periodically.
    pub fn tick(&mut self) -> Result<()> {
        // No explicit tick needed — rerun processes log calls asynchronously.
        // Brief yield to avoid busy-looping the subscriber.
        std::thread::sleep(std::time::Duration::from_millis(10));
        Ok(())
    }

    // ── Logging methods (one per service) ────────────────────

    pub fn log_frame(&mut self, frame: &RawFrameV1, pixel_data: &[u8]) -> Result<()> {
        self.rec.set_time_sequence("timestamp_ns", frame.timestamp_ns);
        let expected = (frame.width * frame.height * 3) as usize;
        if pixel_data.len() < expected {
            bail!("frame pixel data too short: {} bytes, expected {expected}", pixel_data.len());
        }
        let img = rerun::Image::from_rgb24(
            pixel_data[..expected].to_vec(),
            [frame.width, frame.height],
        );
        let path = format!("{}/camera/frame", self.stream_path);
        self.rec.log(path.as_str(), &img)?;
        Ok(())
    }

    pub fn log_entities(&mut self, batch: &EntityBatchV1) -> Result<()> {
        let entities = batch.valid();
        if entities.is_empty() {
            return Ok(());
        }

        let n = entities.len();
        let mut half_sizes = Vec::with_capacity(n);
        let mut centers = Vec::with_capacity(n);
        let mut class_ids = Vec::with_capacity(n);
        let mut labels = Vec::with_capacity(n);
        for e in entities.iter() {
            half_sizes.push(rerun::datatypes::Vec2D([e.w / 2.0, e.h / 2.0]));
            centers.push(rerun::datatypes::Vec2D([e.cx, e.cy]));
            class_ids.push(e.class_id);
            labels.push(format!("id:{} cls:{} cf:{:.2}", e.track_id, e.class_id, e.confidence));
        }
        let boxes = rerun::Boxes2D::from_centers_and_half_sizes(centers, half_sizes)
            .with_class_ids(class_ids)
            .with_labels(labels);
        let path = format!("{}/Entity", self.stream_path);
        self.rec.log(path.as_str(), &boxes)?;

        tracing::debug!(frame_id = batch.frame_id, entities = n, "entities logged");
        Ok(())
    }

    pub fn log_poses(&mut self, batch: &PoseBatchV1) -> Result<()> {
        let count = batch.count.min(batch.poses.len() as u32) as usize;
        if count == 0 {
            return Ok(());
        }

        let mut all_points = Vec::with_capacity(count * mana_types::pose::MAX_KEYPOINTS);
        let mut all_labels = Vec::with_capacity(count * mana_types::pose::MAX_KEYPOINTS);

        for i in 0..count {
            let pose = &batch.poses[i];
            let n_kp = pose.count.min(pose.keypoints.len() as u32) as usize;
            for j in 0..n_kp {
                let kp = &pose.keypoints[j];
                if kp.confidence > 0.0 {
                    all_points.push(rerun::datatypes::Vec2D([kp.x, kp.y]));
                    all_labels.push(format!("pose{}_kp{}", i, j));
                }
            }
        }

        if !all_points.is_empty() {
            let points = rerun::Points2D::new(all_points)
                .with_labels(all_labels)
                .with_radii([3.0]);
            let path = format!("{}/pose/keypoints", self.stream_path);
            self.rec.log(path.as_str(), &points)?;
        }

        tracing::debug!(frame_id = batch.frame_id, poses = count, "poses logged");
        Ok(())
    }

    pub fn log_segments(&mut self, batch: &SegmentationBatchV1, payloads: &[&[u8]]) -> Result<()> {
        let segments = batch.valid();
        if segments.is_empty() || payloads.is_empty() {
            return Ok(());
        }

        let fw = batch.frame_w as usize;
        let fh = batch.frame_h as usize;
        if fw == 0 || fh == 0 {
            return Ok(());
        }

        // Build a class-id overlay (one byte per pixel, row-major).
        // 0 = background, 1+ = class_id shifted into colour space.
        // Reuse heap allocation across frames — avoid 2 MB + 8 MB alloc
        // per frame at 1080p. clear() keeps capacity; resize(n, 0) zeroes.
        self.seg_overlay.clear();
        self.seg_overlay.resize(fw * fh, 0);
        let overlay = &mut self.seg_overlay;

        for (si, seg) in segments.iter().enumerate() {
            if si >= payloads.len() {
                break;
            }
            let payload = payloads[si];
            if payload.len() < 12 {
                continue; // need at least offset_x + offset_y + num_counts
            }
            if seg.mask_encoding != mana_types::segmentation::MASK_ENCODING_COMPACT_MASK {
                continue;
            }

            // SAFETY: the slice windows [0..4], [4..8], [8..12] are
            // fixed at 4 bytes, validated by `payload.len() < 12` above.
            // try_into() on a 4-byte slice always succeeds.
            let offset_x = u32::from_ne_bytes(payload[0..4].try_into().unwrap()) as usize;
            let offset_y = u32::from_ne_bytes(payload[4..8].try_into().unwrap()) as usize;
            let num_counts = u32::from_ne_bytes(payload[8..12].try_into().unwrap()) as usize;
            if num_counts == 0 {
                continue;
            }
            let counts_raw = payload.get(12..12 + 4 * num_counts);
            let Some(counts_raw) = counts_raw else { continue };

            let mw = seg.mask_width as usize;
            let mh = seg.mask_height as usize;
            if mw == 0 || mh == 0 {
                continue;
            }

            // Decode column-major RLE (COCO format) into the overlay.
            // The RLE scans top-to-bottom (column-major), alternating
            // background (even) and foreground (odd) runs.
            // Foreground pixels get the segment's class_id (offset + 1 so 0 = bg).
            let class = seg.class_id.saturating_add(1).max(1) as u8;
            let mut col = 0usize;
            let mut row = 0usize;

            for i in 0..num_counts {
                // SAFETY: `counts_raw` is validated above via
                // `payload.get(12..12 + 4 * num_counts)`, so the window
                // `i*4..(i+1)*4` is within bounds and exactly 4 bytes.
                let count = u32::from_ne_bytes(
                    counts_raw[i * 4..(i + 1) * 4].try_into().unwrap(),
                ) as usize;

                if i % 2 == 1 {
                    // Foreground run
                    for _ in 0..count {
                        if col < mw && row < mh {
                            let px = (offset_y + row) * fw + offset_x + col;
                            if px < overlay.len() {
                                overlay[px] = class;
                            }
                        }
                        row += 1;
                        if row >= mh {
                            row = 0;
                            col += 1;
                        }
                    }
                } else {
                    // Background run: just advance the cursor
                    row += count;
                    while row >= mh {
                        row -= mh;
                        col += 1;
                    }
                }
            }
        }

        // Convert class-id overlay to RGBA image with semi-transparent colours.
        // Class colours: rotate through a small palette so distinct segments
        // show up as different hues.
        let palette: [[u8; 4]; 8] = [
            [255, 0, 0, 120],     // red
            [0, 255, 0, 120],     // green
            [0, 0, 255, 120],     // blue
            [255, 255, 0, 120],   // yellow
            [255, 0, 255, 120],   // magenta
            [0, 255, 255, 120],   // cyan
            [255, 128, 0, 120],   // orange
            [128, 0, 255, 120],   // purple
        ];
        let mut rgba = vec![0u8; fw * fh * 4];
        for (i, &class_id) in overlay.iter().enumerate() {
            if class_id > 0 {
                let color = palette[(class_id as usize - 1) % palette.len()];
                let o = i * 4;
                rgba[o] = color[0];
                rgba[o + 1] = color[1];
                rgba[o + 2] = color[2];
                rgba[o + 3] = color[3];
            }
        }

        let image = rerun::Image::from_rgba32(rgba, [fw as u32, fh as u32]);
        let path = format!("{}/segmentation/overlay", self.stream_path);
        self.rec.log(path.as_str(), &image)?;

        tracing::debug!(
            frame_id = batch.frame_id,
            segments = segments.len(),
            "segmentation overlay rendered"
        );
        Ok(())
    }

    pub fn log_scene_event(&mut self, event_type: SceneEventType, frame_id: u64) -> Result<()> {
        let event_name = match event_type {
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
        let path = format!("{}/scene/events", self.stream_path);
        self.rec.log(
            path.as_str(),
            &rerun::TextLog::new(format!("[{event_name}] frame_id={frame_id}")),
        )?;
        Ok(())
    }
}
