// mana-runtime/src/pipeline.rs — The per-frame inference pipeline.
// ================================================================
// [`infer_frame`] is the body of the Engine superloop factored out so the EXACT
// runtime path (ROI crop → preprocess → infer → decode) can also be exercised
// offline by a standalone tool — no iceoryx2 needed. The Engine loop in
// `engine.rs` and the standalone tool share this one function.

use std::time::Instant;

use mana_driver::InferenceDriver;
use mana_types::frame::RawFrameV1;

use crate::config::ServiceConfig;
use crate::dialect::Dialect;
use crate::roi::RoiGeom;

/// Optional per-stage timing hooks for [`infer_frame`].
///
/// Each field is an optional [`mana_pulse::HistogramHandle`] observed at the
/// end of its stage. Pass `InferenceTiming::off()` when running offline
/// (standalone tool, golden tests) — all three observers are `None`.
pub struct InferenceTiming {
    pub preprocess: Option<mana_pulse::HistogramHandle>,
    pub infer: Option<mana_pulse::HistogramHandle>,
    pub decode: Option<mana_pulse::HistogramHandle>,
}

impl InferenceTiming {
    /// No-op timing — use when histograms are not available (standalone, tests).
    pub const fn off() -> Self {
        Self { preprocess: None, infer: None, decode: None }
    }

    /// Observe elapsed µs on `handle` if it is `Some`.
    #[inline]
    fn observe_ms(handle: &Option<mana_pulse::HistogramHandle>, elapsed: std::time::Duration) {
        if let Some(ref h) = handle {
            h.observe(elapsed.as_micros() as u64);
        }
    }
}

/// Reusable scratch buffers owned by the caller to avoid per-frame allocation.
pub struct ScratchBufs {
    pub crop: Vec<u8>,
    pub tensor: Vec<f32>,
}

/// Run the per-frame pipeline ONCE: ROI crop → preprocess → infer → decode.
///
/// This is the body of the Engine superloop, factored out so the EXACT runtime
/// path (driver + dialect + ROI mechanism) can also be exercised offline by a
/// standalone tool — no iceoryx2 needed.
/// `pixels` is the full-frame RGB buffer;
/// `header` carries the frame dims/id.
/// Returns `None` if the model produced too
/// few output heads (the frame is skipped).
pub fn infer_frame<D, Dia>(
    driver: &mut D,
    dialect: &mut Dia,
    config: &ServiceConfig,
    header: &RawFrameV1,
    pixels: &[u8],
    bufs: &mut ScratchBufs,
    timing: &InferenceTiming,
) -> anyhow::Result<Option<Dia::Output>>
where
    D: InferenceDriver + ?Sized,
    Dia: Dialect + ?Sized,
{
    let (ox, oy, rw, rh) = config.roi.resolve(header.width, header.height);
    let full = ox == 0 && oy == 0 && rw == header.width && rh == header.height;
    let (src, cw, ch): (&[u8], u32, u32) = if full {
        (pixels, header.width, header.height)
    } else {
        mana_image::preprocess::crop_rgb_into(
            &mut bufs.crop, pixels, header.width, header.height, ox, oy, rw, rh,
        );
        (&bufs.crop[..], rw, rh)
    };

    let t_pre = Instant::now();
    dialect.preprocess_into(&mut bufs.tensor, src, cw, ch, config.input_w, config.input_h);
    InferenceTiming::observe_ms(&timing.preprocess, t_pre.elapsed());

    let t_infer = Instant::now();
    let shape = [3usize, config.input_h as usize, config.input_w as usize];
    let outputs = driver.infer(&bufs.tensor, shape)?;
    InferenceTiming::observe_ms(&timing.infer, t_infer.elapsed());
    if outputs.len() < dialect.output_heads() {
        tracing::warn!(
            frame = header.frame_id,
            got = outputs.len(),
            need = dialect.output_heads(),
            "too few output heads — skipping frame"
        );
        return Ok(None);
    }

    let geom = RoiGeom {
        frame_w: header.width,
        frame_h: header.height,
        ox,
        oy,
        rw: cw,
        rh: ch,
        input_w: config.input_w,
        input_h: config.input_h,
    };

    let t_decode = Instant::now();
    let result = dialect.decode(&outputs, header, &geom);
    InferenceTiming::observe_ms(&timing.decode, t_decode.elapsed());
    Ok(Some(result))
}
