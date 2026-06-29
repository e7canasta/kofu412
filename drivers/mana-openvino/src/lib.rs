// mana-openvino — OpenVINO backend for the Driver plane.
// ============================================================
// The second real `mana_driver::InferenceDriver` implementation (after ORT),
// which is what validates the seam. Distilled from the legacy reference
// `legacy-crates/mana-models/src/session.rs` (`ManaSession`) — we copy only the
// `openvino` crate calls, NOT the legacy `mana-core` surface (Device / metadata /
// batch reshape). See [[inference-three-planes]].
//
// The Driver is MECHANISM only: `tensors → tensors`. No preprocess, no batch —
// the legacy `InferBackend` god-trait is deliberately NOT recreated.
//
// The OpenVINO runtime is a SYSTEM library, so the backend is behind the
// `openvino` feature. Without it this crate is empty.
#![forbid(unsafe_code)]

#[cfg(feature = "openvino")]
mod session;

#[cfg(feature = "openvino")]
pub use session::OpenVinoSession;
