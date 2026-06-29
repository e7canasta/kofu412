//! Geometry mechanisms (no drawing).
//!
//! Pure, allocation-light functions that turn masks and polygons into
//! geometric descriptions: oriented bounding boxes ([`obb`]) and contour
//! polygonization ([`polygon`]). These are independent of any image buffer
//! and are easy to unit-test and benchmark in isolation.

pub mod obb;
pub mod polygon;
