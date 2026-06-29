// mana-types/src/health.rs — Health / liveness wire format
// =========================================================
//
// Heartbeat published periodically by each service so consumers can detect
// hangs by the *absence* of heartbeats within a timeout window. This is the
// liveness signal; freshness/readiness lives in [`crate::pulse::PulseSnapshotV1`].

/// Heartbeat published periodically by each service on `{prefix}/Health/{name}`.
/// Consumers can detect hangs by absence of heartbeats within a timeout.
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct HeartbeatV1 {
    pub frame_id: u64,
    pub timestamp_ns: i64,
}
const _HB_SZ: [(); 16] = [(); core::mem::size_of::<HeartbeatV1>()];

// SAFETY: HeartbeatV1 is #[repr(C)] with only primitive fields (u64, i64),
// no padding, no pointers — safe to place in shared memory.
#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: all fields are primitive — no pointers, no alloc, no padding. Safe for SHM placement.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for HeartbeatV1 {}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::mem;

    #[test]
    fn layout_heartbeat_v1() {
        assert_eq!(mem::size_of::<HeartbeatV1>(), 16, "ABI BREAK: HeartbeatV1 size");
        assert_eq!(mem::align_of::<HeartbeatV1>(), 8);
    }
}
