// mana-types/src/ctl.rs — Control-plane command/reply wire types.
//
// mana-ctl publishes CtlCommandV1 on {prefix}/CtlCommand.
// mana-launch subscribes and publishes CtlReplyV1 on {prefix}/CtlReply.
//
// Both are #[repr(C)] Pod — zero-copy over iceoryx2 SHM.
//
// Hot params (runtime config without disk TOML): planned as a separate
// SHM service `{prefix}/CtlParams` — not embedded in CtlCommandV1.
// Rationale: CtlCommandV1 is compact (48 bytes), always acknowledged;
// embedding a config blob would break every consumer. A separate service
// lets the supervisor forward the blob only to the target component.
// Until that's built, RECONFIGURE (SIGUSR1) + file-based TOML reload
// is the hot-reload mechanism.

/// Command sent by the operator tool to the supervisor.
/// Published on `{prefix}/CtlCommand`.
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct CtlCommandV1 {
    /// Monotonic request id — echoed in the reply for correlation.
    pub request_id: u64,
    /// Wire schema version (currently 1). Bumped when command tags are
    /// added/removed. Supervisor rejects commands with unknown versions.
    pub schema_version: u8,
    /// 0 = restart, 1 = stop, 2 = shutdown
    pub command: u8,
    /// Null-terminated name of the target process (source_id).
    pub target_name: [u8; 32],
    #[doc(hidden)]
    pub _pad: [u8; 6],
}
const _CTLCMD_SZ: [(); 48] = [(); core::mem::size_of::<CtlCommandV1>()];

/// Reply sent by the supervisor after processing a command.
/// Published on `{prefix}/CtlReply`.
#[derive(Copy, Clone, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct CtlReplyV1 {
    /// Echoed from the request.
    pub request_id: u64,
    /// 0 = ack (command executed), 1 = unknown_node, 2 = error
    pub status: u8,
    #[doc(hidden)]
    pub _pad: [u8; 7],
}
const _CTLRPLY_SZ: [(); 16] = [(); core::mem::size_of::<CtlReplyV1>()];

impl CtlCommandV1 {
    pub const RESTART: u8 = 0;
    pub const STOP: u8 = 1;
    /// Request graceful shutdown of the entire pipeline — stops all
    /// children in reverse-dependency order and exits the supervisor.
    pub const SHUTDOWN: u8 = 2;
    /// SIGSTOP the target process group — freezes execution at kernel
    /// level. Heartbeats stop; the supervisor skips health checks.
    pub const PAUSE: u8 = 3;
    /// SIGCONT the target process group — resumes after PAUSE.
    pub const RESUME: u8 = 4;
    /// SIGUSR1 the target process group — signals "hot-reconfigure".
    /// Components may intercept SIGUSR1 to reload their TOML config
    /// without restart. Default behaviour: no-op.
    pub const RECONFIGURE: u8 = 5;

    pub const CURRENT_SCHEMA_VERSION: u32 = 1;

    /// Build a new command with the given request id.
    ///
    /// `target_name` is copied into the fixed `[u8; 32]` field. At most 31 bytes
    /// are stored so byte 31 is always `\0` — the field is **guaranteed
    /// NUL-terminated** (uapi convention: a foreign reader doing `strlen` never
    /// runs off the end). Callers should reject over-long names up front; this is
    /// the last-line truncation guard.
    pub fn new(request_id: u64, command: u8, target_name: &str) -> Self {
        let mut name = [0u8; 32];
        let len = target_name.len().min(31);
        name[..len].copy_from_slice(&target_name.as_bytes()[..len]);
        Self { request_id, schema_version: Self::CURRENT_SCHEMA_VERSION as u8, command, target_name: name, _pad: [0u8; 6] }
    }

    pub fn target_name_str(&self) -> &str {
        let end = self.target_name.iter().position(|&b| b == 0).unwrap_or(32);
        core::str::from_utf8(&self.target_name[..end]).unwrap_or("<invalid>")
    }
}

impl crate::SchemaVersioned for CtlCommandV1 {
    const CURRENT_SCHEMA_VERSION: u32 = Self::CURRENT_SCHEMA_VERSION;
    fn schema_version(&self) -> u32 {
        self.schema_version as u32
    }
}

impl CtlReplyV1 {
    pub const ACK: u8 = 0;
    pub const UNKNOWN_NODE: u8 = 1;
    pub const ERROR: u8 = 2;

    pub fn ack(request_id: u64) -> Self {
        Self { request_id, status: Self::ACK, _pad: [0u8; 7] }
    }

    pub fn unknown_node(request_id: u64) -> Self {
        Self { request_id, status: Self::UNKNOWN_NODE, _pad: [0u8; 7] }
    }

    pub fn error(request_id: u64) -> Self {
        Self { request_id, status: Self::ERROR, _pad: [0u8; 7] }
    }

    pub fn status_str(&self) -> &str {
        match self.status {
            Self::ACK => "ack",
            Self::UNKNOWN_NODE => "unknown_node",
            _ => "error",
        }
    }
}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for CtlCommandV1 {}

#[cfg(feature = "iceoryx2")]
#[allow(unsafe_code)]
// SAFETY: #[repr(C)] with only primitive fields — no pointers, no alloc, no padding. Safe for SHM.
unsafe impl iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend for CtlReplyV1 {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_roundtrip() {
        let cmd = CtlCommandV1::new(42, CtlCommandV1::RESTART, "mana-ingest");
        assert_eq!(cmd.request_id, 42);
        assert_eq!(cmd.command, CtlCommandV1::RESTART);
        assert_eq!(cmd.target_name_str(), "mana-ingest");
    }

    #[test]
    fn reply_roundtrip() {
        let reply = CtlReplyV1::ack(42);
        assert_eq!(reply.request_id, 42);
        assert_eq!(reply.status, CtlReplyV1::ACK);
        assert_eq!(reply.status_str(), "ack");

        let reply = CtlReplyV1::unknown_node(99);
        assert_eq!(reply.status, CtlReplyV1::UNKNOWN_NODE);

        let reply = CtlReplyV1::error(7);
        assert_eq!(reply.status, CtlReplyV1::ERROR);
    }

    #[test]
    fn target_name_always_nul_terminated() {
        // An over-long name truncates to 31 bytes, leaving byte 31 = NUL.
        let long = "a".repeat(40);
        let cmd = CtlCommandV1::new(1, CtlCommandV1::RESTART, &long);
        assert_eq!(cmd.target_name[31], 0, "byte 31 must be NUL");
        assert_eq!(cmd.target_name_str().len(), 31);
        // A normal name round-trips intact and is still NUL-terminated.
        let cmd = CtlCommandV1::new(2, CtlCommandV1::STOP, "mana-inference-segment");
        assert_eq!(cmd.target_name_str(), "mana-inference-segment");
        assert_eq!(cmd.target_name[31], 0);
    }

    #[test]
    fn layout() {
        assert_eq!(
            core::mem::size_of::<CtlCommandV1>(),
            48,
            "ABI BREAK: CtlCommandV1 size"
        );
        assert_eq!(
            core::mem::size_of::<CtlReplyV1>(),
            16,
            "ABI BREAK: CtlReplyV1 size"
        );
    }

    #[test]
    fn is_pod() {
        let cmd = CtlCommandV1::new(1, CtlCommandV1::STOP, "test");
        let bytes = bytemuck::bytes_of(&cmd);
        let roundtrip: &CtlCommandV1 = bytemuck::from_bytes(bytes);
        assert_eq!(roundtrip.request_id, 1);
    }
}
