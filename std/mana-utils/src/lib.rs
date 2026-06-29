// mana-utils — Shared utilities across all mana binaries.
// ==========================================================
// Small helpers that every CLI tool needs: Ctrl-C handler,
// signal helpers, source_id decoding. No bus/types/pulse
// dependency — just tokio signals + std.


use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Spawn a background thread that listens for Ctrl-C and sets an
/// AtomicBool to false when received. Returns the flag so the caller
/// can poll `running.load(Ordering::Acquire)` in its main loop.
///
/// Uses its own tokio runtime (created in the background thread) so
/// it works both in sync and async contexts — no need for the caller
/// to run a tokio reactor.
pub fn ctrl_c_handler() -> Arc<AtomicBool> {
    let running = Arc::new(AtomicBool::new(true));
    let r = running.clone();
    std::thread::Builder::new()
        .name("ctrl-c".into())
        .spawn(move || {
            let rt = tokio::runtime::Runtime::new()
                .expect("failed to create tokio runtime for Ctrl-C handler");
            rt.block_on(async {
                tokio::signal::ctrl_c().await.ok();
                r.store(false, Ordering::Release);
            });
        })
        .expect("failed to spawn ctrl-c handler thread");
    running
}

/// Decode a 32-byte null-padded UTF-8 source_id field into a &str.
///
/// PulseSnapshotV1 carries source_id as `[u8; 32]`. This helper
/// trims trailing zeros and returns the printable prefix. Empty
/// or all-null fields return `"<unnamed>"`.
pub fn source_id_to_str(raw: &[u8; 32]) -> &str {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(32);
    let s = std::str::from_utf8(&raw[..end]).unwrap_or("<invalid>");
    if s.is_empty() { "<unnamed>" } else { s }
}
