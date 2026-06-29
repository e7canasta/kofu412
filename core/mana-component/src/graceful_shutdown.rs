// mana-component/src/graceful_shutdown.rs — SIGTERM/SIGINT handler
//
// Installs signal handlers that call `mana_pulse::shutdown()` on
// SIGTERM and SIGINT. The `run()` loop checks this flag each iteration
// and exits gracefully: enter_safe_state() → shutdown() → return.
//
// This module gates on `cfg(unix)` — on non-Unix platforms,
// `install_handlers()` is a no-op and `run()` never receives the
// shutdown signal. The supervisor's SIGKILL still works everywhere.

#![allow(unsafe_code)]

#[cfg(unix)]
mod imp {
    use std::sync::atomic::{AtomicBool, Ordering};

    static INSTALLED: AtomicBool = AtomicBool::new(false);

    extern "C" fn handle_signal(_signum: i32) {
        // SAFETY: this is a signal handler — we can only call
        // async-signal-safe functions. `AtomicBool::store` is
        // lock-free and safe to call from a signal handler.
        mana_pulse::shutdown();
    }

    extern "C" fn handle_reconfigure(_signum: i32) {
        // SAFETY: async-signal-safe. AtomicBool::store is lock-free.
        mana_pulse::request_reconfigure();
    }

    /// Install SIGTERM and SIGINT handlers. Idempotent — second call is a no-op.
    ///
    /// On signal reception, the handler calls [`mana_pulse::shutdown()`],
    /// which sets the SHUTDOWN flag. The [`super::run`] loop checks this flag
    /// each iteration and exits gracefully.
    ///
    /// Called automatically by [`super::run`] — manual call is only needed
    /// for standalone components (not using the `ManaComponent` trait).
    pub fn install_handlers() {
        if INSTALLED.swap(true, Ordering::AcqRel) {
            return; // already installed
        }
        // SAFETY: sigaction is async-signal-safe. The handlers only call
        // mana_pulse::shutdown() / request_reconfigure() which set AtomicBools.
        #[allow(function_casts_as_integer)]
        unsafe {
            let mut act: libc::sigaction = std::mem::zeroed();
            act.sa_sigaction = handle_signal as usize;
            act.sa_flags = libc::SA_SIGINFO;
            libc::sigaction(libc::SIGTERM, &act, std::ptr::null_mut());
            libc::sigaction(libc::SIGINT, &act, std::ptr::null_mut());

            // SIGUSR1 → hot-reconfigure (re-read TOML from disk)
            let mut usr1_act: libc::sigaction = std::mem::zeroed();
            usr1_act.sa_sigaction = handle_reconfigure as usize;
            usr1_act.sa_flags = libc::SA_SIGINFO;
            libc::sigaction(libc::SIGUSR1, &usr1_act, std::ptr::null_mut());
        }
        tracing::info!("installed SIGTERM/SIGINT/SIGUSR1 handlers — graceful shutdown + hot-reconfigure enabled");
    }
}

#[cfg(not(unix))]
mod imp {
    /// No-op on non-Unix platforms.
    pub fn install_handlers() {}
}

pub use imp::install_handlers;
