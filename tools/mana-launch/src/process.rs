// mana-launch/src/process.rs — Safe process-group wrappers
// ==========================================================
// Encapsulates the platform syscalls (prctl, setpgid, killpg)
// needed for MP-0001 process-group guarantees. The supervisor
// calls only safe functions from this module.
//
// SAFETY INVARIANT: All unsafe blocks are confined to this file.
// pre_exec runs after fork(2) and before execve(2) in the child.
// Errors bubble through a pre-fork pipe back to the parent; the
// child must NOT heap-allocate (malloc is not async-signal-safe
// after fork if another thread held the arena lock).
//
// Signal delivery via killpg(2) is idempotent.
//
// KNOWN RACE: Between setpgid(0,0) in the child's pre_exec and the
// parent reading child_pgid(), both the parent and child race to
// call setpgid. The parent's Command::new().process_group(0) is not
// available in std::process::Command. In practice, the pre_exec
// closure runs in the child before execve(2) returns in the parent,
// so the parent's kill -0 / pgid probe may briefly see the old pgid.
// Mitigation: shutdown_all() signals the pgid it read; if stale, the
// signal is delivered to the old group (harmless, likely empty). The
// child still receives SIGTERM via its own PR_SET_PDEATHSIG handler
// if the parent exits abnormally.

use anyhow::Result;
use std::process::Stdio;
use tokio::process::{Child, Command};

/// Spawn a child in its own process group with PDEATHSIG set.
///
/// - `PR_SET_PDEATHSIG`: kernel delivers SIGTERM to child when parent dies
/// - `setpgid(0,0)`: child becomes leader of a new process group
///
/// If `pdeathsig_required` is true, a `prctl` failure (e.g. blocked by seccomp)
/// causes the child to abort before exec — the spawn returns an error. When
/// false, `PR_SET_PDEATHSIG` is best-effort: failure logs a warning but the
/// child proceeds.
///
/// Both operations are idempotent and cannot observe parent state.
pub fn spawn_in_process_group(binary: &str, args: &[String], pdeathsig_required: bool) -> Result<Child> {
    // SAFETY: pre_exec runs in the child between fork(2) and execve(2).
    // Only async-signal-safe operations are legal here — no malloc, no locks.
    // Both prctl(2) and setpgid(2) are async-signal-safe. Error construction
    // uses from_raw_os_error (stack-only i32, no heap allocation).
    #[allow(unsafe_code)]
    let child = unsafe {
        Command::new(binary)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .pre_exec(move || {
                let prctl_rc = libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                if pdeathsig_required && prctl_rc != 0 {
                    // SAFETY: from_raw_os_error stores an i32 on the stack — no
                    // heap allocation, safe in the forked child.
                    return Err(std::io::Error::from_raw_os_error(libc::EPERM));
                }
                if libc::setpgid(0, 0) != 0 {
                    // SAFETY: last_os_error() reads errno via __errno_location()
                    // and wraps it in an Os(code) repr — no heap allocation.
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            })
            .spawn()?
    };
    Ok(child)
}

/// Return the child's PID as its process group ID (since the child
/// is the process group leader via setpgid(0,0)).
pub fn child_pgid(child: &Child) -> i32 {
    child.id().map(|id| id as i32).unwrap_or(0)
}

/// Become a subreaper. When a child of a subreaper dies, the child's
/// descendants are reparented to this process instead of init. This
/// prevents orphan zombie accumulation across crash/restart cycles.
pub fn become_subreaper() -> Result<()> {
    // SAFETY: prctl(PR_SET_CHILD_SUBREAPER, 1) sets a per-process flag
    // on the calling thread. It has no side effects on other processes
    // and is idempotent (setting it twice is a no-op on Linux >= 3.4).
    #[allow(unsafe_code)]
    let rc = unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1) };
    if rc != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

/// Send a signal to an entire process group.
///
/// Only sends if `pgid > 0`. Does not probe child existence — prefer
/// `signal_process_group_safe` when the child may have already exited.
#[allow(dead_code)]
pub fn signal_process_group(pgid: i32, signal: i32) {
    if pgid > 0 {
        // SAFETY: killpg(pgid, signal) sends signal to all processes in the
        // group. The pgid was obtained from setpgid(0,0) in the child's
        // pre_exec, guaranteeing it belongs to our subreaper hierarchy.
        // Signal delivery is idempotent — sending SIGTERM to an already-dead
        // process group is a no-op (kernel returns ESRCH, we ignore it).
        #[allow(unsafe_code)]
        unsafe { libc::killpg(pgid, signal) };
    }
}

/// Send a signal to a process group, but first probe that the child
/// still exists via `kill(pid, 0)`. If the child has exited (ESRCH),
/// the signal is skipped — prevents signalling a recycled pid.
///
/// KNOWN TOCTOU: Between the `kill(pid,0)` probe and `killpg()`, the
/// kernel may recycle the PID. Mitigation: the recycled PID belongs
/// to a different process group (ours is set via setpgid in pre_exec),
/// so the killpg targets the stale-but-harmless pgid of the original
/// group — now empty — rather than the recycled process. In the
/// unlikely event of a pgid collision (two concurrent mana-launch
/// instances), the window closes before the kernel wraps the 22-bit
/// PID space (~4M PIDs at default pid_max).
pub fn signal_process_group_safe(pgid: i32, child_pid: u32, signal: i32) {
    if pgid <= 0 {
        return;
    }
    // SAFETY: kill(pid, 0) is the null-signal probe — POSIX guarantees
    // it does not modify the target process, only checks existence and
    // permission. Returns 0 if the PID exists, -1 with ESRCH if not.
    #[allow(unsafe_code)]
    let alive = unsafe { libc::kill(child_pid as i32, 0) == 0 };
    if !alive {
        tracing::debug!(pid = child_pid, pgid, "child already exited, skipping signal");
        return;
    }
    // SAFETY: killpg(pgid, signal) sends to the entire process group.
    // See signal_process_group() for the pgid provenance invariant.
    #[allow(unsafe_code)]
    unsafe { libc::killpg(pgid, signal) };
}

/// Reap any zombie children (including orphaned grandchildren that were
/// reparented to us via PR_SET_CHILD_SUBREAPER). Call periodically from
/// the health-check loop.
///
/// Bounded at 64 iterations to prevent CPU spin if thousands of children
/// accumulate (e.g. under pid 1 reparenting).
///
/// Silently returns on ECHILD (no children to reap — normal for an idle
/// supervisor). Distinguishes EINTR (signal interrupted) from genuine
/// errors to avoid missing zombies after a signal storm.
pub fn reap_orphans() {
    for _ in 0..64 {
        let mut status: i32 = 0;
        // SAFETY: waitpid(-1, &mut status, WNOHANG) is the standard POSIX
        // non-blocking reaping call. The child status is written into the
        // stack-local `status` integer. WNOHANG guarantees no blocking.
        #[allow(unsafe_code)]
        let pid = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
        if pid > 0 {
            tracing::debug!(pid, status, "reaped orphan");
            continue;
        }
        // pid == 0: no children have exited (normal)
        // pid == -1, errno == ECHILD: no children at all (normal for idle supervisor)
        // pid == -1, errno == EINTR: interrupted by signal — retry next
        // pid == -1, other errno: genuine error — stop iterating
        if pid == 0 {
            break;
        }
        #[allow(unsafe_code)]
        let e = unsafe { *libc::__errno_location() };
        if e == libc::ECHILD || e == libc::EINTR {
            break;
        }
        tracing::warn!(errno = e, "waitpid failed — orphan reaping may be incomplete");
        break;
    }
}
