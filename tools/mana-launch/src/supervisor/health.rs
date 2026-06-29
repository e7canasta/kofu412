// mana-launch/src/supervisor/health.rs — pure watchdog escalation logic
//
// The graduated watchdog's *decision* is separated from its *effects*
// (signalling, logging, restart scheduling) so the threshold math can be
// unit-tested without spawning a single process. `watchdog.rs` owns the
// side effects; this module owns the policy.

use crate::config::LifecycleConfig;

/// Escalation level for a component that is alive (pulse ticking) but
/// reporting `ready = false` for a number of consecutive checks.
///
/// Levels are ordered by severity. The wall-clock time to reach each level
/// is roughly `threshold × heartbeat_timeout_secs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum NotReady {
    /// Below the warning threshold — no action.
    Below,
    /// Operator-visible warning; component may still recover on its own.
    Warning,
    /// Component is unhealthy; operator should investigate.
    Unhealthy,
    /// Component is isolated; the supervisor sends SIGTERM and restarts it.
    Isolated,
}

/// Classify a not-ready streak against the configured thresholds.
///
/// Checked most-severe first so the highest reached threshold wins even if
/// an operator configures them out of the default ordering.
pub(super) fn classify_not_ready(count: u32, cfg: &LifecycleConfig) -> NotReady {
    if count >= cfg.heartbeat_isolated_threshold {
        NotReady::Isolated
    } else if count >= cfg.heartbeat_unhealthy_threshold {
        NotReady::Unhealthy
    } else if count >= cfg.heartbeat_warning_threshold {
        NotReady::Warning
    } else {
        NotReady::Below
    }
}

/// A component with no pulse at all is declared dead once the stale streak
/// reaches the dead threshold — it gets SIGKILLed and restarted.
pub(super) fn is_dead(stale_count: u32, cfg: &LifecycleConfig) -> bool {
    stale_count >= cfg.heartbeat_dead_threshold
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Defaults: warning=2, unhealthy=5, isolated=10, dead=3.
    fn cfg() -> LifecycleConfig {
        LifecycleConfig::default()
    }

    #[test]
    fn not_ready_escalates_through_levels() {
        let c = cfg();
        assert_eq!(classify_not_ready(0, &c), NotReady::Below);
        assert_eq!(classify_not_ready(1, &c), NotReady::Below);
        assert_eq!(classify_not_ready(2, &c), NotReady::Warning);
        assert_eq!(classify_not_ready(4, &c), NotReady::Warning);
        assert_eq!(classify_not_ready(5, &c), NotReady::Unhealthy);
        assert_eq!(classify_not_ready(9, &c), NotReady::Unhealthy);
        assert_eq!(classify_not_ready(10, &c), NotReady::Isolated);
        assert_eq!(classify_not_ready(99, &c), NotReady::Isolated);
    }

    #[test]
    fn most_severe_threshold_wins_when_misordered() {
        // Operator misconfigures warning above unhealthy; the isolated/
        // unhealthy checks still take precedence because they run first.
        let mut c = cfg();
        c.heartbeat_warning_threshold = 100;
        c.heartbeat_unhealthy_threshold = 3;
        c.heartbeat_isolated_threshold = 6;
        assert_eq!(classify_not_ready(2, &c), NotReady::Below);
        assert_eq!(classify_not_ready(3, &c), NotReady::Unhealthy);
        assert_eq!(classify_not_ready(6, &c), NotReady::Isolated);
    }

    #[test]
    fn dead_threshold_boundary() {
        let c = cfg();
        assert!(!is_dead(0, &c));
        assert!(!is_dead(2, &c));
        assert!(is_dead(3, &c));
        assert!(is_dead(4, &c));
    }
}
