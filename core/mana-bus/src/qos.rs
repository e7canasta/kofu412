// mana-bus/src/qos.rs — Declarative service-level QoS (ADR-016).
//
// A `QosProfile` carries the iceoryx2 publish-subscribe service limits that an
// operator can tune per topic from the launch TOML: history depth, subscriber
// buffer, and the participant caps. It is resolved once per component from the
// `[qos]` section (global defaults + per-topic overrides) and threaded into the
// publisher/subscriber builders.
//
// iceoryx2 fixes these at service *creation* and all participants of a topic must
// agree (open_or_create), so the values must come from a shared source the whole
// stream reads identically — the launch TOML — not divergent per-component
// configs. See docs/mana-rolling/16-declarative-qos.md.
//
// A field of `None` means "leave the iceoryx2 default" — an absent `[qos]`
// section yields an all-`None` profile and reproduces today's behaviour exactly.

use crate::ManaBusError;
use iceoryx2::prelude::*;

/// Resolved service-level QoS for a single topic. `None` = keep the iceoryx2
/// default (so the empty profile is a no-op).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QosProfile {
    /// Retained samples for late-joining subscribers.
    pub history_size: Option<usize>,
    /// Max samples a subscriber can hold before the queue overflows.
    pub subscriber_max_buffer_size: Option<usize>,
    /// Max concurrent publishers on the service.
    pub max_publishers: Option<usize>,
    /// Max concurrent subscribers on the service.
    pub max_subscribers: Option<usize>,
}

impl QosProfile {
    /// An all-default profile — applies nothing, matching legacy behaviour.
    pub const DEFAULT: Self = Self {
        history_size: None,
        subscriber_max_buffer_size: None,
        max_publishers: None,
        max_subscribers: None,
    };

    /// Overlay `over` onto `self`: any field set in `over` wins. Used to layer a
    /// per-topic override on top of the stream-wide defaults.
    #[must_use]
    pub fn overlay(self, over: QosProfile) -> Self {
        Self {
            history_size: over.history_size.or(self.history_size),
            subscriber_max_buffer_size: over
                .subscriber_max_buffer_size
                .or(self.subscriber_max_buffer_size),
            max_publishers: over.max_publishers.or(self.max_publishers),
            max_subscribers: over.max_subscribers.or(self.max_subscribers),
        }
    }

    /// Validate the profile against iceoryx2's service constraints, returning an
    /// **actionable** error (which field, what rule) so a bad `[qos]` TOML fails
    /// at config load — not deep inside `open_or_create()` with an opaque
    /// transport message. `topic` is the logical name, for the message.
    ///
    /// Rule (iceoryx2 0.6): every set count must be ≥ 1.
    ///
    /// Note: iceoryx2 also requires `subscriber_max_buffer_size ≥ history_size`,
    /// but **only in the non-overflowing setup**. We always pin safe overflow
    /// (see [`apply`](Self::apply)), so that constraint does not apply and we do
    /// NOT enforce it — doing so would wrongly reject configs iceoryx2 accepts.
    pub fn validate(&self, topic: &str) -> Result<(), ManaBusError> {
        let nonzero = |field: &str, v: Option<usize>| -> Result<(), ManaBusError> {
            if v == Some(0) {
                return Err(ManaBusError::InvalidQos {
                    topic: topic.to_string(),
                    reason: format!("{field} must be ≥ 1"),
                });
            }
            Ok(())
        };
        nonzero("history_size", self.history_size)?;
        nonzero("subscriber_max_buffer_size", self.subscriber_max_buffer_size)?;
        nonzero("max_publishers", self.max_publishers)?;
        nonzero("max_subscribers", self.max_subscribers)?;
        Ok(())
    }

    /// Apply the set fields to a publish-subscribe service builder, leaving the
    /// iceoryx2 default for any `None`. Generic over the payload type so it works
    /// for both `[u8]` slice services and typed services.
    ///
    /// Always pins **safe overflow** (drop-oldest, publisher never blocks): a
    /// slow consumer must never back-pressure the camera/inference in a realtime
    /// CV dataplane. This is the default in iceoryx2 today, but the north-star
    /// requires backpressure policy to be *explicit*, not inherited from a
    /// default that an upstream bump could flip. It is deliberately NOT an
    /// operator knob — a blocking publisher would be a correctness bug here.
    pub(crate) fn apply<P: core::fmt::Debug + ?Sized + ZeroCopySend>(
        &self,
        mut b: iceoryx2::service::builder::publish_subscribe::Builder<P, (), ipc::Service>,
    ) -> iceoryx2::service::builder::publish_subscribe::Builder<P, (), ipc::Service> {
        b = b.enable_safe_overflow(true);
        if let Some(v) = self.history_size {
            b = b.history_size(v);
        }
        if let Some(v) = self.subscriber_max_buffer_size {
            b = b.subscriber_max_buffer_size(v);
        }
        if let Some(v) = self.max_publishers {
            b = b.max_publishers(v);
        }
        if let Some(v) = self.max_subscribers {
            b = b.max_subscribers(v);
        }
        b
    }
}

// ── TOML config (serde) ──────────────────────────────────────
//
// Deserializable view of the `[qos]` launch section. Lives behind the `serde`
// feature so the core `QosProfile` mechanism stays serde-free; components that
// parse `[qos]` enable it. One parser shared by every component (DRY) instead of
// re-deriving the same struct in each config.rs.

/// The four tunable fields as `Option<usize>`, deserialized from a `[qos]` table
/// or a `[qos.topics.<Name>]` override. Maps 1:1 onto [`QosProfile`].
#[cfg(feature = "serde")]
#[derive(Debug, Clone, Copy, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QosFields {
    #[serde(default)]
    pub history_size: Option<usize>,
    #[serde(default)]
    pub subscriber_max_buffer_size: Option<usize>,
    #[serde(default)]
    pub max_publishers: Option<usize>,
    #[serde(default)]
    pub max_subscribers: Option<usize>,
}

#[cfg(feature = "serde")]
impl From<QosFields> for QosProfile {
    fn from(f: QosFields) -> Self {
        Self {
            history_size: f.history_size,
            subscriber_max_buffer_size: f.subscriber_max_buffer_size,
            max_publishers: f.max_publishers,
            max_subscribers: f.max_subscribers,
        }
    }
}

/// The `[qos]` launch section: stream-wide defaults (flattened) plus per-topic
/// overrides under `[qos.topics.<LogicalName>]`. Resolve a service's profile
/// with [`profile_for`](Self::profile_for) using the **logical** topic name
/// (e.g. `"Detection"`, `"Frame"` — not the prefixed service name).
///
/// ```toml
/// [qos]
/// history_size = 8
/// [qos.topics.Detection]
/// subscriber_max_buffer_size = 32
/// ```
#[cfg(feature = "serde")]
#[derive(Debug, Clone, Default, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QosConfig {
    #[serde(flatten)]
    defaults: QosFields,
    #[serde(default)]
    topics: std::collections::HashMap<String, QosFields>,
}

#[cfg(feature = "serde")]
impl QosConfig {
    /// Resolve the profile for a logical topic: stream-wide defaults overlaid
    /// with the per-topic override (override wins). Unknown topic → just the
    /// defaults; empty `[qos]` → [`QosProfile::DEFAULT`] (a no-op).
    pub fn profile_for(&self, logical_topic: &str) -> QosProfile {
        let base: QosProfile = self.defaults.into();
        match self.topics.get(logical_topic) {
            Some(over) => base.overlay((*over).into()),
            None => base,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_all_none() {
        let q = QosProfile::DEFAULT;
        assert_eq!(q, QosProfile::default());
        assert!(q.history_size.is_none());
        assert!(q.subscriber_max_buffer_size.is_none());
    }

    #[test]
    fn overlay_override_wins_else_base_kept() {
        let base = QosProfile {
            history_size: Some(8),
            subscriber_max_buffer_size: Some(16),
            max_publishers: Some(1),
            max_subscribers: Some(8),
        };
        let over = QosProfile {
            subscriber_max_buffer_size: Some(32),
            ..QosProfile::DEFAULT
        };
        let merged = base.overlay(over);
        // Overridden field wins.
        assert_eq!(merged.subscriber_max_buffer_size, Some(32));
        // Untouched fields fall back to base.
        assert_eq!(merged.history_size, Some(8));
        assert_eq!(merged.max_publishers, Some(1));
        assert_eq!(merged.max_subscribers, Some(8));
    }

    #[test]
    fn overlay_onto_default_is_override() {
        let over = QosProfile { history_size: Some(4), ..QosProfile::DEFAULT };
        let merged = QosProfile::DEFAULT.overlay(over);
        assert_eq!(merged.history_size, Some(4));
    }

    #[test]
    fn validate_default_ok() {
        assert!(QosProfile::DEFAULT.validate("Frame").is_ok());
    }

    #[test]
    fn validate_zero_rejected() {
        let q = QosProfile { history_size: Some(0), ..QosProfile::DEFAULT };
        let err = q.validate("Frame").unwrap_err();
        assert!(matches!(err, ManaBusError::InvalidQos { .. }));
        assert!(err.to_string().contains("history_size"));
    }

    #[test]
    fn validate_buffer_below_history_ok_under_overflow() {
        // We always pin safe overflow, so buffer < history is NOT an error
        // (iceoryx2 only forbids it in the non-overflow setup).
        let q = QosProfile {
            history_size: Some(16),
            subscriber_max_buffer_size: Some(4),
            ..QosProfile::DEFAULT
        };
        assert!(q.validate("Detection").is_ok());
    }

    #[test]
    fn drain_cap_tracks_configured_buffer() {
        use crate::subscriber::drain_cap_for;
        // Default profile → the floor.
        assert_eq!(drain_cap_for(&QosProfile::DEFAULT), 64);
        // Small buffer → still the floor.
        let small = QosProfile { subscriber_max_buffer_size: Some(8), ..QosProfile::DEFAULT };
        assert_eq!(drain_cap_for(&small), 64);
        // Deep buffer → exceeds the floor (buffer + slack), so receive_latest can
        // drain it fully instead of capping below it and false-warning.
        let deep = QosProfile { subscriber_max_buffer_size: Some(128), ..QosProfile::DEFAULT };
        assert_eq!(drain_cap_for(&deep), 128 + 16);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn config_parses_defaults_and_per_topic_overrides() {
        let toml_src = r#"
            history_size = 8
            subscriber_max_buffer_size = 16
            [topics.Detection]
            subscriber_max_buffer_size = 32
            [topics.Frame]
            subscriber_max_buffer_size = 4
        "#;
        let cfg: QosConfig = toml::from_str(toml_src).expect("parse [qos]");

        // A topic with no override gets the stream-wide defaults.
        let track = cfg.profile_for("Entity");
        assert_eq!(track.history_size, Some(8));
        assert_eq!(track.subscriber_max_buffer_size, Some(16));

        // An overridden topic: override wins, untouched defaults remain.
        let det = cfg.profile_for("Detection");
        assert_eq!(det.history_size, Some(8));
        assert_eq!(det.subscriber_max_buffer_size, Some(32));

        let frame = cfg.profile_for("Frame");
        assert_eq!(frame.subscriber_max_buffer_size, Some(4));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn empty_config_is_noop_default() {
        let cfg: QosConfig = toml::from_str("").expect("parse empty [qos]");
        assert_eq!(cfg.profile_for("Anything"), QosProfile::DEFAULT);
    }
}
