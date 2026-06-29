// mana-bus/src/error.rs — Uniform error type

use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ManaBusError {
    #[error("invalid service name '{0}': {1}")]
    InvalidServiceName(String, String),

    #[error("service '{name}' open_or_create failed: {reason}")]
    ServiceOpen { name: String, reason: String },

    #[error("publisher create failed for '{0}': {1}")]
    PublisherCreate(String, String),

    #[error("subscriber create failed for '{0}': {1}")]
    SubscriberCreate(String, String),

    #[error("loan failed: {0}")]
    Loan(String),

    #[error("send failed: {0}")]
    Send(String),

    #[error("receive failed: {0}")]
    Receive(String),

    #[error("slice too short for header: {needed} bytes needed, {got} available")]
    SliceTooShort { needed: usize, got: usize },

    #[error("payload header misaligned: needs {needed}-byte alignment (publisher must over-align the slice)")]
    PayloadMisaligned { needed: usize },

    #[error("invalid payload alignment {0} (must be a power of two)")]
    InvalidAlignment(usize),

    #[error("mask access invalid: offset={offset} num_counts={num_counts} tail_len={tail_len}")]
    MaskAccessInvalid { offset: u32, num_counts: u32, tail_len: usize },

    #[error("incompatible wire schema version {0} — a producer/consumer is a stale \
             binary; rebuild all components and relaunch (mana-launch --force-clean)")]
    UnknownSchemaVersion(u32),

    #[error("payload cast failed: {0}")]
    PayloadCast(String),

    #[error("invalid QoS for topic '{topic}': {reason}")]
    InvalidQos { topic: String, reason: String },
}

impl ManaBusError {
    /// Stable numeric error code suitable for monitoring dashboards and
    /// grepping in structured logs. Codes are NOT ordinal-based — they are
    /// explicitly assigned and MUST NOT change between releases.
    pub fn code(&self) -> u32 {
        match self {
            Self::InvalidServiceName(..)     => 0x0001,
            Self::ServiceOpen { .. }         => 0x0002,
            Self::PublisherCreate(..)        => 0x0003,
            Self::SubscriberCreate(..)       => 0x0004,
            Self::Loan(..)                   => 0x0005,
            Self::Send(..)                   => 0x0006,
            Self::Receive(..)                => 0x0007,
            Self::SliceTooShort { .. }       => 0x0008,
            Self::PayloadMisaligned { .. }   => 0x0009,
            Self::InvalidAlignment(..)       => 0x000A,
            Self::MaskAccessInvalid { .. }   => 0x000B,
            Self::UnknownSchemaVersion(..)   => 0x000C,
            Self::PayloadCast(..)            => 0x000D,
            Self::InvalidQos { .. }          => 0x000E,
        }
    }
}
