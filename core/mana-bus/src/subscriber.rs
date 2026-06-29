// mana-bus/src/subscriber.rs — Typed subscriber over iceoryx2.
//
// # Service open convention
// Subscribers in mana-bus use `open_or_create()` because they are used by
// pipeline components that may start before their publishers in an ordered
// launch. Diagnostic-only tools (mana-node, mana-topic) bypass mana-bus and
// create their own subscribers with `open()` — they should fail fast when
// a service doesn't exist ("nothing to observe").

use crate::error::ManaBusError;
use crate::topic::Topic;
use iceoryx2::prelude::*;
use mana_types::SchemaVersioned;
use std::fmt::Debug;
use std::marker::PhantomData;

/// Floor for the keep-last drain cap: worst-case queue depth at 30 fps with a
/// ~2-second stall on the default (small) iceoryx2 buffer. The actual cap is
/// `max(this, configured subscriber_max_buffer_size + slack)` so that a deeper
/// operator-configured buffer (ADR-016) can be fully drained — otherwise
/// `receive_latest` would cap below the buffer, leave fresh samples queued, and
/// spuriously warn "publisher may be flooding". See [`drain_cap_for`].
const MIN_DRAIN_CAP: u32 = 64;

/// Headroom over the configured buffer so samples arriving *during* a drain
/// don't trip the cap on a correctly-sized buffer.
const DRAIN_SLACK: u32 = 16;

/// Derive the keep-last drain cap from a QoS profile: the larger of the floor
/// and the configured subscriber buffer plus slack.
pub(crate) fn drain_cap_for(qos: &crate::QosProfile) -> u32 {
    let buf = qos.subscriber_max_buffer_size.unwrap_or(0) as u32;
    MIN_DRAIN_CAP.max(buf.saturating_add(DRAIN_SLACK))
}

pub struct TypedSubscriber<T: Debug + ZeroCopySend + 'static> {
    inner: iceoryx2::port::subscriber::Subscriber<ipc::Service, T, ()>,
    /// Keep-last drain cap. TypedSubscriber uses the default QoS buffer, so this
    /// is the floor; the slice path derives it from the configured profile.
    drain_cap: u32,
    _phantom: PhantomData<T>,
}

impl<T: Debug + ZeroCopySend + 'static> TypedSubscriber<T> {
    pub fn new(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic: &Topic<T>,
    ) -> Result<Self, ManaBusError> {
        let name = ServiceName::new(topic.name())
            .map_err(|e| ManaBusError::InvalidServiceName(topic.name().to_string(), e.to_string()))?;

        let svc = node
            .service_builder(&name)
            .publish_subscribe::<T>()
            // Pin safe overflow (drop-oldest, non-blocking publisher) — see
            // QosProfile::apply. The slice path applies it via apply(); this typed
            // path builds the service directly, so set it here too for consistency.
            .enable_safe_overflow(true)
            .open_or_create()
            .map_err(|e| ManaBusError::ServiceOpen {
                name: topic.name().to_string(),
                reason: e.to_string(),
            })?;

        let inner = svc
            .subscriber_builder()
            .create()
            .map_err(|e| ManaBusError::SubscriberCreate(topic.name().to_string(), e.to_string()))?;

        Ok(Self { inner, drain_cap: drain_cap_for(&crate::QosProfile::DEFAULT), _phantom: PhantomData })
    }

    pub fn receive(&self) -> Result<Option<iceoryx2::sample::Sample<ipc::Service, T, ()>>, ManaBusError> {
        self.inner.receive().map_err(|e| ManaBusError::Receive(e.to_string()))
    }

    /// Drain the queue and return only the FRESHEST sample (ROS "keep-last" QoS),
    /// discarding any older queued samples. `Ok(None)` when empty.
    ///
    /// A bus error is returned ONCE (not retried in a spin), so a persistent
    /// fault cannot livelock the caller — the caller decides what to do per tick.
    /// This is the *mechanism*; choosing take-latest vs FIFO (`receive`) is the
    /// caller's policy.
    ///
    /// Bounded at [`Self::drain_cap`] iterations to prevent unbounded spin when a
    /// publisher floods the queue.
    pub fn receive_latest(
        &self,
    ) -> Result<Option<iceoryx2::sample::Sample<ipc::Service, T, ()>>, ManaBusError> {
        let mut latest = None;
        let mut drained = 0u32;
        loop {
            match self.inner.receive() {
                Ok(Some(s)) => {
                    latest = Some(s);
                    drained += 1;
                    if drained >= self.drain_cap {
                        tracing::warn!(
                            drained = self.drain_cap,
                            "receive_latest drain cap hit — publisher may be flooding the queue"
                        );
                        return Ok(latest);
                    }
                    std::thread::yield_now();
                }
                Ok(None) => return Ok(latest),
                Err(e) => return Err(ManaBusError::Receive(e.to_string())),
            }
        }
    }
}

/// Subscriber for raw byte slices (`[u8]`) — the receive side of the HeaderTail
/// transport, symmetric to [`crate::SlicePublisher`].
///
/// Declares the SAME `payload_align` as the publisher so the SHM payload is
/// guaranteed aligned for the `HeaderTail<H>` cast regardless of which process
/// creates the service first (ADR-006). The consumer parses the returned bytes
/// with `EntityBatch::new(sample.payload())`.
pub struct SliceSubscriber {
    inner: iceoryx2::port::subscriber::Subscriber<ipc::Service, [u8], ()>,
    /// Keep-last drain cap, derived from the QoS buffer at construction.
    drain_cap: u32,
}

impl SliceSubscriber {
    /// Create a subscriber for a typed `#[repr(C)]` wire format.
    ///
    /// Shortcut for `SliceSubscriber::new(node, topic_name, align_of::<T>()`).
    /// Use this as the default constructor for all typed services.
    pub fn for_type<T>(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
    ) -> Result<Self, ManaBusError> {
        Self::new(node, topic_name, std::mem::align_of::<T>())
    }

    /// Like [`for_type`](Self::for_type) but applies a declarative QoS profile
    /// (ADR-016) to the service. All participants of a topic must pass a
    /// compatible profile (iceoryx2 fixes QoS at creation).
    pub fn for_type_with_qos<T>(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
        qos: crate::QosProfile,
    ) -> Result<Self, ManaBusError> {
        Self::new_with_qos(node, topic_name, std::mem::align_of::<T>(), qos)
    }

    pub fn new(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
        payload_align: usize,
    ) -> Result<Self, ManaBusError> {
        Self::new_with_qos(node, topic_name, payload_align, crate::QosProfile::DEFAULT)
    }

    pub fn new_with_qos(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
        payload_align: usize,
        qos: crate::QosProfile,
    ) -> Result<Self, ManaBusError> {
        qos.validate(topic_name)?;
        let name = ServiceName::new(topic_name)
            .map_err(|e| ManaBusError::InvalidServiceName(topic_name.to_string(), e.to_string()))?;
        let alignment =
            Alignment::new(payload_align).ok_or(ManaBusError::InvalidAlignment(payload_align))?;

        let svc = qos
            .apply(node.service_builder(&name).publish_subscribe::<[u8]>())
            .payload_alignment(alignment)
            .open_or_create()
            .map_err(|e| ManaBusError::ServiceOpen {
                name: topic_name.to_string(),
                reason: e.to_string(),
            })?;

        let inner = svc
            .subscriber_builder()
            .create()
            .map_err(|e| ManaBusError::SubscriberCreate(topic_name.to_string(), e.to_string()))?;

        Ok(Self { inner, drain_cap: drain_cap_for(&qos) })
    }

    pub fn receive(
        &self,
    ) -> Result<Option<iceoryx2::sample::Sample<ipc::Service, [u8], ()>>, ManaBusError> {
        self.inner.receive().map_err(|e| ManaBusError::Receive(e.to_string()))
    }

    /// Drain to the FRESHEST slice sample (keep-last QoS); see
    /// [`TypedSubscriber::receive_latest`] for the rationale (no-livelock).
    ///
    /// Bounded at [`Self::drain_cap`] iterations (derived from the configured
    /// QoS buffer): if a publisher floods the queue beyond this, the drain aborts
    /// early with the freshest sample seen so far and warns. This prevents a
    /// runaway publisher from spinning the subscriber, while still draining a
    /// deep operator-configured buffer in full.
    pub fn receive_latest(
        &self,
    ) -> Result<Option<iceoryx2::sample::Sample<ipc::Service, [u8], ()>>, ManaBusError> {
        let mut latest = None;
        let mut drained = 0u32;
        loop {
            match self.inner.receive() {
                Ok(Some(s)) => {
                    latest = Some(s);
                    drained += 1;
                    if drained >= self.drain_cap {
                        tracing::warn!(
                            drained = self.drain_cap,
                            "receive_latest drain cap hit — publisher may be flooding the queue"
                        );
                        return Ok(latest);
                    }
                    std::thread::yield_now();
                }
                Ok(None) => return Ok(latest),
                Err(e) => return Err(ManaBusError::Receive(e.to_string())),
            }
        }
    }

    /// Drain to the freshest sample and validate bounds + alignment + schema
    /// in one call — centralizes the uapi invariant #3 (schema version check)
    /// so consumers do not each re-implement `receive_latest → try_from_bytes
    /// → schema_version` boilerplate.
    ///
    /// Returns `Ok(Some(validated))` when a sample passes all checks;
    /// `Ok(None)` when the queue is empty; `Err` for transport faults,
    /// misaligned/malformed payloads, or schema version mismatches.
    pub fn receive_latest_checked<T: SchemaVersioned>(
        &self,
    ) -> Result<Option<ValidatedSample<T>>, ManaBusError> {
        let sample = match self.receive_latest()? {
            Some(s) => s,
            None => return Ok(None),
        };
        Self::validate_sample::<T>(sample)
    }

    /// FIFO receive with bounds + alignment + schema validation. See
    /// [`receive_latest_checked`] for the validation contract.
    pub fn receive_checked<T: SchemaVersioned>(
        &self,
    ) -> Result<Option<ValidatedSample<T>>, ManaBusError> {
        let sample = match self.receive()? {
            Some(s) => s,
            None => return Ok(None),
        };
        Self::validate_sample::<T>(sample)
    }

    fn validate_sample<T: SchemaVersioned>(
        sample: iceoryx2::sample::Sample<ipc::Service, [u8], ()>,
    ) -> Result<Option<ValidatedSample<T>>, ManaBusError> {
        // Validate up front so a `ValidatedSample` is unconditionally sound.
        validate_wire::<T>(sample.payload())?;
        Ok(Some(ValidatedSample { sample, _phantom: PhantomData }))
    }
}

/// Validate a raw SHM payload as wire type `T`: bounds + alignment (via
/// [`bytemuck::try_from_bytes`]) and uapi invariant #3 (schema version).
///
/// This is the single source of truth for "is this POD wire sample valid".
/// [`SliceSubscriber`] uses it internally; out-of-bus diagnostic subscribers
/// that must use `open()` semantics (and therefore cannot go through
/// `SliceSubscriber`, which uses `open_or_create()`) — e.g. mana-pulse's
/// `collect_snapshots` — call it directly so the validation chain lives in
/// exactly one place.
pub fn validate_wire<T: SchemaVersioned>(payload: &[u8]) -> Result<&T, ManaBusError> {
    let typed: &T = bytemuck::try_from_bytes(payload)
        .map_err(|e| ManaBusError::PayloadCast(e.to_string()))?;
    if typed.schema_version() != T::CURRENT_SCHEMA_VERSION {
        return Err(ManaBusError::UnknownSchemaVersion(typed.schema_version()));
    }
    Ok(typed)
}

/// A sample whose payload has been validated: correct bounds, alignment
/// (via [`bytemuck::try_from_bytes`]), and schema version.
pub struct ValidatedSample<T: SchemaVersioned> {
    sample: iceoryx2::sample::Sample<ipc::Service, [u8], ()>,
    _phantom: PhantomData<T>,
}

impl<T: SchemaVersioned> ValidatedSample<T> {
    pub fn typed(&self) -> &T {
        bytemuck::try_from_bytes(self.sample.payload())
            .expect("ValidatedSample: bounds + alignment + schema were validated at construction")
    }

    pub fn payload(&self) -> &[u8] {
        self.sample.payload()
    }
}
