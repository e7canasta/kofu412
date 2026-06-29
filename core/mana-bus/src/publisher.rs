// mana-bus/src/publisher.rs — Typed publisher over iceoryx2.

use crate::error::ManaBusError;
use crate::topic::Topic;
use iceoryx2::prelude::*;
use std::fmt::Debug;
use std::marker::PhantomData;

pub struct TypedPublisher<T: Debug + ZeroCopySend + 'static> {
    inner: iceoryx2::port::publisher::Publisher<ipc::Service, T, ()>,
    _phantom: PhantomData<T>,
}

impl<T: Debug + ZeroCopySend + Default + 'static> TypedPublisher<T> {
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
            // QosProfile::apply for the rationale.
            .enable_safe_overflow(true)
            .open_or_create()
            .map_err(|e| ManaBusError::ServiceOpen {
                name: topic.name().to_string(),
                reason: e.to_string(),
            })?;

        let inner = svc
            .publisher_builder()
            .create()
            .map_err(|e| ManaBusError::PublisherCreate(topic.name().to_string(), e.to_string()))?;

        Ok(Self { inner, _phantom: PhantomData })
    }

    pub fn loan(&self) -> Result<iceoryx2::sample_mut::SampleMut<ipc::Service, T, ()>, ManaBusError> {
        self.inner.loan().map_err(|e| ManaBusError::Loan(e.to_string()))
    }
}

/// Publisher for raw byte slices (`[u8]`) — used for HeaderTail transport.
pub struct SlicePublisher {
    inner: iceoryx2::port::publisher::Publisher<ipc::Service, [u8], ()>,
}

impl SlicePublisher {
    /// Create a publisher that sends a typed value plus a variable-length tail.
    ///
    /// Shortcut for `SlicePublisher::new(node, topic, align_of::<T>(), Some(size_of::<T>() + tail_bytes))`.
    /// `tail_bytes` is the maximum additional payload beyond the fixed header
    /// (e.g. frame pixels, entity masks). Use this as the default constructor
    /// for all typed `#[repr(C)]` services.
    pub fn for_type<T>(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
        tail_bytes: usize,
    ) -> Result<Self, ManaBusError> {
        Self::new(
            node,
            topic_name,
            std::mem::align_of::<T>(),
            Some(std::mem::size_of::<T>() + tail_bytes),
        )
    }

    /// Like [`for_type`](Self::for_type) but applies a declarative QoS profile
    /// (ADR-016). All participants of a topic must pass a compatible profile.
    pub fn for_type_with_qos<T>(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
        tail_bytes: usize,
        qos: crate::QosProfile,
    ) -> Result<Self, ManaBusError> {
        Self::new_with_qos(
            node,
            topic_name,
            std::mem::align_of::<T>(),
            Some(std::mem::size_of::<T>() + tail_bytes),
            qos,
        )
    }

    /// `max_slice_len` is an optional hint for the SHM chunk size. Pass
    /// `None` to use the default (smallest); pass `Some(n)` to pre-allocate
    /// for the known worst-case payload. This avoids a run-time grow
    /// operation on the first large loan.
    pub fn new(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
        payload_align: usize,
        max_slice_len: Option<usize>,
    ) -> Result<Self, ManaBusError> {
        Self::new_with_qos(node, topic_name, payload_align, max_slice_len, crate::QosProfile::DEFAULT)
    }

    /// Like [`new`](Self::new) but applies a declarative QoS profile (ADR-016) to
    /// the service. All participants of a topic must pass a compatible profile
    /// (iceoryx2 fixes QoS at creation).
    pub fn new_with_qos(
        node: &iceoryx2::node::Node<ipc::Service>,
        topic_name: &str,
        payload_align: usize,
        max_slice_len: Option<usize>,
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

        let mut builder = svc.publisher_builder();
        if let Some(len) = max_slice_len {
            builder = builder.initial_max_slice_len(len);
        }
        let inner = builder
            .create()
            .map_err(|e| ManaBusError::PublisherCreate(topic_name.to_string(), e.to_string()))?;

        Ok(Self { inner })
    }

    pub fn loan_slice(
        &self,
        len: usize,
    ) -> Result<iceoryx2::sample_mut::SampleMut<ipc::Service, [u8], ()>, ManaBusError> {
        self.inner.loan_slice(len).map_err(|e| ManaBusError::Loan(e.to_string()))
    }
}
