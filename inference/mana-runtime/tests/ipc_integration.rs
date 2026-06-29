// mana-runtime/tests/ipc_integration.rs — IPC integration smoke test.
// =====================================================================
// Exercises iceoryx2 publisher + subscriber lifecycle.
//
// Run: cargo test -p mana-runtime --test ipc_integration -- --nocapture
// Requires a running iceoryx2 RouDi daemon.
#![forbid(unsafe_code)]

use iceoryx2::prelude::*;

#[test]
#[ignore = "requires an iceoryx2 shared-memory/RouDi runtime; run with `--ignored`"]
fn ipc_smoke_subscribe_loan_send() {
    let node = NodeBuilder::new().create::<ipc::Service>().expect("create node");

    let svc_name = ServiceName::new("test/IpcSmoke").expect("service name");
    let svc = node
        .service_builder(&svc_name)
        .publish_subscribe::<u64>()
        .open_or_create()
        .expect("open service");

    let publisher = svc.publisher_builder().create().expect("create publisher");
    let subscriber = svc.subscriber_builder().create().expect("create subscriber");

    // Publish a value
    let mut sample = publisher.loan().expect("loan");
    *sample.payload_mut() = 42;
    sample.send().expect("send");

    // Receive it
    let received = subscriber.receive().expect("receive").expect("some sample");
    assert_eq!(*received.payload(), 42, "roundtrip value");
}

#[test]
#[ignore = "requires an iceoryx2 shared-memory/RouDi runtime; run with `--ignored`"]
fn ipc_byte_slice_loan_send() {
    let node = NodeBuilder::new().create::<ipc::Service>().expect("create node");

    let svc_name = ServiceName::new("test/IpcByteSlice").expect("service name");
    let svc = node
        .service_builder(&svc_name)
        .publish_subscribe::<[u8]>()
        .open_or_create()
        .expect("open service");

    // `[u8]` slice publishers must declare the largest slice they will loan.
    let publisher = svc
        .publisher_builder()
        .initial_max_slice_len(64)
        .create()
        .expect("create publisher");
    let subscriber = svc.subscriber_builder().create().expect("create subscriber");

    let data: Vec<u8> = vec![1, 2, 3, 4, 5];
    let mut sample = publisher.loan_slice(data.len()).expect("loan slice");
    sample.payload_mut().copy_from_slice(&data);
    sample.send().expect("send");

    let received = subscriber.receive().expect("receive").expect("some sample");
    assert_eq!(received.payload(), data.as_slice(), "roundtrip byte slice");
}
