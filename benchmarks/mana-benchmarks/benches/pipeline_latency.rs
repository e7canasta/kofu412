//! Benchmark simulated pipeline end-to-end latency overhead.
//!
//! Measures the cost of mana-pulse counter/histogram operations
//! — the observability tax every pipeline component pays per frame.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use mana_pulse::{counter, histogram, CounterHandle, HistogramHandle};
use std::sync::Once;
use std::time::Duration;
use std::thread;

static INIT: Once = Once::new();

fn ensure_init() {
    INIT.call_once(|| {
        let _ = mana_pulse::init("bench", "bench/Pulse");
        // Give the publisher thread a moment to start (or fail gracefully).
        thread::sleep(Duration::from_millis(100));
    });
}

fn bench_counter_inc(c: &mut Criterion) {
    ensure_init();
    let ctr: CounterHandle = counter("bench.counter_inc");
    c.bench_function("pulse/counter_inc", |b| {
        b.iter(|| ctr.inc())
    });
}

fn bench_counter_add(c: &mut Criterion) {
    ensure_init();
    let ctr: CounterHandle = counter("bench.counter_add");
    c.bench_function("pulse/counter_add(1000)", |b| {
        b.iter(|| ctr.add(black_box(1000)))
    });
}

fn bench_histogram_observe(c: &mut Criterion) {
    ensure_init();
    let hist: HistogramHandle = histogram("bench.histogram_observe");
    c.bench_function("pulse/histogram_observe", |b| {
        b.iter(|| hist.observe(black_box(42)))
    });
}

fn bench_simulated_frame_overhead(c: &mut Criterion) {
    ensure_init();
    let c_frames: CounterHandle = counter("bench.frames_processed");
    let c_pub: CounterHandle = counter("bench.frames_published");
    let h_latency: HistogramHandle = histogram("bench.frame_latency_us");

    c.bench_function("pipeline/simulated_per_frame_overhead", |b| {
        b.iter(|| {
            c_frames.inc();
            c_pub.inc();
            h_latency.observe(black_box(15_000)); // 15ms typical inference
        })
    });
}

criterion_group!(benches, bench_counter_inc, bench_counter_add, bench_histogram_observe, bench_simulated_frame_overhead);
criterion_main!(benches);
