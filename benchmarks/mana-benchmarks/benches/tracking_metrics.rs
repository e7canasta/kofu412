//! Benchmark MOTA and IDF1 metric computation throughput.
//!
//! These are the core tracking evaluation functions from mana-track::eval.
//! Regressions here mean every tracking validation test gets slower.

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use mana_track::eval::{mota, idf1};

fn bench_mota(c: &mut Criterion) {
    c.bench_function("mota/100_gt_perfect", |b| {
        b.iter(|| mota(black_box(100), black_box(0), black_box(0), black_box(0)))
    });
    c.bench_function("mota/1000_gt_noisy", |b| {
        b.iter(|| mota(black_box(1000), black_box(50), black_box(30), black_box(5)))
    });
    c.bench_function("mota/10000_gt_worst", |b| {
        b.iter(|| mota(black_box(10000), black_box(500), black_box(300), black_box(50)))
    });
}

fn bench_idf1(c: &mut Criterion) {
    c.bench_function("idf1/100_perfect", |b| {
        b.iter(|| idf1(black_box(100), black_box(0), black_box(0)))
    });
    c.bench_function("idf1/1000_balanced", |b| {
        b.iter(|| idf1(black_box(800), black_box(200), black_box(200)))
    });
    c.bench_function("idf1/10000_noisy", |b| {
        b.iter(|| idf1(black_box(8000), black_box(2000), black_box(2000)))
    });
}

fn bench_combined(c: &mut Criterion) {
    c.bench_function("tracking/combined_metrics", |b| {
        b.iter(|| {
            let m = mota(black_box(1000), black_box(50), black_box(30), black_box(5));
            let i = idf1(black_box(800), black_box(200), black_box(200));
            black_box((m, i))
        })
    });
}

criterion_group!(benches, bench_mota, bench_idf1, bench_combined);
criterion_main!(benches);
