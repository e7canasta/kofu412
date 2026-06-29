//! Verify all example binaries compile, run, and exit cleanly.
//!
//! Each example is a living API specification. If a refactor breaks
//! an example, this test catches it before merge.

use std::process::Command;

fn run_example(name: &str) {
    let output = Command::new("cargo")
        .args(["run", "--example", name, "-p", "mana-signal"])
        .output()
        .expect("cargo run failed");
    assert!(
        output.status.success(),
        "example '{name}' exited with {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn tracking_example_runs() { run_example("tracking"); }

#[test]
fn filtering_example_runs() { run_example("filtering"); }

#[test]
fn fall_detection_example_runs() { run_example("fall_detection"); }

#[test]
fn zone_dwell_example_runs() { run_example("zone_dwell"); }

#[test]
fn contour_processing_example_runs() { run_example("contour_processing"); }

#[test]
fn source_to_decision_example_runs() { run_example("source_to_decision"); }
