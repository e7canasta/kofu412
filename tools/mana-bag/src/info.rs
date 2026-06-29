// mana-bag/src/info.rs — Recording metadata inspector.
// ======================================================
// Reads a recording directory and prints: frame count,
// resolution, duration, file sizes, topic list.

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

#[derive(Parser)]
pub struct Args {
    /// Path to a recording directory (created by `mana-bag record`).
    pub path: PathBuf,
}

pub fn run(args: Args) -> Result<()> {
    let path = &args.path;

    if !path.is_dir() {
        anyhow::bail!("'{}' is not a directory or does not exist", path.display());
    }

    println!("Recording: {}", path.display());
    println!("{:-<60}", "");

    let bag_info_path = path.join("bag_info.json");
    if bag_info_path.exists() {
        if let Ok(contents) = std::fs::read_to_string(&bag_info_path) {
            if let Ok(info) = serde_json::from_str::<serde_json::Value>(&contents) {
                if let Some(ver) = info.get("mana_version").and_then(|v| v.as_str()) {
                    println!("Mana version: {}", ver);
                }
                if let Some(ts) = info.get("created").and_then(|v| v.as_str()) {
                    println!("Created:      {}", ts);
                }
                if let Some(topics) = info.get("topics").and_then(|t| t.as_object()) {
                    println!("\nSchema:");
                    for (name, meta) in topics {
                        let wire = meta.get("wire_type").and_then(|v| v.as_str()).unwrap_or("?");
                        let ser = meta.get("serialization").and_then(|v| v.as_str()).unwrap_or("?");
                        println!("  {:<14} {}  ({})", format!("{name}:"), wire, ser);
                    }
                }
            }
        }
        println!("\n{:-<60}", "");
    } else {
        println!("Schema: unknown (legacy recording — no bag_info.json)");
        println!("{:-<60}", "");
    }

    let frame_dir = path.join("Frame");
    let entity_dir = path.join("Entity");
    let scene_dir = path.join("SceneEvent");
    let events_file = scene_dir.join("events.jsonl");

    if frame_dir.is_dir() {
        let mut raw_files: Vec<PathBuf> = std::fs::read_dir(&frame_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|ext| ext == "raw"))
            .collect();
        raw_files.sort();

        let count = raw_files.len();
        let total_bytes: u64 = raw_files.iter()
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum();

        let (width, height) = if let Some(first_raw) = raw_files.first() {
            let jpg_path = first_raw.with_extension("jpg");
            if jpg_path.exists() {
                match image::open(&jpg_path) {
                    Ok(img) => (img.width(), img.height()),
                    Err(e) => {
                        eprintln!("warning: cannot decode JPEG metadata: {e}");
                        (0, 0)
                    }
                }
            } else {
                eprintln!("warning: no JPEG found for frame_00000 — cannot determine resolution");
                (0, 0)
            }
        } else {
            (0, 0)
        };

        if count > 0 {
            println!("Topic: Frame");
            println!("  Frames:       {}", count);
            if width > 0 && height > 0 {
                println!("  Resolution:   {}x{}", width, height);
            } else {
                println!("  Resolution:   unknown (no JPEG metadata)");
            }
            println!("  Total size:   {} ({:.2} MB)", format_bytes(total_bytes), total_bytes as f64 / 1_048_576.0);
        } else {
            println!("Topic: Frame — (empty)");
        }
    } else {
        println!("Topic: Frame — (not present)");
    }

    if entity_dir.is_dir() {
        let json_count = std::fs::read_dir(&entity_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "json"))
            .count();
        println!("\nTopic: Entity");
        println!("  Entities:     {} files", json_count);
    }

    if events_file.exists() {
        let event_lines = std::fs::read_to_string(&events_file)?
            .lines()
            .filter(|l| !l.trim().is_empty())
            .count();
        println!("\nTopic: SceneEvent");
        println!("  Events:       {}", event_lines);
    }

    Ok(())
}

fn format_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{} B", bytes)
    } else if bytes < 1_048_576 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else if bytes < 1_073_741_824 {
        format!("{:.1} MB", bytes as f64 / 1_048_576.0)
    } else {
        format!("{:.2} GB", bytes as f64 / 1_073_741_824.0)
    }
}
