// mana-launch/src/blackbox.rs — system flight recorder.
// ======================================================
// A durable, append-only log of *system lifecycle events* — the supervisor's
// black box. `mana-bag` records the *bus data* (frames, entities); this records
// what the supervisor did and why: process spawns, restarts, the graduated
// watchdog transitions (Warning → Unhealthy → Isolated → Dead), and shutdown.
//
// Format: one JSON object per line (JSONL), appended immediately on each event
// so the record survives a supervisor crash. Each line carries `ts_ns`,
// `stream`, `event`, `process`, plus event-specific fields.
//
// Durability over cleverness: a single `write_all` per line under `O_APPEND`
// is atomic on Linux for sub-`PIPE_BUF` writes, so the per-stream supervisors
// (separate tasks sharing one path) interleave safely without locking. A size
// cap bounds disk use; past the cap the recorder stops (the operator rotates
// the file externally) rather than racing to rotate across writers.

use std::fs::OpenOptions;
use std::io::Write;

use serde_json::{json, Map, Value};

/// Append-only JSONL flight recorder. Opened once per supervisor (per stream).
pub struct BlackBox {
    path: String,
    stream: String,
    file: std::fs::File,
    written: u64,
    max_bytes: u64,
    capped_logged: bool,
}

impl BlackBox {
    /// Open (or create) the blackbox at `path` in append mode. `stream` labels
    /// every event so a shared file stays attributable per stream. `max_bytes`
    /// of `0` means unbounded.
    pub fn open(path: &str, stream: &str, max_bytes: u64) -> anyhow::Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        let written = file.metadata().map(|m| m.len()).unwrap_or(0);
        Ok(Self {
            path: path.to_string(),
            stream: stream.to_string(),
            file,
            written,
            max_bytes,
            capped_logged: false,
        })
    }

    /// Append one lifecycle event. `detail` should be a JSON object; its fields
    /// are merged into the line alongside the standard envelope. Never panics
    /// or propagates — forensics must not take down the supervisor.
    pub fn record(&mut self, event: &str, process: &str, detail: Value) {
        if self.max_bytes > 0 && self.written >= self.max_bytes {
            if !self.capped_logged {
                tracing::warn!(
                    path = %self.path,
                    max_bytes = self.max_bytes,
                    "blackbox size cap reached — no more events recorded (rotate the file externally)"
                );
                self.capped_logged = true;
            }
            return;
        }

        let ts_ns = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| i64::try_from(d.as_nanos()).unwrap_or(i64::MAX))
            .unwrap_or(0);

        let mut obj = Map::new();
        obj.insert("ts_ns".to_string(), json!(ts_ns));
        obj.insert("stream".to_string(), json!(self.stream));
        obj.insert("event".to_string(), json!(event));
        obj.insert("process".to_string(), json!(process));
        if let Value::Object(fields) = detail {
            for (k, v) in fields {
                obj.insert(k, v);
            }
        }

        let mut line = match serde_json::to_string(&Value::Object(obj)) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, "blackbox serialize failed");
                return;
            }
        };
        line.push('\n');

        match self.file.write_all(line.as_bytes()) {
            Ok(()) => self.written += line.len() as u64,
            Err(e) => tracing::warn!(error = %e, path = %self.path, "blackbox write failed"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_path(tag: &str) -> String {
        let mut p = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        p.push(format!("mana-blackbox-{tag}-{nanos}.jsonl"));
        p.to_string_lossy().into_owned()
    }

    #[test]
    fn records_jsonl_with_envelope_and_detail() {
        let path = tmp_path("rec");
        {
            let mut bb = BlackBox::open(&path, "mana-bed1", 0).unwrap();
            bb.record("isolated", "mana-track", json!({ "not_ready_count": 10 }));
            bb.record("spawn", "mana-ingest", json!({ "pid": 4242 }));
        }
        let contents = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 2);

        let first: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(first["event"], "isolated");
        assert_eq!(first["process"], "mana-track");
        assert_eq!(first["stream"], "mana-bed1");
        assert_eq!(first["not_ready_count"], 10);
        assert!(first["ts_ns"].as_i64().unwrap() > 0);

        let second: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(second["event"], "spawn");
        assert_eq!(second["pid"], 4242);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn stops_recording_past_size_cap() {
        let path = tmp_path("cap");
        {
            // Tiny cap: the first line already pushes `written` past it, so the
            // second record is dropped.
            let mut bb = BlackBox::open(&path, "s", 10).unwrap();
            bb.record("a", "p", json!({}));
            bb.record("b", "p", json!({}));
        }
        let contents = std::fs::read_to_string(&path).unwrap();
        assert_eq!(contents.lines().count(), 1, "cap must stop further records");
        let _ = std::fs::remove_file(&path);
    }
}
