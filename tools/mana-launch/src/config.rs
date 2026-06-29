// mana-launch/src/config.rs — Generic launch file deserialization
use serde::Deserialize;
use std::collections::HashMap;

/// Generic pipeline configuration.
///
/// Supports composability via `[[group]]` (named component groups)
/// and `[[include]]` (merge external TOML files). Groups are flattened
/// into the top-level `components` map at load time.
///
/// # Single-stream (backward-compatible)
/// ```toml
/// [stream]
/// id = "demo"
/// [bus]
/// backend = "iceoryx2"
/// service_prefix = "mana"
/// [components.replay]
/// binary = "mana-bag"
/// ```
///
/// # Multi-stream
/// ```toml
/// [bus]
/// backend = "iceoryx2"
/// service_prefix = "mana"
/// [[streams]]
/// id = "camera-1"
/// [streams.components.ingest]
/// binary = "mana-ingest"
/// [[streams]]
/// id = "camera-2"
/// bus_prefix = "mana-bed2"  # overrides global bus.service_prefix
/// [streams.components.ingest]
/// binary = "mana-ingest"
/// ```
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaunchConfig {
    #[serde(default)]
    pub stream: Option<StreamInfo>,
    #[serde(default)]
    pub bus: Option<BusConfig>,
    #[serde(default)]
    pub lifecycle: LifecycleConfig,
    #[serde(default)]
    pub components: HashMap<String, ComponentSpec>,
    #[serde(default)]
    pub groups: Vec<Group>,
    #[serde(default)]
    pub includes: Vec<Include>,
    /// Multi-stream: array of independent stream configurations.
    /// When present, each stream launches its own set of components
    /// with its own bus prefix (defaults to global `bus.service_prefix`).
    #[serde(default)]
    pub streams: Vec<StreamSpec>,
}

/// A single stream specification within a multi-stream launch config.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamSpec {
    pub id: String,
    #[serde(default)]
    pub description: String,
    /// Override the global `bus.service_prefix` for this stream.
    /// If absent, uses the global bus prefix.
    #[serde(default)]
    pub bus_prefix: Option<String>,
    /// Override the global `[lifecycle]` for this stream.
    #[serde(default)]
    pub lifecycle: Option<LifecycleConfig>,
    #[serde(default)]
    pub components: HashMap<String, ComponentSpec>,
    #[serde(default)]
    pub groups: Vec<Group>,
    #[serde(default)]
    pub includes: Vec<Include>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamInfo {
    pub id: String,
    #[serde(default)]
    pub description: String,
}

/// A resolved stream with all defaults applied (from global config).
/// One per stream — ready to build a Pipeline.
#[derive(Debug, Clone)]
pub struct NormalizedStream {
    pub id: String,
    /// Used by dry-run display; stored for forward-compat.
    #[allow(dead_code)]
    pub description: String,
    pub bus_prefix: String,
    pub lifecycle: LifecycleConfig,
    pub components: HashMap<String, ComponentSpec>,
    /// Enabled groups (pending multi-stream group flattening).
    #[allow(dead_code)]
    pub groups: Vec<Group>,
    /// Enabled includes (pending multi-stream include resolution).
    #[allow(dead_code)]
    pub includes: Vec<Include>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BusConfig {
    /// Backend identifier (e.g. "iceoryx2") — used for validation and display.
    #[allow(dead_code)]
    pub backend: String,
    pub service_prefix: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComponentSpec {
    pub binary: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub use_config: bool,
    #[serde(default)]
    pub order: u32,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<toml::Value>,
    /// Top-level TOML section where params are placed in the generated
    /// per-component config file. Supervisor merges [stream] + [bus] +
    /// params at this key. If absent but use_config is true, only [stream]
    /// and [bus] are included.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub section: Option<String>,
    /// Explicit source_id for pulse heartbeat matching.
    /// If set, overrides the derived heuristic (binary + --task arg).
    /// Must match the first argument to `mana_pulse::init()` in the child.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_id: Option<String>,
}

/// A named group of components. Flattened into the top-level `components`
/// map with names prefixed as `{group_name}/{component_name}`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub name: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub components: HashMap<String, ComponentSpec>,
}

/// Reference to an external launch file. The referenced file's `[components]`
/// and `[[group]]` tables are merged into the current config.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Include {
    pub path: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifecycleConfig {
    #[serde(default = "default_true")]
    pub auto_restart: bool,
    #[serde(default = "default_5")]
    pub max_restarts: u32,
    #[serde(default = "default_30")]
    pub restart_window_secs: u32,
    /// Total shutdown grace period in seconds. The supervisor divides this
    /// evenly across all processes (at least 1s each). With N processes, the
    /// total shutdown time is at most N × max(1s, graceful_timeout / N).
    ///
    /// After the per-process timeout, a stuck child receives SIGKILL plus a
    /// 5s D-state escape hatch. Default: 3s.
    #[serde(default = "default_3")]
    pub graceful_timeout_secs: u32,
    /// Max seconds to wait for a child's first stdout line before
    /// assuming it is alive (readiness signal, replaces hardcoded 500ms sleep).
    #[serde(default = "default_ready_timeout")]
    pub ready_timeout_secs: u32,
    /// Seconds without a pulse heartbeat before a node is considered stale.
    #[serde(default = "default_10")]
    pub heartbeat_timeout_secs: u32,
    /// Consecutive stale checks before declaring a node dead and restarting it.
    #[serde(default = "default_3")]
    pub heartbeat_dead_threshold: u32,
    /// Consecutive not-ready checks before emitting a warning (graduated watchdog).
    /// Component is alive (pulse ticking) but reporting ready=false.
    #[serde(default = "default_2")]
    pub heartbeat_warning_threshold: u32,
    /// Consecutive not-ready checks before marking a node unhealthy.
    /// Operator should investigate.
    #[serde(default = "default_5")]
    pub heartbeat_unhealthy_threshold: u32,
    /// Consecutive not-ready checks before sending SIGTERM (graceful shutdown
    /// attempt). If the component still doesn't exit, the dead threshold
    /// eventually sends SIGKILL.
    #[serde(default = "default_10")]
    pub heartbeat_isolated_threshold: u32,
    /// If true, the child process aborts at spawn if `PR_SET_PDEATHSIG` fails
    /// (e.g. blocked by seccomp). If false, PDEATHSIG is best-effort.
    #[serde(default)]
    pub pdeathsig_required: bool,
    /// Optional path to a system flight-recorder (BlackBox). When set, the
    /// supervisor appends lifecycle events (spawn, restart, watchdog
    /// transitions Warning→Unhealthy→Isolated→Dead, shutdown) as JSON Lines
    /// for clinical post-mortem. Distinct from `mana-bag`, which records *bus
    /// data* — this records *system events*. Default: disabled.
    #[serde(default)]
    pub blackbox_path: Option<String>,
    /// Max bytes the blackbox may grow before it stops recording (the
    /// operator rotates it externally, e.g. logrotate). `0` = unbounded.
    /// Default 16 MiB.
    #[serde(default = "default_blackbox_max")]
    pub blackbox_max_bytes: u64,
}

fn default_true() -> bool { true }
fn default_2() -> u32 { 2 }
fn default_3() -> u32 { 3 }
fn default_5() -> u32 { 5 }
fn default_10() -> u32 { 10 }
fn default_30() -> u32 { 30 }
fn default_ready_timeout() -> u32 { 5 }
fn default_blackbox_max() -> u64 { 16 * 1024 * 1024 }

impl Default for LifecycleConfig {
    fn default() -> Self {
        Self {
            auto_restart: true,
            max_restarts: 5,
            restart_window_secs: 30,
            graceful_timeout_secs: 3,
            ready_timeout_secs: 5,
            heartbeat_timeout_secs: 10,
            heartbeat_dead_threshold: 3,
            heartbeat_warning_threshold: 2,
            heartbeat_isolated_threshold: 10,
            heartbeat_unhealthy_threshold: 5,
            pdeathsig_required: false,
            blackbox_path: None,
            blackbox_max_bytes: 16 * 1024 * 1024,
        }
    }
}

impl LaunchConfig {
    pub fn from_file(path: &str) -> anyhow::Result<Self> {
        let mut cfg: Self = toml::from_str(&std::fs::read_to_string(path)?)?;
        cfg.flatten(path)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Ensure either single-stream or multi-stream format is used, not both.
    fn validate(&self) -> anyhow::Result<()> {
        if !self.streams.is_empty() {
            // Multi-stream: global stream/bus/components are ignored.
            if self.stream.is_some() {
                anyhow::bail!("cannot use both [stream] and [[streams]] — pick one format");
            }
            if !self.components.is_empty() {
                anyhow::bail!("cannot use top-level [components] with [[streams]] — put components inside each [[streams]] entry");
            }
            if self.bus.is_none() {
                anyhow::bail!("multi-stream config requires a global [bus] section (individual streams can override bus_prefix)");
            }
        } else if self.stream.is_none() {
            anyhow::bail!("config must have either [stream] (single) or [[streams]] (multi-stream)");
        } else if self.bus.is_none() {
            anyhow::bail!("single-stream config requires a [bus] section");
        }
        Ok(())
    }

    /// Return the global bus service prefix.
    pub fn service_prefix(&self) -> &str {
        self.bus.as_ref().map(|b| b.service_prefix.as_str()).unwrap_or("mana")
    }

    /// Produce normalized stream configs: one per stream.
    /// For single-stream, wraps the legacy fields. For multi-stream, uses each entry.
    pub fn normalized_streams(&self) -> Vec<NormalizedStream> {
        if !self.streams.is_empty() {
            self.streams.iter().map(|s| {
                let prefix = s.bus_prefix.clone().unwrap_or_else(|| self.service_prefix().to_string());
                NormalizedStream {
                    id: s.id.clone(),
                    description: s.description.clone(),
                    bus_prefix: prefix,
                    lifecycle: s.lifecycle.clone().unwrap_or_else(|| self.lifecycle.clone()),
                    components: s.components.clone(),
                    groups: s.groups.clone(),
                    includes: s.includes.clone(),
                }
            }).collect()
        } else {
            let stream = self.stream.as_ref().expect("validated: stream is Some");
            vec![NormalizedStream {
                id: stream.id.clone(),
                description: stream.description.clone(),
                bus_prefix: self.service_prefix().to_string(),
                lifecycle: self.lifecycle.clone(),
                components: self.components.clone(),
                groups: self.groups.clone(),
                includes: self.includes.clone(),
            }]
        }
    }

    /// Flatten `[[group]]` entries into `components` and merge `[[include]]` configs.
    /// Groups produce keys like `"group_name/component_name"` to avoid collisions.
    fn flatten(&mut self, config_path: &str) -> anyhow::Result<()> {
        // Process includes first so they form the base layer
        for inc in std::mem::take(&mut self.includes) {
            if !inc.enabled {
                continue;
            }
            let include_path = resolve_include_path(config_path, &inc.path)?;
            let included: LaunchConfig = toml::from_str(&std::fs::read_to_string(&include_path)?)?;
            // Merge components (included file cannot override existing keys)
            for (name, spec) in included.components {
                self.components.entry(name).or_insert(spec);
            }
            // Merge groups (these will be flattened recursively below)
            self.groups.extend(included.groups);
            // Recursively flatten any nested includes in the included file
            for inc2 in included.includes {
                self.includes.push(inc2);
            }
        }

        // Flatten groups into top-level components
        for group in std::mem::take(&mut self.groups) {
            if !group.enabled {
                continue;
            }
            for (comp_name, spec) in group.components {
                let key = format!("{}/{}", group.name, comp_name);
                if self.components.contains_key(&key) {
                    anyhow::bail!(
                        "component '{}' from group '{}' conflicts with existing key",
                        comp_name, group.name
                    );
                }
                self.components.insert(key, spec);
            }
        }

        Ok(())
    }
}

/// Resolve an include path relative to the config file's directory.
pub(crate) fn resolve_include_path(config_path: &str, include_path: &str) -> anyhow::Result<String> {
    if include_path.starts_with('/') {
        return Ok(include_path.into());
    }
    let dir = std::path::Path::new(config_path)
        .parent()
        .unwrap_or(std::path::Path::new("."));
    Ok(dir.join(include_path).to_string_lossy().into_owned())
}

/// Insert `value` at a dotted path like `["models", "detect"]` inside `root`.
pub(crate) fn set_nested(root: &mut toml::Table, path: &[&str], value: toml::Value) -> anyhow::Result<()> {
    if path.is_empty() {
        return Ok(());
    }
    if path.len() == 1 {
        root.insert(path[0].to_string(), value);
        return Ok(());
    }
    let child = root
        .entry(path[0].to_string())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let child_table = child
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("config path conflict at '{}' — not a table", path[0]))?;
    set_nested(child_table, &path[1..], value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_demo_minimal() {
        let root = env!("CARGO_MANIFEST_DIR");
        let path = format!("{root}/../../../dist/share/mana/launch/demo_minimal.toml");
        let cfg = LaunchConfig::from_file(&path);
        let c = match cfg {
            Ok(c) => c,
            Err(e) => panic!("failed to parse demo_minimal.toml: {e}"),
        };
        let stream = c.stream.as_ref().expect("single-stream config should have [stream]");
        assert_eq!(stream.id, "demo");
        assert!(c.components.contains_key("replay"));
        let replay = &c.components["replay"];
        assert_eq!(replay.binary, "mana-bag");
        assert!(replay.enabled);
    }

    #[test]
    fn parse_multi_stream() {
        let root = env!("CARGO_MANIFEST_DIR");
        let path = format!("{root}/../../../dist/share/mana/launch/multi_stream.toml");
        let cfg = LaunchConfig::from_file(&path);
        let c = match cfg {
            Ok(c) => c,
            Err(e) => panic!("failed to parse multi_stream.toml: {e}"),
        };
        assert_eq!(c.streams.len(), 2);
        assert_eq!(c.streams[0].id, "camera-1");
        assert_eq!(c.streams[1].id, "camera-2");
        assert!(c.streams[0].components.contains_key("replay"));
        assert!(c.streams[1].components.contains_key("replay"));

        let normalized = c.normalized_streams();
        assert_eq!(normalized.len(), 2);
        assert_eq!(normalized[0].bus_prefix, "mana");
        assert_eq!(normalized[1].bus_prefix, "mana-hallway");
    }

    #[test]
    fn normalized_streams_single_stream() {
        let root = env!("CARGO_MANIFEST_DIR");
        let path = format!("{root}/../../../dist/share/mana/launch/demo_minimal.toml");
        let cfg = LaunchConfig::from_file(&path).expect("parse demo_minimal");
        let streams = cfg.normalized_streams();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0].id, "demo");
        assert_eq!(streams[0].bus_prefix, "mana");
        assert!(streams[0].components.contains_key("replay"));
    }
}
