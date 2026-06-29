// mana-launch/src/supervisor/pipeline.rs — topology assembly from launch TOML

use anyhow::Result;

use crate::config::LaunchConfig;

#[derive(Debug, Clone)]
pub struct ProcessSpec {
    pub name: String,
    pub binary: String,
    pub args: Vec<String>,
    pub order: u32,
    pub description: String,
    /// source_id used in mana_pulse::init() — matched against PulseSnapshotV1.source_id.
    pub source_id: String,
}

/// Derive the source_id that a child registers with mana_pulse::init().
///
/// Convention:
///   binary=mana-inference --task detect → "mana-inference-detect"
///   binary=mana-ingest              → "mana-ingest"
///   binary=mana-track               → "mana-track"
fn derive_source_id(binary: &str, args: &[String]) -> String {
    if binary.contains("inference") {
        let task = args
            .windows(2)
            .find(|w| w[0] == "--task")
            .map(|w| w[1].as_str())
            .unwrap_or("unknown");
        format!("{binary}-{task}")
    } else {
        binary.to_string()
    }
}

#[derive(Debug)]
pub struct Pipeline {
    pub stream_id: String,
    pub processes: Vec<ProcessSpec>,
    /// Temp directory holding per-component config files; cleaned on shutdown.
    pub temp_dir: Option<String>,
}

impl Pipeline {
    pub fn from_stream(
        stream: &crate::config::NormalizedStream,
        global_config_path: &str,
    ) -> Result<Self> {
        let temp_dir = format!("/tmp/mana/{}", stream.id);
        std::fs::create_dir_all(&temp_dir)?;

        let raw_toml = std::fs::read_to_string(global_config_path)?;
        let full_toml: toml::Table = toml::from_str(&raw_toml)?;

        // Build a mutable copy of components so we can merge groups/includes.
        let mut components = stream.components.clone();
        let mut groups: Vec<crate::config::Group> = stream.groups.clone();

        // 1. Process [[streams.includes]] — merge external config files
        for inc in &stream.includes {
            if !inc.enabled {
                continue;
            }
            let include_path = crate::config::resolve_include_path(global_config_path, &inc.path)?;
            let included: LaunchConfig = toml::from_str(&std::fs::read_to_string(&include_path)?)?;
            for (name, spec) in included.components {
                components.entry(name).or_insert(spec);
            }
            groups.extend(included.groups);
        }

        // 2. Flatten groups into components with {group}/{name} keys
        for group in &groups {
            if !group.enabled {
                continue;
            }
            for (comp_name, spec) in &group.components {
                let key = format!("{}/{}", group.name, comp_name);
                if components.contains_key(&key) {
                    anyhow::bail!(
                        "component '{}' from group '{}' conflicts with existing key",
                        comp_name, group.name
                    );
                }
                components.insert(key, spec.clone());
            }
        }

        // 3. Build ProcessSpecs from the resolved components
        let mut processes: Vec<ProcessSpec> = Vec::new();

        for (name, comp) in &components {
            if !comp.enabled {
                continue;
            }
            let mut full_args: Vec<String> = Vec::new();
            if comp.use_config {
                let comp_cfg = extract_stream_component_config(&stream.id, name, comp, &full_toml)?;
                let comp_path = format!("{}/{}.toml", temp_dir, name);
                let tmp_path = format!("{}/{}.toml.tmp", temp_dir, name);
                std::fs::write(&tmp_path, &comp_cfg)?;
                std::fs::rename(&tmp_path, &comp_path)?;
                tracing::debug!(component = %name, stream = %stream.id, path = %comp_path, "generated per-component config");
                full_args.push("--config".into());
                full_args.push(comp_path);
            }
            full_args.extend(comp.args.clone());

            let source_id = comp.source_id.clone()
                .unwrap_or_else(|| derive_source_id(&comp.binary, &comp.args));
            processes.push(ProcessSpec {
                name: name.clone(),
                binary: comp.binary.clone(),
                args: full_args,
                order: comp.order,
                description: format!("{} ({})", name, comp.binary),
                source_id,
            });
        }

        processes.sort_by_key(|p| p.order);

        Ok(Pipeline { stream_id: stream.id.clone(), processes, temp_dir: Some(temp_dir) })
    }

    pub fn count(&self) -> usize {
        self.processes.len()
    }

    pub fn describe(&self) -> String {
        let mut s = format!("Pipeline: {} ({} processes)\n", self.stream_id, self.count());
        s.push_str("──────────────────────────────────────────\n");
        for p in &self.processes {
            s.push_str(&format!("  [{:>3}] {:12} → {}\n", p.order, p.name, p.description));
        }
        s
    }
}

/// Generate a per-component TOML string for a specific stream's component.
fn extract_stream_component_config(
    stream_id: &str,
    component_name: &str,
    comp: &crate::config::ComponentSpec,
    full_toml: &toml::Table,
) -> anyhow::Result<String> {
    let mut out = toml::Table::new();

    // Include [stream] info for this stream
    let mut stream_table = toml::Table::new();
    stream_table.insert("id".to_string(), toml::Value::String(stream_id.to_string()));
    out.insert("stream".to_string(), toml::Value::Table(stream_table));

    // Merge [bus] from global config
    if let Some(val) = full_toml.get("bus") {
        out.insert("bus".to_string(), val.clone());
    }

    // Merge [qos] from global config, if present (ADR-016). Propagated verbatim
    // so every participant of a topic resolves the SAME profile (iceoryx2 fixes
    // QoS at creation and all participants must agree). Absent → nothing written
    // → components run on iceoryx2 defaults, fully backward-compatible.
    if let Some(val) = full_toml.get("qos") {
        out.insert("qos".to_string(), val.clone());
    }

    // Inject component params at the named section
    if let Some(section) = &comp.section {
        if let Some(params) = &comp.params {
            let parts: Vec<&str> = section.split('.').collect();
            crate::config::set_nested(&mut out, &parts, params.clone())?;
        }
    }

    let header = format!(
        "# Generated by mana-launch for component '{}' (stream: {}, binary: {})\n",
        component_name, stream_id, comp.binary
    );
    Ok(header + &toml::to_string(&out)?)
}
