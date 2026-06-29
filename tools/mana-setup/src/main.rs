// mana-setup — Workspace generator for mana distributions.
// ===========================================================
// Detects hardware, selects inference profile, generates workspace.
//
// Profiles (resolved from distributions/<distro>.toml or built-in):
//   cpu       — ONNX CPU EP (i7, Ryzen 7, any x86_64)
//   intel-gpu — OpenVINO EP (Intel iGPU/NPU)
//   nvidia    — CUDA EP (NVIDIA GPU — future)
//   auto      — detect hardware → pick best (default)
//
// Usage:
//   mana-setup detect
//   mana-setup init ~/mana-iron --distro iron --from-source /path/to/repo [--profile cpu]

use anyhow::Context;
use clap::Parser;
use serde::Deserialize;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

// ── CLI ──────────────────────────────────────────────────────

#[derive(Parser)]
#[command(name = "mana-setup", about = "Mana workspace generator")]
struct Cli {
    #[command(subcommand)]
    command: Command_,
}

#[derive(clap::Subcommand)]
enum Command_ {
    /// Detect hardware and recommend a profile
    Detect,
    /// Create a new mana workspace
    Init(InitArgs),
    /// Check prerequisites for running mana
    Check,
}

#[derive(Parser)]
struct InitArgs {
    /// Path to create the workspace at
    path: PathBuf,

    /// Distribution name (e.g. "iron", "rolling")
    #[arg(long, default_value = "iron")]
    distro: String,

    /// Path to mana source repository (for --from-source builds)
    #[arg(long)]
    from_source: Option<PathBuf>,

    /// Inference backend profile (auto, cpu, intel-gpu, nvidia)
    #[arg(long, default_value = "auto")]
    profile: String,
}

// ── Distro manifest ──────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct DistroManifest {
    distro: DistroMeta,
    profiles: HashMap<String, ProfileDef>,
}

#[derive(Debug, Deserialize)]
struct DistroMeta {
    #[allow(dead_code)] // Read by serde deserialization; available for runtime introspection.
    name: String,
    version: String,
    #[serde(default)]
    #[allow(dead_code)] // Read by serde deserialization; available for runtime introspection.
    description: String,
}

#[derive(Debug, Deserialize)]
struct ProfileDef {
    description: String,
    ort_note: String,
    #[serde(default)]
    features: Vec<String>,
}

impl DistroManifest {
    fn load(repo_path: &Path, distro: &str) -> Option<Self> {
        let path = repo_path.join("distributions").join(format!("{distro}.toml"));
        let content = std::fs::read_to_string(&path).ok()?;
        toml::from_str(&content).ok()
    }

    fn profile_desc(&self, profile: &str) -> String {
        self.profiles.get(profile)
            .map(|p| p.description.clone())
            .unwrap_or_else(|| format!("Unknown profile: {profile}"))
    }

    fn profile_ort_note(&self, profile: &str) -> String {
        self.profiles.get(profile)
            .map(|p| p.ort_note.clone())
            .unwrap_or_default()
    }

    fn profile_features(&self, profile: &str) -> Vec<String> {
        self.profiles.get(profile)
            .map(|p| p.features.clone())
            .unwrap_or_default()
    }
}

// ── Hardware detection ───────────────────────────────────────

#[derive(Debug, Clone)]
struct HardwareInfo {
    cpu_vendor: String,
    cpu_model: String,
    gpu_vendor: String,
    has_nvidia: bool,
    has_intel_gpu: bool,
    recommended_profile: String,
}

fn detect_hardware() -> HardwareInfo {
    let cpu_vendor = run_stdout("sh", &["-c", "lscpu | grep 'Vendor ID' | awk '{print $3}'"])
        .unwrap_or_default();
    let cpu_model = run_stdout("sh", &["-c", "lscpu | grep 'Model name' | cut -d: -f2 | xargs"])
        .unwrap_or_default();

    let lspci_out = run_stdout("sh", &["-c", "lspci 2>/dev/null | grep -iE 'vga|3d|display' || echo ''"])
        .unwrap_or_default().to_lowercase();

    let has_nvidia = lspci_out.contains("nvidia")
        || Command::new("nvidia-smi").output().map(|o| o.status.success()).unwrap_or(false);
    let has_intel_gpu = lspci_out.contains("intel") && !has_nvidia;
    let has_amd_gpu = lspci_out.contains("amd") || lspci_out.contains("radeon");

    let gpu_vendor = if has_nvidia { "nvidia" }
        else if has_intel_gpu { "intel" }
        else if has_amd_gpu { "amd" }
        else { "none" };

    let recommended_profile = if has_nvidia { "nvidia" }
        else if has_intel_gpu { "intel-gpu" }
        else { "cpu" };

    HardwareInfo {
        cpu_vendor: cpu_vendor.trim().to_string(),
        cpu_model: cpu_model.trim().to_string(),
        gpu_vendor: gpu_vendor.to_string(),
        has_nvidia, has_intel_gpu,
        recommended_profile: recommended_profile.to_string(),
    }
}

fn run_stdout(cmd: &str, args: &[&str]) -> Option<String> {
    Command::new(cmd).args(args).output().ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn resolve_profile(requested: &str) -> String {
    let hw = detect_hardware();
    match requested {
        "auto" => hw.recommended_profile.clone(),
        "cpu" | "intel-gpu" | "nvidia" => requested.to_string(),
        other => {
            eprintln!("[WARN] unknown profile '{other}', falling back to 'cpu'");
            "cpu".to_string()
        }
    }
}

// ── Built-in profile fallbacks (when no manifest found) ──────

fn builtin_profile_desc(profile: &str) -> &str {
    match profile {
        "cpu"       => "ONNX CPU EP — all x86_64",
        "intel-gpu" => "ONNX + OpenVINO EP — Intel iGPU",
        "nvidia"    => "ONNX + CUDA EP — NVIDIA GPU",
        _           => "unknown",
    }
}

fn builtin_profile_ort_note(profile: &str) -> &str {
    match profile {
        "intel-gpu" => "OpenVINO-enabled ONNX Runtime",
        "nvidia"    => "CUDA-enabled ONNX Runtime",
        _           => "default ONNX CPU build",
    }
}

// ── Main ─────────────────────────────────────────────────────

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command_::Detect => cmd_detect(),
        Command_::Init(args) => cmd_init(args),
        Command_::Check => cmd_check(),
    }
}

fn cmd_detect() -> anyhow::Result<()> {
    let hw = detect_hardware();
    println!("=== hardware detection ===");
    println!("  CPU:     {}  ({})", hw.cpu_vendor, hw.cpu_model);
    println!("  GPU:     {}", hw.gpu_vendor);
    if hw.has_nvidia { println!("           nvidia-smi detected"); }
    if hw.has_intel_gpu { println!("           Intel iGPU detected"); }
    println!("  profile: {} → {}", hw.recommended_profile, builtin_profile_desc(&hw.recommended_profile));
    println!();
    println!("Use with:");
    println!("  mana-setup init ~/mana-iron --profile {}", hw.recommended_profile);
    Ok(())
}

fn cmd_init(args: InitArgs) -> anyhow::Result<()> {
    let ws = &args.path;
    let distro = &args.distro;

    // ── Hardware + profile ────────────────────────────────────
    let hw = detect_hardware();
    let profile = resolve_profile(&args.profile);

    // ── Load distro manifest ──────────────────────────────────
    let manifest = args.from_source.as_ref()
        .and_then(|repo| DistroManifest::load(repo, distro));

    let profile_desc = manifest.as_ref()
        .map(|m| m.profile_desc(&profile))
        .unwrap_or_else(|| builtin_profile_desc(&profile).to_string());
    let ort_note = manifest.as_ref()
        .map(|m| m.profile_ort_note(&profile))
        .unwrap_or_else(|| builtin_profile_ort_note(&profile).to_string());
    let features: Vec<String> = manifest.as_ref()
        .map(|m| m.profile_features(&profile))
        .unwrap_or_default();
    let features_flag = if features.is_empty() { String::new() } else { format!("--features {}", features.join(",")) };

    println!("mana-setup  →  creating workspace at {}", ws.display());
    println!("  distro:    {distro}  ({})",
        manifest.as_ref().map(|m| m.distro.version.as_str()).unwrap_or("?"));
    println!("  profile:   {profile}  ({profile_desc})");
    println!("  hardware:  {}  |  gpu: {}", hw.cpu_model, hw.gpu_vendor);

    // ── Create directory structure ──────────────────────────
    let dirs = ["dist/bin", "dist/lib", "dist/share/mana/demo", "dist/share/mana/launch",
                "config/streams", "models", "recordings", "scripts"];
    for d in &dirs {
        std::fs::create_dir_all(ws.join(d))?;
    }

    // ── Source symlink or dir ───────────────────────────────
    if let Some(ref repo) = args.from_source {
        let src_link = ws.join("src");
        let repo = std::fs::canonicalize(repo).context("resolving --from-source path")?;
        if src_link.exists() { std::fs::remove_dir_all(&src_link).ok(); }
        #[cfg(unix)]
        std::os::unix::fs::symlink(&repo, &src_link)
            .context("creating src/ symlink")?;
        println!("  source:    {} → {}", src_link.display(), repo.display());

        // Copy demo image
        let demo_img = repo.join("media/105.jpg");
        if demo_img.exists() {
            std::fs::copy(&demo_img, ws.join("dist/share/mana/demo/test_frame.jpg"))?;
        }
        // Copy launch files
        let launch_src = repo.join("dist/share/mana/launch");
        if launch_src.exists() {
            for entry in std::fs::read_dir(&launch_src)? {
                let entry = entry?;
                let dest = ws.join("dist/share/mana/launch").join(entry.file_name());
                std::fs::copy(entry.path(), &dest)?;
            }
        }
    } else {
        std::fs::create_dir_all(ws.join("src"))?;
        println!("  source:    (empty — add crates to src/)");
    }

    // ── Metadata files ──────────────────────────────────────
    write_file(&ws.join(".mana-version"), &format!("{distro}-0.1.0\n"))?;
    write_file(&ws.join(".mana-profile"), &profile)?;
    write_file(&ws.join("dist/share/mana/VERSION"), distro)?;

    // ── Generated scripts ───────────────────────────────────
    write_setup_sh(ws, &profile, &ort_note)?;
    write_build_sh(ws, &profile, &features_flag)?;
    write_justfile(ws, &profile, &features_flag)?;

    println!();
    println!("  → done. Next steps:");
    println!("    source {}/setup.sh", ws.display());
    if args.from_source.is_some() {
        println!("    just build");
    }
    println!("    mana-launch --config {}/dist/share/mana/launch/demo_minimal.toml --dry-run", ws.display());

    run_check(&profile, &ort_note);

    Ok(())
}

fn cmd_check() -> anyhow::Result<()> {
    let hw = detect_hardware();
    let profile = hw.recommended_profile.clone();
    run_check(&profile, builtin_profile_ort_note(&profile));
    Ok(())
}

// ── Script generation ────────────────────────────────────────

fn write_setup_sh(ws: &Path, profile: &str, ort_note: &str) -> anyhow::Result<()> {
    let content = format!(
        r###"#!/usr/bin/env bash
# mana setup.sh — source this to use mana.
# Generated by mana-setup. Profile: {profile}
# DO NOT EDIT.

if [ -n "$ZSH_VERSION" ]; then
    export MANA_HOME="${{0:A:h}}"
else
    export MANA_HOME="$(cd "$(dirname "${{BASH_SOURCE[0]:-${{(%):-%x}}}}")" && pwd)"
fi

# ── Mana directory layout (overrideable via env) ──────────
export MANA_SOURCE_DIR="${{MANA_SOURCE_DIR:-$MANA_HOME/src}}"
export MANA_MODELS_DIR="${{MANA_MODELS_DIR:-$MANA_HOME/models}}"
export MANA_LIBS_DIR="${{MANA_LIBS_DIR:-$MANA_HOME/dist/lib}}"
export MANA_CONFIG_DIR="${{MANA_CONFIG_DIR:-$MANA_HOME/config}}"

export PATH="$MANA_HOME/dist/bin:$PATH"

if [ -d "$MANA_LIBS_DIR" ]; then
    export LD_LIBRARY_PATH="$MANA_LIBS_DIR:$LD_LIBRARY_PATH"
fi

# {ort_note}
if [ -z "$ORT_DYLIB_PATH" ] && [ -f "$MANA_LIBS_DIR/libonnxruntime.so" ]; then
    export ORT_DYLIB_PATH="$MANA_LIBS_DIR/libonnxruntime.so"
fi

export RUST_LOG="${{RUST_LOG:-info}}"

echo "[mana] workspace ready  ($(cat "$MANA_HOME/.mana-version" 2>/dev/null || echo 'dev')  |  profile: $(cat "$MANA_HOME/.mana-profile" 2>/dev/null || echo '?'))"
echo "[mana] MANA_HOME=$MANA_HOME"
"###);
    write_file(&ws.join("setup.sh"), &content)?;
    make_executable(&ws.join("setup.sh"))?;
    Ok(())
}

fn write_build_sh(ws: &Path, profile: &str, features_flag: &str) -> anyhow::Result<()> {
    let profile_msg = if features_flag.is_empty() {
        format!("echo \"[build] Profile: {profile}  (no extra features)\"")
    } else {
        format!("echo \"[build] Profile: {profile}  (features: {features_flag})\"")
    };

    let content = format!(
        r###"#!/usr/bin/env bash
set -euo pipefail

MANA_HOME="$(cd "$(dirname "$0")/.." && pwd)"
echo "[build] MANA_HOME=$MANA_HOME"
{profile_msg}

cd "$MANA_HOME/src"
echo "[build] Compiling workspace (release)..."
cargo build --release {features_flag}

echo "[build] Installing binaries to dist/bin/"
mkdir -p "$MANA_HOME/dist/bin"
find target/release -maxdepth 1 -type f -executable -name 'mana-*' \
    -exec cp -v {{}} "$MANA_HOME/dist/bin/" \;

echo "[build] Done. Run: source $MANA_HOME/setup.sh"
"###);
    write_file(&ws.join("scripts/build.sh"), &content)?;
    make_executable(&ws.join("scripts/build.sh"))?;
    Ok(())
}

fn write_justfile(ws: &Path, profile: &str, features_flag: &str) -> anyhow::Result<()> {
    let features_line = if features_flag.is_empty() {
        String::new()
    } else {
        format!("\n# Features: {features_flag}")
    };

    let content = format!(
        r###"# mana workspace — generated by mana-setup.
# Profile: {profile}{features_line}
set fallback := true

build:
    bash scripts/build.sh

check:
    cd src && cargo check --release {features_flag}

test:
    cd src && cargo test --release

clean:
    rm -rf target/ dist/bin/*

# Hello world without camera, without model
demo:
    source setup.sh && mana-launch --config dist/share/mana/launch/demo_minimal.toml

# Replay a still image (standalone)
replay-image file fps="2":
    source setup.sh && mana-replay --image "{{{{file}}}}" --fps "{{{{fps}}}}" --loop

# Record bus traffic
record topics out="/tmp/mana-recorder":
    source setup.sh && mana-recorder --subscribe "{{{{topics}}}}" --out "{{{{out}}}}"

fmt:
    cd src && cargo fmt --all

lint:
    cd src && cargo clippy --release -- -D warnings
"###);
    write_file(&ws.join("Justfile"), &content)?;
    Ok(())
}

// ── Prereq check ─────────────────────────────────────────────

fn run_check(profile: &str, ort_note: &str) {
    println!();
    println!("=== prerequisite check ===");

    match Command::new("mountpoint").arg("-q").arg("/dev/shm").status() {
        Ok(s) if s.success() => println!("  [ok]  /dev/shm mounted"),
        _ => println!("  [WARN] /dev/shm not mounted — iceoryx2 may fail"),
    }

    match std::env::var("ORT_DYLIB_PATH") {
        Ok(ref p) if Path::new(p).exists() => println!("  [ok]  ORT_DYLIB_PATH={p}  ({ort_note})"),
        Ok(_) => println!("  [WARN] ORT_DYLIB_PATH set but file not found ({ort_note})"),
        Err(_) => println!("  [WARN] ORT_DYLIB_PATH not set ({ort_note}) — inference won't run"),
    }

    match Command::new("rustc").arg("--version").output() {
        Ok(o) if o.status.success() => {
            let v = String::from_utf8_lossy(&o.stdout);
            println!("  [ok]  {}", v.trim());
        }
        _ => println!("  [WARN] rustc not found — install: curl ... | sh"),
    }

    match profile {
        "intel-gpu" => println!("  [info] Profile '{profile}': ensure Intel OpenVINO runtime installed"),
        "nvidia"    => println!("  [info] Profile '{profile}': ensure CUDA/cuDNN installed"),
        _ => {}
    }

    println!("===========================");
    println!();
}

// ── Helpers ──────────────────────────────────────────────────

fn write_file(path: &Path, content: &str) -> anyhow::Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(content.as_bytes())?;
    Ok(())
}

fn make_executable(path: &Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(path)?.permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(path, perms)?;
    }
    Ok(())
}
