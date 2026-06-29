//! Shared helpers for the example gallery (not an example target itself).

use image::DynamicImage;
use std::path::{Path, PathBuf};

/// Output directory taken from the first CLI arg, defaulting to the current dir.
pub fn out_dir() -> PathBuf {
    std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// Save an image under `dir/name`, creating the directory if needed.
pub fn save(image: &DynamicImage, dir: &Path, name: &str) {
    std::fs::create_dir_all(dir).ok();
    let path = dir.join(name);
    image
        .save(&path)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", path.display()));
    println!("wrote {}", path.display());
}
