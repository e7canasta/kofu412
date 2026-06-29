// mana-runtime/src/metadata.rs — Model metadata from metadata.yaml
// ================================================================
// Captures the fields that determine which decoder family to use:
//   format="detr"  → DETR decoder
//   end2end=true   → End2End YOLO decoder
//   otherwise      → Classic YOLO decoder

use serde::Deserialize;
use std::path::Path;

/// Parsed metadata from a model's `metadata.yaml`.
#[derive(Debug, Clone)]
pub struct ModelMeta {
    pub task: String,
    pub format: Option<String>,
    pub end2end: bool,
    pub imgsz: (u32, u32),
    pub num_classes: usize,
    pub kpt_shape: Option<(usize, usize)>,
    pub nm: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct RawMeta {
    task: Option<String>,
    format: Option<String>,
    end2end: Option<bool>,
    imgsz: Option<Vec<u32>>,
    nc: Option<usize>,
    kpt_shape: Option<Vec<usize>>,
    nm: Option<usize>,
}

impl ModelMeta {
    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        Self::from_yaml(&content)
    }

    pub fn from_yaml(yaml: &str) -> anyhow::Result<Self> {
        let raw: RawMeta = serde_yaml::from_str(yaml)?;
        let (h, w) = match &raw.imgsz {
            Some(v) if v.len() == 2 => (v[0], v[1]),
            Some(v) if v.len() == 1 => (v[0], v[0]),
            _ => (640, 640),
        };
        Ok(Self {
            task: raw.task.unwrap_or_else(|| "detect".into()),
            format: raw.format,
            end2end: raw.end2end.unwrap_or(false),
            imgsz: (h, w),
            num_classes: raw.nc.unwrap_or(80),
            kpt_shape: raw
                .kpt_shape
                .filter(|v| v.len() == 2)
                .map(|v| (v[0], v[1])),
            nm: raw.nm,
        })
    }

    #[must_use]
    pub fn proposal_stride(&self) -> usize {
        let extra = self
            .kpt_shape
            .map(|(nk, dims)| nk * dims)
            .or(self.nm)
            .unwrap_or(0);
        4 + self.num_classes + extra
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_detect_metadata() {
        let yaml = r#"
task: detect
imgsz: [320, 320]
nc: 80
end2end: false
"#;
        let meta = ModelMeta::from_yaml(yaml).unwrap();
        assert_eq!(meta.task, "detect");
        assert_eq!(meta.imgsz, (320, 320));
        assert_eq!(meta.num_classes, 80);
        assert!(!meta.end2end);
        assert_eq!(meta.proposal_stride(), 84);
    }

    #[test]
    fn parse_pose_metadata() {
        let yaml = r#"
task: pose
imgsz: [320]
nc: 1
kpt_shape: [17, 3]
"#;
        let meta = ModelMeta::from_yaml(yaml).unwrap();
        assert_eq!(meta.kpt_shape, Some((17, 3)));
        assert_eq!(meta.proposal_stride(), 56);
    }

    #[test]
    fn parse_segment_metadata() {
        let yaml = r#"
task: segment
imgsz: [320, 320]
nc: 80
nm: 32
"#;
        let meta = ModelMeta::from_yaml(yaml).unwrap();
        assert_eq!(meta.nm, Some(32));
        assert_eq!(meta.proposal_stride(), 116);
    }

    #[test]
    fn parse_end2end_metadata() {
        let yaml = r#"
task: detect
imgsz: [320, 320]
nc: 80
end2end: true
"#;
        let meta = ModelMeta::from_yaml(yaml).unwrap();
        assert!(meta.end2end);
        assert_eq!(meta.proposal_stride(), 84);
    }

    #[test]
    fn parse_detr_format() {
        let yaml = r#"
task: detect
format: detr
imgsz: [384, 384]
nc: 80
end2end: true
"#;
        let meta = ModelMeta::from_yaml(yaml).unwrap();
        assert_eq!(meta.format.as_deref(), Some("detr"));
        assert_eq!(meta.imgsz, (384, 384));
    }
}
