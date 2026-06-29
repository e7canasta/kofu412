// mana-track/src/scene_gauge.rs — Adaptive tracking profile governor
// ===================================================================
// Port of mana-vision's SceneGauge: classifies scene motion energy into
// Static/Normal/Dynamic/Chaotic profiles and auto-tunes Kalman parameters
// per profile with hysteresis.
//
// Mechanism (tracker ships data unconditionally) vs Policy (SceneGauge
// adapts tracker params based on scene-level motion).
//
// Architecture:
//  1. Per-frame: aggregate max velocity magnitude from all confirmed tracks
//  2. EMA-smooth the aggregate to reject frame-to-frame jitter
//  3. Classify into profile via configurable thresholds
//  4. Hysteresis: candidate must hold for profile_hysteresis_frames before switch
//  5. On profile change: return updated TrackerParams for the active profile

use crate::config::{SceneGaugeConfig, TrackerParams};

// ── Profile ──────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SceneProfile {
    Static = 0,
    Normal = 1,
    Dynamic = 2,
    Chaotic = 3,
}

// ── Per-profile parameter tuning ─────────────────────────────

/// Apply multiplicative scaling to base TrackerParams for a given profile.
///
/// Static: high smoothing, long memory, gentle velocity decay.
/// Dynamic: low smoothing, fast response, more permissive association.
/// Chaotic: very low smoothing, aggressive response, fast GC.
fn scaled_params(base: &TrackerParams, profile: SceneProfile) -> TrackerParams {
    let mut p = base.clone();
    match profile {
        SceneProfile::Static => {
            p.process_noise_pos *= 0.2;
            p.process_noise_vel *= 0.5;
            p.measurement_noise *= 2.0;
            // Integer math: float casts round imprecisely (e.g. ×0.66 ≠ ×2/3).
            p.max_age_frames *= 2;
            p.max_misses *= 2;
            p.velocity_decay *= 0.95;
        }
        SceneProfile::Normal => {
            // Base params — no change
        }
        SceneProfile::Dynamic => {
            p.process_noise_pos *= 4.0;
            p.process_noise_vel *= 5.0;
            p.measurement_noise *= 0.4;
            p.max_age_frames = p.max_age_frames * 2 / 3;
            p.max_misses = p.max_misses * 2 / 3;
        }
        SceneProfile::Chaotic => {
            p.process_noise_pos *= 20.0;
            p.process_noise_vel *= 20.0;
            p.measurement_noise *= 0.1;
            p.max_age_frames /= 3;
            p.max_misses /= 3;
        }
    }
    p
}

// ── SceneGauge ───────────────────────────────────────────────

pub struct SceneGauge {
    config: SceneGaugeConfig,
    base_params: TrackerParams,
    current_profile: SceneProfile,
    candidate_profile: SceneProfile,
    profile_frames: u32,
    /// EMA-smoothed max scene velocity. `None` until the first sample seeds it
    /// (explicit unset state — a genuine 0.0 velocity is a valid reading, not
    /// "uninitialised").
    ema_energy: Option<f32>,
    /// EMA alpha — from config (policy). Responds to changes within ~1-2s
    /// at 2fps with the default 0.3.
    alpha: f32,
}

impl SceneGauge {
    pub fn new(config: SceneGaugeConfig, base_params: TrackerParams) -> Self {
        let alpha = config.ema_alpha;
        Self {
            config,
            base_params,
            current_profile: SceneProfile::Normal,
            candidate_profile: SceneProfile::Normal,
            profile_frames: 0,
            ema_energy: None,
            alpha,
        }
    }

    /// Current active profile ID (0=Static, 1=Normal, 2=Dynamic, 3=Chaotic).
    pub fn profile_id(&self) -> u8 {
        self.current_profile as u8
    }

    /// Evaluate scene motion and return new params if the profile changed.
    ///
    /// `max_scene_velocity` — the max Kalman velocity magnitude across all
    /// confirmed tracks this frame (normalised coords/s), as returned by
    /// `Tracker::max_confirmed_velocity()`. Single value, zero alloc.
    ///
    /// Returns `Some(TrackerParams)` when the profile switches (caller should
    /// replace the tracker's active params). Returns `None` when stable.
    pub fn update(&mut self, max_scene_velocity: f32) -> Option<TrackerParams> {
        if !self.config.enabled {
            return None;
        }

        // 1. EMA-smooth the aggregate max velocity. The first sample seeds the
        //    EMA directly (avoids a slow ramp-up from zero).
        let energy = match self.ema_energy {
            None => max_scene_velocity,
            Some(prev) => self.alpha * max_scene_velocity + (1.0 - self.alpha) * prev,
        };
        self.ema_energy = Some(energy);

        // 2. Classify
        let candidate = if energy <= self.config.static_threshold {
            SceneProfile::Static
        } else if energy <= self.config.dynamic_threshold {
            SceneProfile::Normal
        } else if energy <= self.config.chaotic_threshold {
            SceneProfile::Dynamic
        } else {
            SceneProfile::Chaotic
        };

        // 3. Hysteresis
        if candidate == self.candidate_profile {
            self.profile_frames += 1;
        } else {
            self.candidate_profile = candidate;
            self.profile_frames = 1;
        }

        if self.profile_frames >= self.config.profile_hysteresis_frames
            && self.candidate_profile != self.current_profile
        {
            self.current_profile = self.candidate_profile;
            tracing::info!(
                profile = ?self.current_profile,
                energy = %energy,
                "SceneGauge profile switched"
            );
            return Some(scaled_params(&self.base_params, self.current_profile));
        }

        None
    }
}

// ── Tests ───────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn make_config(enabled: bool) -> SceneGaugeConfig {
        SceneGaugeConfig {
            enabled,
            profile_hysteresis_frames: 3,
            static_threshold: 0.1,
            dynamic_threshold: 0.5,
            chaotic_threshold: 1.0,
            ema_alpha: 0.3,
        }
    }

    fn base_params() -> TrackerParams {
        TrackerParams {
            process_noise_pos: 5e-5,
            process_noise_vel: 1e-3,
            measurement_noise: 5e-4,
            max_age_frames: 15,
            max_misses: 8,
            velocity_decay: 1.0,
            ..Default::default()
        }
    }

    #[test]
    fn disabled_returns_none() {
        let mut gauge = SceneGauge::new(make_config(false), base_params());
        assert!(gauge.update(1.0).is_none());
        assert_eq!(gauge.profile_id(), 1);
    }

    #[test]
    fn static_scene_switches_profile() {
        let mut cfg = make_config(true);
        cfg.profile_hysteresis_frames = 1;
        let mut gauge = SceneGauge::new(cfg, base_params());
        let result = gauge.update(0.0);
        assert!(result.is_some(), "should switch on first frame with hysteresis=1");
        let new_params = result.unwrap();
        assert_eq!(gauge.profile_id(), 0);
        assert!(new_params.process_noise_pos < base_params().process_noise_pos);
        assert!(new_params.max_age_frames > base_params().max_age_frames);
    }

    #[test]
    fn dynamic_scene_switches_profile() {
        let mut cfg = make_config(true);
        cfg.profile_hysteresis_frames = 1;
        let mut gauge = SceneGauge::new(cfg, base_params());
        let result = gauge.update(0.6);
        assert!(result.is_some());
        assert_eq!(gauge.profile_id(), 2);
        let new_params = result.unwrap();
        assert!(new_params.process_noise_pos > base_params().process_noise_pos);
        assert!(new_params.max_age_frames < base_params().max_age_frames);
    }

    #[test]
    fn profile_id_matches_current() {
        let cfg = make_config(true);
        let gauge = SceneGauge::new(cfg, base_params());
        assert_eq!(gauge.profile_id(), 1);
    }

    #[test]
    fn hysteresis_delays_switch() {
        let cfg = SceneGaugeConfig {
            enabled: true,
            profile_hysteresis_frames: 5,
            static_threshold: 0.1,
            dynamic_threshold: 0.5,
            chaotic_threshold: 1.0,
            ema_alpha: 0.3,
        };
        let mut gauge = SceneGauge::new(cfg, base_params());
        for _ in 0..4 {
            assert!(gauge.update(0.0).is_none(), "should not switch before hysteresis threshold");
        }
        assert_eq!(gauge.profile_id(), 1);
        let result = gauge.update(0.0);
        assert!(result.is_some(), "should switch on 5th frame");
        assert_eq!(gauge.profile_id(), 0);
    }

    #[test]
    fn scaled_params_static_reduces_noise_increases_age() {
        let base = base_params();
        let scaled = scaled_params(&base, SceneProfile::Static);
        assert!(scaled.process_noise_pos < base.process_noise_pos);
        assert!(scaled.process_noise_vel < base.process_noise_vel);
        assert!(scaled.measurement_noise > base.measurement_noise);
        assert!(scaled.max_age_frames > base.max_age_frames);
    }

    #[test]
    fn scaled_params_dynamic_increases_noise_reduces_age() {
        let base = base_params();
        let scaled = scaled_params(&base, SceneProfile::Dynamic);
        assert!(scaled.process_noise_pos > base.process_noise_pos);
        assert!(scaled.process_noise_vel > base.process_noise_vel);
        assert!(scaled.measurement_noise < base.measurement_noise);
        assert!(scaled.max_age_frames < base.max_age_frames);
    }

    #[test]
    fn scaled_params_normal_is_unchanged() {
        let base = base_params();
        let scaled = scaled_params(&base, SceneProfile::Normal);
        assert!((scaled.process_noise_pos - base.process_noise_pos).abs() < 1e-10);
        assert_eq!(scaled.max_age_frames, base.max_age_frames);
    }
}

