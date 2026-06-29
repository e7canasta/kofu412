// mana-world/src/engine.rs — WorldEngine: populates WorldState from /Entity + /Scene
// =================================================================================
//
// The engine is the sole mutator of WorldState. It receives per-frame entity
// batches (from /Entity) and scene messages (from /Scene), updates retained
// tracks and zone occupancy, applies confidence decay, and emits WorldEventV1
// events when entity/zone state changes.
//
// Design: the engine is a pure Rust struct — it doesn't know about iceoryx2.
// The main loop feeds it inputs and publishes its outputs.

use crate::{EntityTrack, Point2D, Vec2D, WorldEntity, WorldState, TrackStatus,
    fnv_hash_u32, fnv_hash_u64, fnv_hash_f32};
use mana_types::entity::EntityV1;
use mana_types::scene_msg::SceneMsgV1;
use std::collections::HashMap;
use std::time::Instant;

/// Per-stream configuration for multi-stream correlation (runtime).
#[derive(Clone, Debug)]
pub struct StreamConfig {
    /// Source ID (hash of stream identity string, from main.rs).
    pub source_id: u32,
    /// Affine transform to common coordinate space.
    /// [a, b, c, d, tx, ty] — x' = a*x + b*y + tx,  y' = c*x + d*y + ty.
    /// None = identity transform.
    pub affine: Option<[f32; 6]>,
}

/// Configuration for multi-stream entity correlation.
#[derive(Clone, Debug)]
pub struct CorrelationConfig {
    /// Whether multi-stream correlation is active.
    pub enabled: bool,
    /// Maximum center-point distance (in common coordinates) for a match.
    pub match_distance: f32,
    /// Per-stream configuration.
    pub streams: Vec<StreamConfig>,
}

/// Configuration knobs for the world model engine.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// Maximum active entity tracks. Beyond this, oldest Tentative is evicted.
    pub max_entities: usize,
    /// Max history frames stored per entity.
    pub history_frames: usize,
    /// Confidence half-life in seconds. confidence(t) = c0 * 0.5^(t/halflife).
    pub confidence_halflife_secs: f32,
    /// Seconds after Lost before an entity is garbage-collected.
    pub lost_grace_secs: f32,
    /// Per-frame confidence multiplier for missed entities (0..1).
    /// Each frame an entity is missing, confidence *= missed_frame_decay.
    pub missed_frame_decay: f32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_entities: 256,
            history_frames: 64,
            confidence_halflife_secs: 1.0,
            lost_grace_secs: 30.0,
            missed_frame_decay: 0.85,
        }
    }
}

/// Events emitted by the engine when entity or zone state changes.
#[derive(Debug, Clone)]
pub enum WorldEngineEvent {
    /// New entity detected — first time seen.
    EntityAdded { source_id: u32, track_id: u64, class_id: u16, x: f32, y: f32, confidence: f32, source_timestamp_ns: i64 },
    /// Existing entity updated (position, velocity, zone, or confidence changed significantly).
    EntityUpdated { source_id: u32, track_id: u64, x: f32, y: f32, vx: f32, vy: f32, confidence: f32, zone_index: u8, role: u8, source_timestamp_ns: i64 },
    /// Entity removed (Lost or LeftScene).
    EntityRemoved { source_id: u32, track_id: u64, reason: u8 },
    /// A zone became occupied.
    ZoneOccupied { zone_index: u8, track_id: u64, dwell_time_secs: f32 },
    /// A zone was vacated.
    ZoneVacated { zone_index: u8, track_id: u64, dwell_time_secs: f32 },
}

/// The world model engine — owns WorldState and mutates it per frame.
pub struct WorldEngine {
    pub state: WorldState,
    config: EngineConfig,
    /// Zone name to index mapping (stable, built at startup).
    zone_index: HashMap<String, u8>,
    /// Inverse: zone index to name.
    index_to_zone: Vec<String>,
    /// Per-source last /Scene timestamp for dt calculation (nanoseconds).
    /// Keyed by source_id to avoid mixing hardware clocks from different
    /// cameras — timestamps are not synchronized across physical devices.
    last_scene_timestamp_ns: HashMap<u32, i64>,
    /// Multi-stream correlation: maps shadow (source_id, track_id) → canonical key.
    /// Rebuilt every tick by process_correlate(). Entities not in this map are canonical.
    correlation_map: HashMap<(u32, u64), (u32, u64)>,
    /// Correlation configuration (None = single-stream mode).
    correlation_config: Option<CorrelationConfig>,
    /// Affine transform lookup by source_id (forward mapping, built once).
    affine_by_source: HashMap<u32, Option<[f32; 6]>>,
}

impl WorldEngine {
    pub fn new(config: EngineConfig, zone_names: &[String]) -> Self {
        Self::new_with_correlation(config, zone_names, None)
    }

    /// Create engine with optional multi-stream correlation config.
    /// When correlation is None, single-stream mode (current behavior).
    pub fn new_with_correlation(
        config: EngineConfig,
        zone_names: &[String],
        correlation: Option<CorrelationConfig>,
    ) -> Self {
        let mut state = WorldState::new();
        state.init_zones(zone_names);

        let zone_index: HashMap<String, u8> = zone_names
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i as u8))
            .collect();
        let index_to_zone = zone_names.to_vec();

        let affine_by_source: HashMap<u32, Option<[f32; 6]>> = correlation
            .as_ref()
            .map(|cc| {
                cc.streams.iter().map(|s| (s.source_id, s.affine)).collect()
            })
            .unwrap_or_default();

        Self {
            state, config, zone_index, index_to_zone,
            last_scene_timestamp_ns: HashMap::new(),
            correlation_map: HashMap::new(),
            correlation_config: correlation,
            affine_by_source,
        }
    }

    /// Feed one /Entity frame into the engine. Returns events for new/updated entities
    /// and populates `seen` with (source_id, track_id) keys that were present.
    ///
    /// Entities present in `entities` are updated. Decay is NOT applied here — call
    /// `decay_missed_entities()` once per tick after all per-source batches.
    ///
    /// `now` is the tick-start instant (caller captures once per tick to avoid drift
    /// between the three engine methods).
    pub fn process_entity_batch(
        &mut self,
        source_id: u32,
        entities: &[EntityV1],
        seen: &mut std::collections::HashSet<(u32, u64)>,
        shadow_keys: &std::collections::HashSet<(u32, u64)>,
        now: Instant,
    ) -> Vec<WorldEngineEvent> {
        let mut events = Vec::new();

        for e in entities {
            if e.class_id != 0 {
                continue; // person only for bed-monitor domain
            }
            let key = (source_id, e.track_id);
            seen.insert(key);

            if let Some(track) = self.state.entities.get_mut(&key) {
                // Existing entity — capture previous position for significant-move check.
                // (zone and role are only mutated in process_scene, not here.)
                let prev_position = track.position;

                track.last_seen = now;
                track.position = Point2D { x: e.cx, y: e.cy };
                track.velocity = Vec2D { vx: e.vx, vy: e.vy };
                track.confidence = e.confidence;
                track.status = TrackStatus::Confirmed;
                track.missed_frames = 0;

                // Push to history, evict oldest if at capacity
                if track.history.len() > self.config.history_frames && self.config.history_frames > 0 {
                    track.history.pop_front();
                }
                track.history.push_back(WorldEntity {
                    timestamp_ns: e.pose_timestamp_ns,
                    position: track.position,
                    velocity: track.velocity,
                    confidence: track.confidence,
                    zone_index: track.current_zone.as_ref()
                        .and_then(|z| self.zone_index.get(z).copied()),
                    line_side: track.line_side,
                });

                // Emit EntityUpdated if position moved significantly.
                // Zone and role changes are emitted by process_scene.
                let significant_move = (track.position.x - prev_position.x).abs() > 0.01
                    || (track.position.y - prev_position.y).abs() > 0.01;

                // Shadow entities: update per-source state for confidence tracking
                // but suppress events — the canonical entity is authoritative.
                if !shadow_keys.contains(&(source_id, e.track_id)) && significant_move {
                    // zone_index: None=entity not in any zone (0), Some=zone index.
                    // Only skip if zone name is set but not registered (config mismatch).
                    let zone_idx = track.current_zone.as_ref()
                        .map_or(Some(0), |z| {
                            self.zone_index.get(z).copied()
                        });
                    if let Some(zone_idx) = zone_idx {
                        events.push(WorldEngineEvent::EntityUpdated {
                            source_id,
                            track_id: e.track_id,
                            x: e.cx, y: e.cy, vx: e.vx, vy: e.vy,
                            confidence: e.confidence,
                            zone_index: zone_idx,
                            role: track.role,
                            source_timestamp_ns: e.pose_timestamp_ns,
                        });
                    }
                }
            } else {
                // New entity
                let mut track = EntityTrack::new(source_id, e.track_id, e.class_id, now);
                track.position = Point2D { x: e.cx, y: e.cy };
                track.velocity = Vec2D { vx: e.vx, vy: e.vy };
                track.confidence = e.confidence;
                track.status = TrackStatus::Tentative;

                events.push(WorldEngineEvent::EntityAdded {
                    source_id,
                    track_id: e.track_id,
                    class_id: e.class_id,
                    x: e.cx, y: e.cy,
                    confidence: e.confidence,
                    source_timestamp_ns: e.pose_timestamp_ns,
                });

                // Evict if at capacity. Priority: Tentative > Coasting > Lost > Confirmed.
                if self.state.entities.len() >= self.config.max_entities {
                    let to_evict = self.state.entities.iter()
                        .filter(|(_, t)| t.status == TrackStatus::Tentative)
                        .min_by_key(|(_, t)| t.first_seen)
                        .map(|(k, _)| *k)
                        .or_else(|| {
                            self.state.entities.iter()
                                .filter(|(_, t)| t.status == TrackStatus::Coasting)
                                .min_by_key(|(_, t)| t.first_seen)
                                .map(|(k, _)| *k)
                        })
                        .or_else(|| {
                            self.state.entities.iter()
                                .filter(|(_, t)| t.status == TrackStatus::Lost)
                                .min_by_key(|(_, t)| t.first_seen)
                                .map(|(k, _)| *k)
                        })
                        .or_else(|| {
                            // Last resort: evict oldest Confirmed. This should
                            // almost never happen — it means all 256 tracks are
                            // actively tracked with good confidence.
                            tracing::warn!(
                                total = self.state.entities.len(),
                                max = self.config.max_entities,
                                "evicting oldest Confirmed entity — capacity exhausted with no lower-priority candidates"
                            );
                            self.state.entities.iter()
                                .filter(|(_, t)| t.status == TrackStatus::Confirmed)
                                .min_by_key(|(_, t)| t.first_seen)
                                .map(|(k, _)| *k)
                        });
                    if let Some(key) = to_evict {
                        if let Some(track) = self.state.entities.get_mut(&key) {
                            vacate_zone_for_track(track, &mut self.state.zones, &self.zone_index, &mut events, now);
                            if !shadow_keys.contains(&key) {
                                events.push(WorldEngineEvent::EntityRemoved {
                                    source_id: key.0,
                                    track_id: key.1,
                                    reason: 3, // Evicted
                                });
                            }
                        }
                        self.state.entities.remove(&key);
                    }
                }
                self.state.entities.insert(key, track);
            }
        }

        self.state.last_update = now;
        events
    }

    /// Decay confidence for all entities NOT in `seen` this tick.
    ///
    /// Call once per tick after all `process_entity_batch` calls, passing the
    /// union of all seen keys across sources. This ensures fair cross-source
    /// decay — no source has an advantage from polling order.
    pub fn decay_missed_entities(
        &mut self,
        seen: &std::collections::HashSet<(u32, u64)>,
        shadow_keys: &std::collections::HashSet<(u32, u64)>,
        now: Instant,
    ) -> Vec<WorldEngineEvent> {
        let mut events = Vec::new();

        let missed_frame_decay = self.config.missed_frame_decay;
        let mut to_remove: Vec<(u32, u64)> = Vec::new();

        for (key, track) in self.state.entities.iter_mut() {
            if seen.contains(key) {
                continue;
            }
            track.confidence *= missed_frame_decay;
            // Wall-clock supplementary: for gaps > 1 s, clamp confidence
            // to the exponential decay curve. This prevents entities from
            // surviving long pipeline stalls via per-frame decay alone,
            // without double-decaying with the per-frame multiplier.
            let elapsed = now.duration_since(track.last_seen).as_secs_f32().min(10.0);
            if elapsed > 1.0 {
                let wall_conf = 0.5f32.powf(elapsed / self.config.confidence_halflife_secs.max(0.001));
                track.confidence = track.confidence.min(wall_conf);
            }
            track.missed_frames += 1;

            match track.status {
                TrackStatus::Confirmed | TrackStatus::Tentative => {
                    if track.confidence < 0.1 {
                        track.status = TrackStatus::Coasting;
                    }
                }
                TrackStatus::Coasting => {
                    if track.confidence < 0.01 {
                        track.status = TrackStatus::Lost;
                        if !shadow_keys.contains(&(track.source_id, track.track_id)) {
                            vacate_zone_for_track(track, &mut self.state.zones, &self.zone_index, &mut events, now);
                            events.push(WorldEngineEvent::EntityRemoved {
                                source_id: track.source_id,
                                track_id: track.track_id,
                                reason: 0,
                            });
                        }
                    }
                }
                TrackStatus::Lost => {
                    let lost_secs = now.duration_since(track.last_seen).as_secs_f32();
                    if lost_secs > self.config.lost_grace_secs {
                        if !shadow_keys.contains(&(track.source_id, track.track_id)) {
                            vacate_zone_for_track(track, &mut self.state.zones, &self.zone_index, &mut events, now);
                        }
                        to_remove.push(*key);
                    }
                }
            }
        }
        for key in &to_remove {
            self.state.entities.remove(key);
        }

        self.state.last_update = now;
        events
    }
}

/// Vacate the zone a track currently occupies, emitting ZoneVacated.
/// Called when an entity is Lost or garbage-collected.
///
/// Takes individual state references (not &mut WorldState) to avoid
/// borrowing both `entities` (for the track iterator) and `zones`
/// simultaneously.
fn vacate_zone_for_track(
    track: &mut EntityTrack,
    zones: &mut std::collections::HashMap<String, crate::ZoneState>,
    zone_index: &std::collections::HashMap<String, u8>,
    events: &mut Vec<WorldEngineEvent>,
    now: std::time::Instant,
) {
    if let Some(ref zone_name) = track.current_zone {
        let dwell = if let Some(z) = zones.get_mut(zone_name) {
            if z.occupied {
                z.occupied = false;
                z.occupant = None;
                let d = z.dwell_time.as_secs_f32();
                z.dwell_time = std::time::Duration::ZERO;
                z.last_exit = Some(now);
                d
            } else {
                0.0
            }
        } else {
            0.0
        };
        if let Some(idx) = zone_index.get(zone_name) {
            events.push(WorldEngineEvent::ZoneVacated {
                zone_index: *idx,
                track_id: track.track_id,
                dwell_time_secs: dwell,
            });
        }
        track.current_zone = None;
    }
}

// ── Multi-stream correlation ─────────────────────────────────────────────

impl WorldEngine {
    /// Returns the set of shadow entity keys for the current tick.
    /// Compute once and pass to process_entity_batch, decay_missed_entities,
    /// and process_scene to avoid redundant HashMap iteration.
    pub fn shadow_keys(&self) -> std::collections::HashSet<(u32, u64)> {
        let mut set = std::collections::HashSet::with_capacity(self.correlation_map.len());
        for (&k, &v) in &self.correlation_map {
            if k != v {
                set.insert(k);
            }
        }
        set
    }

    /// Compute an FNV-1a checksum of all canonical entity state.
    /// Deterministic across runs with the same entity set — useful for
    /// integrity verification on late-join snapshots.
    pub fn compute_checksum(&self) -> u32 {
        let mut hash: u32 = 0x811c9dc5;
        // Iterate canonical entities only (shadows are derived).
        // Sort keys for deterministic ordering.
        let mut keys: Vec<(u32, u64)> = Vec::with_capacity(self.state.entities.len());
        for k in self.state.entities.keys().copied() {
            if !self.is_shadow(k.0, k.1) {
                keys.push(k);
            }
        }
        keys.sort();
        for key in &keys {
            if let Some(track) = self.state.entities.get(key) {
                // Hash canonical entity identity + position + zone
                hash = fnv_hash_u32(hash, key.0);
                hash = fnv_hash_u64(hash, key.1);
                hash = fnv_hash_f32(hash, track.position.x);
                hash = fnv_hash_f32(hash, track.position.y);
                hash = fnv_hash_f32(hash, track.confidence);
                if let Some(ref z) = track.current_zone {
                    for &b in z.as_bytes() {
                        hash ^= b as u32;
                        hash = hash.wrapping_mul(0x01000193);
                    }
                }
                hash ^= u32::MAX; // sentinel between entities
                hash = hash.wrapping_mul(0x01000193);
            }
        }
        hash
    }

    /// Returns true if this entity is a shadow (correlated to a different canonical).
    pub fn is_shadow(&self, source_id: u32, track_id: u64) -> bool {
        matches!(
            self.correlation_map.get(&(source_id, track_id)),
            Some(&canonical) if canonical != (source_id, track_id)
        )
    }

    /// Number of active entity tracks (canonical + shadow).
    pub fn entity_count(&self) -> usize {
        self.state.entities.len()
    }

    /// Number of registered zones.
    pub fn zone_count(&self) -> usize {
        self.state.zones.len()
    }

    /// Apply affine transform (if configured) to a point, returning common-space coords.
    fn apply_affine(&self, source_id: u32, x: f32, y: f32) -> (f32, f32) {
        match self.affine_by_source.get(&source_id) {
            Some(Some(affine)) => {
                let [a, b, c, d, tx, ty] = *affine;
                (a * x + b * y + tx, c * x + d * y + ty)
            }
            _ => (x, y),
        }
    }

    /// Run multi-stream entity correlation after all per-source entity batches.
    ///
    /// Pairs up entities from different source_ids using center-point distance
    /// (in common coordinates after affine transform). Closer than
    /// `match_distance` + matching class_id becomes merged. The
    /// higher-confidence entity becomes canonical; lower-confidence becomes
    /// shadow. Shadows are suppressed from publishing by `is_shadow()` — only
    /// canonical entities emit zone and lifecycle events.
    ///
    /// Algorithm: greedy first-fit, O(n²). NOT a globally optimal assignment
    /// (Hungarian). This is intentional — multi-camera overlap zones are sparse
    /// (≤3 sources, ≤4 entities in overlap). The first entity scanned claims
    /// its closest neighbor; any entity left unpaired after one pass is
    /// considered canonical. A global optimum would require O(n³) and is not
    /// justified for the expected spatial sparsity of this domain.
    ///
    /// No-op when correlation is disabled or no CorrelationConfig is set.
    pub fn process_correlate(&mut self) {
        let cc = match &self.correlation_config {
            Some(c) if c.enabled => c,
            _ => return,
        };

        // Collect all active entity positions + class_ids + confidences
        let mut entities: Vec<_> = Vec::with_capacity(self.state.entities.len());
        for (&(sid, tid), track) in &self.state.entities {
            let (cx, cy) = self.apply_affine(sid, track.position.x, track.position.y);
            entities.push((sid, tid, cx, cy, track.class_id, track.confidence));
        }

        let match_dist_sq = cc.match_distance * cc.match_distance;
        let mut new_map: HashMap<(u32, u64), (u32, u64)> =
            HashMap::with_capacity(self.state.entities.len());

        // O(n²) pairwise — fine for ≤ 256 entities. At scale, a spatial index
        // (grid or kd-tree) is warranted.
        let entities_with_keys: Vec<_> = entities.iter().enumerate().collect();
        for &(i, &(sid_a, tid_a, ax, ay, a_class, a_conf)) in &entities_with_keys {
            let key_a = (sid_a, tid_a);
            if new_map.contains_key(&key_a) {
                continue;
            }

            // Find the best match (minimum distance) within threshold.
            // When confidences are equal, use deterministic tiebreaker:
            // lexicographic (source_id, track_id) — smaller wins.
            let mut best: Option<(f32, u32, u64, u32, u64, f32)> = None;
            // (dist_sq, b_sid, b_tid, b_sid_canonical, b_tid_canonical, b_conf)

            for &(j, &(sid_b, tid_b, bx, by, b_class, b_conf)) in &entities_with_keys {
                if i == j { continue; }
                if sid_a == sid_b { continue; }
                if new_map.contains_key(&(sid_b, tid_b)) { continue; }
                if a_class != b_class { continue; }
                let dx = ax - bx;
                let dy = ay - by;
                let dist_sq = dx * dx + dy * dy;
                if dist_sq >= match_dist_sq { continue; }

                let is_better = match best {
                    None => true,
                    Some((best_dist_sq, _, _, _, _, _)) => dist_sq < best_dist_sq,
                };
                if is_better {
                    best = Some((dist_sq, sid_b, tid_b, sid_b, tid_b, b_conf));
                }
            }

            if let Some((dist_sq, _, _, b_sid, b_tid, b_conf)) = best {
                let key_b = (b_sid, b_tid);
                // Deterministic tiebreaker when confidence equal
                let a_is_canonical = if (a_conf - b_conf).abs() < f32::EPSILON {
                    key_a < key_b
                } else {
                    a_conf > b_conf
                };

                if a_is_canonical {
                    new_map.insert(key_a, key_a);
                    new_map.insert(key_b, key_a);
                    tracing::debug!(
                        sid_a, tid_a, sid_b = b_sid, tid_b = b_tid,
                        conf_a = a_conf, conf_b = b_conf,
                        dist = dist_sq.sqrt(),
                        "entity correlated"
                    );
                } else {
                    new_map.insert(key_a, key_b);
                    new_map.insert(key_b, key_b);
                    tracing::debug!(
                        sid_a, tid_a, sid_b = b_sid, tid_b = b_tid,
                        conf_a = a_conf, conf_b = b_conf,
                        dist = dist_sq.sqrt(),
                        "entity correlated (reversed)"
                    );
                }
            } else {
                // No match found — mark as canonical
                new_map.insert(key_a, key_a);
            }
        }

        // Report broken correlations
        for (&shadow, &prev_canonical) in &self.correlation_map {
            if shadow == prev_canonical { continue; }
            let still_correlated = new_map.get(&shadow).is_some_and(|&c| c == prev_canonical);
            if !still_correlated {
                tracing::info!(
                    shadow_sid = shadow.0, shadow_tid = shadow.1,
                    canonical_sid = prev_canonical.0, canonical_tid = prev_canonical.1,
                    "entity correlation broken"
                );
            }
        }

        self.correlation_map = new_map;
    }

    /// Feed one /Scene frame into the engine. Updates zone occupancy and entity roles.
    pub fn process_scene(&mut self, source_id: u32, scene: &SceneMsgV1, shadow_keys: &std::collections::HashSet<(u32, u64)>, now: Instant) -> Vec<WorldEngineEvent> {
        let mut events = Vec::new();

        // Compute dt from message timestamps (not wall-clock), avoids dependency on frame rate.
        // Per-source: each camera has its own hardware clock — timestamps are not
        // synchronized across devices. Using a global last_ts would mix clocks.
        let prev_ts = self.last_scene_timestamp_ns.get(&source_id).copied().unwrap_or(0);
        let dt_secs = if prev_ts > 0 && scene.timestamp_ns > prev_ts {
            let raw_dt = (scene.timestamp_ns - prev_ts) as f64 / 1_000_000_000.0;
            if raw_dt > 0.0 && raw_dt < 10.0 {
                raw_dt
            } else {
                0.0 // discontinuity — don't accumulate spurious dwell time
            }
        } else {
            0.0 // first frame from this source
        };
        self.last_scene_timestamp_ns.insert(source_id, scene.timestamp_ns);

        // Update entity roles from SceneMsgV1. SceneEntityV1 carries role + zone membership.
        for i in 0..scene.entity_count.min(mana_types::scene_msg::MAX_SCENE_ENTITIES as u32) as usize {
            let se = &scene.entities[i];
            if se.track_id == 0 {
                continue;
            }
            // Look up entity by (source_id, track_id) — globally unique key.
            // In a single-stream pipeline all entities share the same source_id.
            let key = (source_id, se.track_id);
            if let Some(track) = self.state.entities.get_mut(&key) {
                // Shadow entities: still update per-source state (role, zone) for
                // confidence tracking, but do NOT mutate ZoneState or emit events
                // — the canonical entity is authoritative.
                let is_shadow = shadow_keys.contains(&(source_id, se.track_id));

                let old_role = track.role;
                track.role = se.role;

                // line_side: 0=None, 1=left, 2=right
                let ls = match se.line_side {
                    0 => None,
                    1 => Some(0u8),
                    2 => Some(1u8),
                    _ => None,
                };
                track.line_side = ls;

                let new_zone = if se.zone_count > 0 {
                    let idx = se.zone_indices[0] as usize;
                    self.index_to_zone.get(idx).cloned().or_else(|| {
                        tracing::warn!(
                            zone_index = idx,
                            max = self.index_to_zone.len(),
                            "scene reports zone index out of range — config mismatch"
                        );
                        None
                    })
                } else {
                    None
                };
                let zone_changed = track.current_zone.as_deref() != new_zone.as_deref();

                if is_shadow {
                    // Update current_zone for per-source tracking but emit nothing.
                    if zone_changed {
                        track.current_zone = new_zone;
                    }
                    continue;
                }

                // Zone occupancy events
                if zone_changed {
                    // Entity left previous zone — clone needed because we mutate
                    // track.current_zone below. Zone changes are rare (< 1/min)
                    // so this allocation is not in the steady-state hot path.
                    let prev_zone = track.current_zone.clone();
                    track.current_zone = new_zone;

                    if let Some(ref prev_name) = prev_zone {
                        if let Some(z) = self.state.zones.get_mut(prev_name) {
                            let dwell = z.dwell_time.as_secs_f32();
                            z.occupied = false;
                            z.dwell_time = std::time::Duration::ZERO;
                            z.last_exit = Some(now);
                            if let Some(zone_idx) = self.zone_index.get(prev_name) {
                                events.push(WorldEngineEvent::ZoneVacated {
                                    zone_index: *zone_idx,
                                    track_id: se.track_id,
                                    dwell_time_secs: dwell,
                                });
                            } else {
                                tracing::warn!(
                                    zone = %prev_name,
                                    "ZoneVacated: zone in state but not in index — invariant broken"
                                );
                            }
                        }
                    }
                    // Entity entered new zone
                    if let Some(ref cur) = track.current_zone {
                        if let Some(z) = self.state.zones.get_mut(cur) {
                            z.occupied = true;
                            z.occupant = Some((track.source_id, se.track_id));
                            z.last_entry = Some(now);
                            z.dwell_time = std::time::Duration::ZERO;
                            if let Some(zone_idx) = self.zone_index.get(cur) {
                                events.push(WorldEngineEvent::ZoneOccupied {
                                    zone_index: *zone_idx,
                                    track_id: se.track_id,
                                    dwell_time_secs: 0.0,
                                });
                            } else {
                                tracing::warn!(
                                    zone = %cur,
                                    "ZoneOccupied: zone in state but not in index — invariant broken"
                                );
                            }
                        }
                    }
                } else if let Some(ref cur) = track.current_zone {
                    // Still in same zone — accumulate dwell_time from message timestamps.
                    // Only if this entity is still the registered occupant (guard against
                    // zone state drift from stale scene messages).
                    if let Some(z) = self.state.zones.get_mut(cur) {
                        if z.occupant == Some((track.source_id, track.track_id)) {
                            z.dwell_time += std::time::Duration::from_secs_f64(dt_secs);
                        }
                    }
                }

                // Emit EntityUpdated if role changed
                if track.role != old_role {
                    let zone_idx = track.current_zone.as_ref()
                        .map_or(Some(0), |z| {
                            self.zone_index.get(z).copied()
                        });
                    if let Some(zone_idx) = zone_idx {
                        events.push(WorldEngineEvent::EntityUpdated {
                            source_id,
                            track_id: se.track_id,
                            x: track.position.x, y: track.position.y,
                            vx: track.velocity.vx, vy: track.velocity.vy,
                            confidence: track.confidence,
                            zone_index: zone_idx,
                            role: track.role,
                            source_timestamp_ns: scene.timestamp_ns,
                        });
                    }
                }
            }
        }

        self.state.last_update = now;
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_entity(track_id: u64, cx: f32, cy: f32, conf: f32) -> EntityV1 {
        EntityV1 {
            track_id,
            cx, cy,
            w: 100.0, h: 200.0,
            confidence: conf,
            vx: 0.0, vy: 0.0,
            class_id: 0,
            ..Default::default()
        }
    }

    /// Convenience: process one batch + decay in a single call (for single-source tests).
    fn process_single_source(engine: &mut WorldEngine, source_id: u32, entities: &[EntityV1]) -> Vec<WorldEngineEvent> {
        let now = Instant::now();
        let mut seen = std::collections::HashSet::new();
        let sk = engine.shadow_keys();
        let mut events = engine.process_entity_batch(source_id, entities, &mut seen, &sk, now);
        events.extend(engine.decay_missed_entities(&seen, &sk, now));
        events
    }

    /// Process multiple batches across sources, then decay once (for multi-source tests).
    fn process_multi_source(
        engine: &mut WorldEngine,
        batches: &[(u32, &[EntityV1])],
    ) -> Vec<WorldEngineEvent> {
        let now = Instant::now();
        let mut seen = std::collections::HashSet::new();
        let sk = engine.shadow_keys();
        let mut events = Vec::new();
        for &(sid, entities) in batches {
            events.extend(engine.process_entity_batch(sid, entities, &mut seen, &sk, now));
        }
        events.extend(engine.decay_missed_entities(&seen, &sk, now));
        events
    }

    #[test]
    fn engine_creates_entity_on_first_sighting() {
        let mut engine = WorldEngine::new(EngineConfig::default(), &[]);
        let entities = vec![make_entity(1, 100.0, 200.0, 0.95)];
        let events = process_single_source(&mut engine, 42, &entities);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], WorldEngineEvent::EntityAdded { .. }));
        assert!(engine.state.entities.contains_key(&(42, 1)));
    }

    #[test]
    fn engine_updates_existing_entity() {
        let mut engine = WorldEngine::new(EngineConfig::default(), &[]);
        let e1 = vec![make_entity(1, 100.0, 200.0, 0.95)];
        process_single_source(&mut engine, 42, &e1);
        let e2 = vec![make_entity(1, 150.0, 250.0, 0.90)];
        let events = process_single_source(&mut engine, 42, &e2);
        assert!(events.iter().any(|e| matches!(e, WorldEngineEvent::EntityUpdated { .. })));
        let track = engine.state.entities.get(&(42, 1)).unwrap();
        assert_eq!(track.position.x, 150.0);
        assert_eq!(track.position.y, 250.0);
        assert_eq!(track.status, TrackStatus::Confirmed);
    }

    #[test]
    fn confidence_decays_for_missing_entities() {
        let config = EngineConfig { lost_grace_secs: 0.0, ..Default::default() };
        let mut engine = WorldEngine::new(config, &[]);
        process_single_source(&mut engine, 42, &[make_entity(1, 0.0, 0.0, 0.95)]);

        let mut removed = false;
        for _ in 0..50 {
            let events = process_single_source(&mut engine, 42, &[]);
            if events.iter().any(|e| matches!(e, WorldEngineEvent::EntityRemoved { .. })) {
                removed = true;
                break;
            }
        }
        assert!(removed, "entity should be removed after enough missed frames");
    }

    #[test]
    fn zone_vacated_on_entity_removed() {
        let config = EngineConfig { lost_grace_secs: 0.0, ..Default::default() };
        let mut engine = WorldEngine::new(config, &["bed".into()]);

        process_single_source(&mut engine, 42, &[make_entity(7, 100.0, 200.0, 0.95)]);
        let mut scene = SceneMsgV1 { entity_count: 1, ..Default::default() };
        scene.entities[0].track_id = 7;
        scene.entities[0].zone_count = 1;
        scene.entities[0].zone_indices[0] = 0;
        engine.process_scene(42, &scene, &std::collections::HashSet::new(), Instant::now());

        assert!(engine.state.zones["bed"].occupied);

        let mut vacated = false;
        let mut removed = false;
        for _ in 0..50 {
            let events = process_single_source(&mut engine, 42, &[]);
            vacated = vacated || events.iter().any(|e| matches!(e, WorldEngineEvent::ZoneVacated { .. }));
            removed = removed || events.iter().any(|e| matches!(e, WorldEngineEvent::EntityRemoved { .. }));
        }
        assert!(vacated, "zone should be vacated when entity is Lost");
        assert!(removed, "entity should be removed after grace period");
        assert!(!engine.state.zones["bed"].occupied, "bed should no longer be occupied");
    }

    #[test]
    fn entity_updated_not_emitted_on_tiny_move() {
        let mut engine = WorldEngine::new(EngineConfig::default(), &[]);
        process_single_source(&mut engine, 42, &[make_entity(1, 100.0, 200.0, 0.95)]);
        let e2 = vec![make_entity(1, 100.001, 200.0, 0.95)];
        let events = process_single_source(&mut engine, 42, &e2);
        assert!(!events.iter().any(|e| matches!(e, WorldEngineEvent::EntityUpdated { .. })),
            "tiny move should not emit EntityUpdated");
    }

    #[test]
    fn entity_updated_emitted_on_big_move() {
        let mut engine = WorldEngine::new(EngineConfig::default(), &[]);
        process_single_source(&mut engine, 42, &[make_entity(1, 100.0, 200.0, 0.95)]);
        let e2 = vec![make_entity(1, 150.0, 200.0, 0.95)];
        let events = process_single_source(&mut engine, 42, &e2);
        assert!(events.iter().any(|e| matches!(e, WorldEngineEvent::EntityUpdated { .. })),
            "big move should emit EntityUpdated");
    }

    // ── Multi-stream correlation tests ──────────────────────

    fn make_correlation_config(match_distance: f32, streams: Vec<StreamConfig>) -> CorrelationConfig {
        CorrelationConfig { enabled: true, match_distance, streams }
    }

    fn stream_cfg(source_id: u32) -> StreamConfig {
        StreamConfig { source_id, affine: None }
    }

    #[test]
    fn correlate_matches_nearby_entities() {
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        // Single tick — decay is fair across sources
        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 110.0, 205.0, 0.8)][..]),
        ]);
        engine.process_correlate();

        // (10, 1) canonical (higher confidence), (20, 2) shadow
        assert!(!engine.is_shadow(10, 1));
        assert!(engine.is_shadow(20, 2));
    }

    #[test]
    fn correlate_does_not_match_distant_entities() {
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 500.0, 500.0, 0.8)][..]),
        ]);
        engine.process_correlate();

        assert!(!engine.is_shadow(10, 1));
        assert!(!engine.is_shadow(20, 2));
    }

    #[test]
    fn correlate_does_not_match_different_class() {
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        let mut e = make_entity(2, 105.0, 205.0, 0.8);
        e.class_id = 1;
        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[e][..]),
        ]);
        engine.process_correlate();

        assert!(!engine.is_shadow(10, 1));
        assert!(!engine.is_shadow(20, 2));
    }

    #[test]
    fn correlate_best_match_wins_over_first_seen() {
        // Entity A is close to both B (10 px) and C (5 px). Best-match
        // should pair A with C (the closest one), regardless of iteration order.
        let cc = make_correlation_config(50.0, vec![
            stream_cfg(10), stream_cfg(20), stream_cfg(30),
        ]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),   // A
            (20, &[make_entity(2, 110.0, 205.0, 0.8)][..]),   // B: ~11 px from A
            (30, &[make_entity(3, 103.0, 202.0, 0.7)][..]),   // C: ~3.6 px from A
        ]);
        engine.process_correlate();

        // A should match with C (closest), B should NOT be shadow of A
        assert!(engine.is_shadow(30, 3), "C should be shadow of A (closest match)");
        // B is not matched at all — A already paired with C
    }

    #[test]
    fn correlate_deterministic_tiebreaker() {
        // Two entities with identical confidence — (source_id, track_id)
        // determines who becomes canonical (lexicographic: smaller wins).
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(5, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(5, 105.0, 205.0, 0.9)][..]),
        ]);
        engine.process_correlate();

        // (10, 5) < (20, 5) lexicographically → (10,5) wins
        assert!(!engine.is_shadow(10, 5));
        assert!(engine.is_shadow(20, 5));
    }

    #[test]
    fn correlate_noop_when_disabled() {
        let mut cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        cc.enabled = false;
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 105.0, 205.0, 0.8)][..]),
        ]);
        engine.process_correlate();

        assert!(!engine.is_shadow(10, 1));
        assert!(!engine.is_shadow(20, 2));
    }

    #[test]
    fn correlate_noop_single_source() {
        let cc = make_correlation_config(50.0, vec![stream_cfg(42)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        process_single_source(&mut engine, 42, &[
            make_entity(1, 100.0, 200.0, 0.9),
            make_entity(2, 105.0, 205.0, 0.8),
        ]);
        engine.process_correlate();

        assert!(!engine.is_shadow(42, 1));
        assert!(!engine.is_shadow(42, 2));
    }

    #[test]
    fn shadow_suppresses_entity_updated() {
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        // Establish correlation in one tick
        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 110.0, 205.0, 0.8)][..]),
        ]);
        engine.process_correlate();
        // (20,2) is shadow of (10,1)

        // Move the shadow — EntityUpdated suppressed
        let events = process_single_source(&mut engine, 20, &[make_entity(2, 200.0, 300.0, 0.8)]);
        assert!(!events.iter().any(|e| matches!(e, WorldEngineEvent::EntityUpdated { .. })),
            "shadow entity should not emit EntityUpdated");

        // Move the canonical — EntityUpdated fires
        let events = process_single_source(&mut engine, 10, &[make_entity(1, 200.0, 300.0, 0.9)]);
        assert!(events.iter().any(|e| matches!(e, WorldEngineEvent::EntityUpdated { .. })),
            "canonical entity should emit EntityUpdated on move");
    }

    #[test]
    fn shadow_suppresses_zone_events_in_process_scene() {
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &["bed".into()], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 110.0, 205.0, 0.8)][..]),
        ]);
        engine.process_correlate();

        // Shadow enters bed — suppressed
        let mut scene = SceneMsgV1 { entity_count: 1, ..Default::default() };
        scene.entities[0].track_id = 2;
        scene.entities[0].zone_count = 1;
        scene.entities[0].zone_indices[0] = 0;
        let sk = engine.shadow_keys();
        let now = Instant::now();
        let events = engine.process_scene(20, &scene, &sk, now);
        assert!(!events.iter().any(|e| matches!(e, WorldEngineEvent::ZoneOccupied { .. })),
            "shadow entity zone events should be suppressed");

        // Canonical enters bed — fires
        scene.entities[0].track_id = 1;
        let events = engine.process_scene(10, &scene, &sk, now);
        assert!(events.iter().any(|e| matches!(e, WorldEngineEvent::ZoneOccupied { .. })),
            "canonical entity should emit zone events");
    }

    #[test]
    fn shadow_entity_moved_suppresses_entity_removed() {
        let config = EngineConfig { lost_grace_secs: 0.0, ..Default::default() };
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            config, &[], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 110.0, 205.0, 0.8)][..]),
        ]);
        engine.process_correlate();

        let mut shadow_removed_event = false;
        for _ in 0..50 {
            // Canonical stays alive; shadow misses frames
            process_multi_source(&mut engine, &[
                (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
                (20, &[][..]),
            ]);
            let decay_events = {
                let now = Instant::now();
                let sk = engine.shadow_keys();
                engine.decay_missed_entities(&std::collections::HashSet::new(), &sk, now)
            };
            if decay_events.iter().any(|e| matches!(e, WorldEngineEvent::EntityRemoved { .. })) {
                shadow_removed_event = true;
                break;
            }
            engine.process_correlate();
        }
        assert!(!shadow_removed_event,
            "shadow entity going Lost should not emit EntityRemoved");
    }

    #[test]
    fn broken_correlation_restores_independence() {
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 110.0, 205.0, 0.8)][..]),
        ]);
        engine.process_correlate();
        assert!(engine.is_shadow(20, 2));

        // Canonical moves far away → correlation breaks
        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 500.0, 500.0, 0.9)][..]),
            (20, &[make_entity(2, 110.0, 205.0, 0.8)][..]),
        ]);
        engine.process_correlate();

        assert!(!engine.is_shadow(10, 1));
        assert!(!engine.is_shadow(20, 2));
    }

    #[test]
    fn affine_transform_applied_for_correlation() {
        let cc = CorrelationConfig {
            enabled: true,
            match_distance: 30.0,
            streams: vec![
                StreamConfig { source_id: 10, affine: None },
                StreamConfig { source_id: 20, affine: Some([1.0, 0.0, 0.0, 1.0, -100.0, -50.0]) },
            ],
        };
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        // Source 20 raw (200,250) → after affine (x-100,y-50) → (100,200) = source 10 pos
        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.9)][..]),
            (20, &[make_entity(2, 200.0, 250.0, 0.8)][..]),
        ]);
        engine.process_correlate();

        assert!(engine.is_shadow(20, 2), "should match after affine correction");
        assert!(!engine.is_shadow(10, 1));
    }

    #[test]
    fn single_stream_default_no_correlation() {
        let mut engine = WorldEngine::new(EngineConfig::default(), &[]);
        process_single_source(&mut engine, 42, &[make_entity(1, 100.0, 200.0, 0.9)]);
        engine.process_correlate();

        assert!(!engine.is_shadow(42, 1));
        assert!(engine.correlation_map.is_empty());
        // Canary: new() must NEVER auto-detect or enable correlation.
        // If this fails, the constructor contract has changed silently.
        assert!(!engine.is_shadow(42, 1), "new() must never create shadows");
    }

    #[test]
    fn decay_is_fair_across_sources() {
        // After one tick with both sources reporting, both entities should
        // have exactly the same confidence (no cross-decay bias).
        let cc = make_correlation_config(50.0, vec![stream_cfg(10), stream_cfg(20)]);
        let mut engine = WorldEngine::new_with_correlation(
            EngineConfig::default(), &[], Some(cc),
        );

        process_multi_source(&mut engine, &[
            (10, &[make_entity(1, 100.0, 200.0, 0.95)][..]),
            (20, &[make_entity(2, 110.0, 205.0, 0.95)][..]),
        ]);

        let t1 = engine.state.entities.get(&(10, 1)).unwrap();
        let t2 = engine.state.entities.get(&(20, 2)).unwrap();
        assert!((t1.confidence - t2.confidence).abs() < f32::EPSILON,
            "cross-source decay should be symmetric: c1={}, c2={}", t1.confidence, t2.confidence);
        assert_eq!(t1.missed_frames, 0);
        assert_eq!(t2.missed_frames, 0);
    }
}
