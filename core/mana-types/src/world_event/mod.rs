// mana-types/src/world_event/ — World model wire format (BC-002, ADR-011)
// =========================================================================
//
// WorldEventV1 is the wire format published on the /World topic by the
// mana-world crate. It carries retained-state transitions: entity lifecycle
// events (added/updated/removed), zone occupancy changes, and periodic
// world snapshots.
//
// Tagged-union wire format, mirroring SceneEventV1 ([`crate::event`]):
//   [`wire`]    — WorldEventType discriminant, the payload union, WorldEventV1.
//   [`payload`] — the six 32-byte payload variant structs + EntityRemovedReason.
//
// This module is the facade: all public types are re-exported here so callers
// keep using `mana_types::world_event::WorldEventV1` etc.

mod payload;
mod wire;

pub use payload::*;
pub use wire::*;

#[cfg(test)]
mod tests;
