// mana-types/src/event/ — Clinical scene events (domain + iceoryx2 wire format)
// =============================================================================
//
// Two layers:
//   Layer 1 ([`domain`]): Concrete domain events (DDD/Vernon approved)
//     PatientInBed, PatientLeftBed, etc. — typed, each with its own data.
//     Used internally by mana-scene for business logic.
//
//   Layer 2 ([`wire`]): SceneEventV1 — Tagged union wire format for iceoryx2
//     Single #[repr(C)] type published on the "SceneEvent" service.
//     Contains discriminant + variant-specific data. Consumers match on
//     event_type and read the appropriate payload.
//
// [`convert`] holds the one-way domain → wire conversion mana-scene runs at
// publish time. The domain code never touches SceneEventV1 directly.
//
// This module is the facade: all public types are re-exported here so callers
// keep using `mana_types::event::SceneEventV1` etc. regardless of which
// submodule defines them.

mod convert;
mod domain;
mod wire;

pub use domain::*;
pub use wire::*;

#[cfg(all(test, feature = "std"))]
mod tests;
