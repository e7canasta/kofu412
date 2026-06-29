// mana-inference — assembly crate for the unified inference engine.
// ==================================================================
// Exposes the driver-model registration table (`factory`) so both the live bus
// binary (`mana-inference`) and the offline tester (`mana-inference-standalone`)
// mount the SAME (Driver, Dialect) from the SAME table.
#![forbid(unsafe_code)]

pub mod factory;
