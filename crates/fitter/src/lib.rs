//! Offline stepwise voice-fitting pipeline (`REQ-04`, `REQ-05`).
//!
//! Isolated from `ms_engine` and `ms_server` so SBC runtime binaries remain minimal.

pub mod align;
pub mod corpus;
pub mod error;
