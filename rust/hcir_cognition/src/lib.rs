//! Pure-Rust M4/R3 integrated cognitive domain layer (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub mod fuzzy;
pub mod integrated;
pub mod learning;
pub mod planning;

pub use fuzzy::{apply_hedge, fuzzy_and, fuzzy_or, validate_grade, Hedge, TNorm};
pub use integrated::{IntegratedError, IntegratedReceipt, IntegratedRequest, IntegratedRuntime};
pub use learning::{induce_repeated_skills, InducedSkill};
pub use planning::{validate_and_order_plan, PlanError, PlanStep};
