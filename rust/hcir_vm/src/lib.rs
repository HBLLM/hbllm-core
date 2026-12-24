//! Pure-Rust M3/R2 ISA v2 register-unification VM, bounded `CallStack`,
//! allowlisted syscall router, and idempotent end-to-end `TurnEngine`
//! (zero Python, zero PyO3, zero `unsafe`).

#![forbid(unsafe_code)]

pub mod registers;
pub mod turn;
pub mod vm;

pub use registers::{CallFrame, CallStack, RegisterFile};
pub use turn::{
    ActionStatus, MemoryUpdate, SensorObservation, TurnEngine, TurnError, TurnRequest, TurnResponse,
};
pub use vm::{DenyAllSyscalls, HcirVm, SyscallRouter, TraceStep, VmConfig, VmError, VmResult};
