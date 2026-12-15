#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
    )
)]
#![cfg_attr(not(test), deny(clippy::print_stdout))]

//! Single-device Qwen4 text package. GPU execution and scheduling belong to Makos.
pub mod config;
pub mod manifest;
mod ops;
mod plan;
mod ple;
pub mod state;
mod steps;
mod weights;

pub use config::{Qwen4Config, RuntimeOptions};
use makos::VerifyErrors;
use makos::model::{
    Capabilities, ModelPackage, ServingBindings, StepBatch, StepDispatch, StepInputs,
};
use makos::step::{StepGraph, verify};
use makos::weights::WeightBindings;
pub use manifest::KernelManifest;
use std::sync::Mutex;

pub struct Qwen4ModelPackage {
    config: Qwen4Config,
    history: Mutex<ple::SlotHistory>,
    graph: StepGraph,
    bindings: WeightBindings,
}

impl Qwen4ModelPackage {
    pub fn try_new(config: Qwen4Config, manifest: &KernelManifest) -> Result<Self, VerifyErrors> {
        config.validate()?;
        let (graph, bindings) = steps::build(config.runtime, manifest)?;
        let verified = verify(graph)?;
        bindings.validate_against_graph(&verified)?;
        Ok(Self {
            config,
            history: Mutex::default(),
            graph: verified.into_inner(),
            bindings,
        })
    }
}

impl ModelPackage for Qwen4ModelPackage {
    fn package_id(&self) -> &str {
        env!("CARGO_PKG_NAME")
    }
    fn capabilities(&self) -> Capabilities {
        self.config.capabilities()
    }
    fn serving_bindings(&self) -> ServingBindings {
        plan::bindings()
    }
    fn weight_bindings(&self) -> WeightBindings {
        self.bindings.clone()
    }
    fn reference_graph(&self) -> StepGraph {
        self.graph.clone()
    }
    fn plan_step(&self, batch: &StepBatch, out: &mut StepInputs) -> StepDispatch {
        plan::plan_step(&self.config, &self.history, batch, out)
    }
}
