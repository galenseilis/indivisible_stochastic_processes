#![allow(clippy::needless_range_loop)]
//! # Indivisible Stochastic Processes
//!
//! Small Rust primitives for **indivisible (unistochastic) stochastic processes**
//! (Barandes-style), with support for fitting, sampling, indivisibility scores,
//! labeled parameter traces, and JSON persistence via `serde`.
//!
//! ## Model
//!
//! The core kernel is generated from a Hermitian matrix `H`:
//!
//! ```text
//! Gamma_{ij}(t) = |<i| exp(-i * H * t) |j>|^2
//! ```
//!
//! `Gamma(t)` is a valid stochastic matrix for each `t`, but it is not required to
//! satisfy Chapman–Kolmogorov composition (`Gamma(t1+t2) = Gamma(t2) * Gamma(t1)`).
//! A nonzero violation indicates indivisibility / non-Markovianity. Dynamics are
//! interpreted as conditioned at *division events*.
//!
//! ## Four implementations (time × state)
//!
//! - [`DiscreteTimeDiscreteStateProcess`] — integer steps `k`, discrete observed states.
//! - [`DiscreteTimeContinuousStateProcess`] — integer steps `k`, real-valued observations
//!   (indivisible latent-mode Gaussian mixture).
//! - [`ContinuousTimeDiscreteStateProcess`] — real-valued `dt`, discrete observed states.
//! - [`ContinuousTimeContinuousStateProcess`] — real-valued `dt`, real-valued observations
//!   (indivisible latent-mode Gaussian mixture).
//!
//! ## Example (continuous-time, discrete-state)
//!
//! ```rust
//! use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};
//!
//! let mut model = ContinuousTimeDiscreteStateProcess::random(2, 0.4, &mut Rng::new(1));
//! let data = vec![
//!     ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 },
//!     ContinuousTimeTransitionObservation { from_state: 1, dt: 0.5, to_state: 0 },
//!     ContinuousTimeTransitionObservation { from_state: 0, dt: 1.0, to_state: 0 },
//! ];
//! let ll = model.fit(&data, 10, 0.05, 0);
//! assert!(ll.is_finite());
//! let path = model.sample_trajectory(0, &[0.5, 1.0, 1.5], &mut Rng::new(2));
//! assert_eq!(path.len(), 4);
//! ```
//!
//! ## Save / load
//!
//! All model types support JSON serialization via `save_json` / `load_json`.
//!
//! ## Fitting traces
//!
//! `fit_with_trace` returns a [`FitTrace`] containing the likelihood history and
//! a labeled parameter history. Epoch `0` holds the parameters before any update.
//!

//! ## CLI
//!
//! The `indivisible` binary provides demo/fit commands for all four process variants and
//! a toy indivisible language model. Run `indivisible help` for details.

pub mod complex;
pub mod io;
pub mod language;
pub mod process;
pub mod rng;
pub mod training;

pub use io::ModelIoError;
pub use language::{IndivisibleLanguageModel, Vocab};
pub use process::{
    ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess,
    ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation,
    DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess,
    DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation,
};
pub use rng::Rng;
pub use training::{
    hermitian_param_labels, FitTrace, ParameterHistory, ParameterRecord, TrainingHistory,
    TrainingRecord,
};
