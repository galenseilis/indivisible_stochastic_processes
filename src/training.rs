use crate::io::{load_json, save_json, ModelIoError};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Labels for the independent parameters of an `n x n` Hermitian generator.
///
/// The order matches the Hermitian generator block inside `get_params` on
/// every process and language model: the `n` real diagonal entries first,
/// followed by the real and imaginary parts of each upper-triangular
/// off-diagonal pair. The imaginary parts of the diagonal are fixed at zero
/// and are not free parameters.
pub fn hermitian_param_labels(n: usize) -> Vec<String> {
    let mut labels = Vec::with_capacity(n * n);
    for i in 0..n {
        labels.push(format!("h_re_{i}_{i}"));
    }
    for i in 0..n {
        for j in (i + 1)..n {
            labels.push(format!("h_re_{i}_{j}"));
            labels.push(format!("h_im_{i}_{j}"));
        }
    }
    labels
}

/// One recorded training step/epoch.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct TrainingRecord {
    pub epoch: usize,
    pub mean_log_likelihood: f64,
}

/// Training history captured during fitting.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct TrainingHistory {
    pub records: Vec<TrainingRecord>,
}

impl TrainingHistory {
    pub fn new() -> Self {
        Self {
            records: Vec::new(),
        }
    }

    pub fn push(&mut self, epoch: usize, mean_log_likelihood: f64) {
        self.records.push(TrainingRecord {
            epoch,
            mean_log_likelihood,
        });
    }

    pub fn final_log_likelihood(&self) -> Option<f64> {
        self.records.last().map(|r| r.mean_log_likelihood)
    }

    /// Save history as pretty JSON.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), ModelIoError> {
        save_json(self, path)
    }

    /// Load history from JSON.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, ModelIoError> {
        load_json(path)
    }
}

/// Parameter vector at one training epoch.
///
/// Epoch `0` holds the parameters before any update is applied. Later epochs
/// hold the parameters after that epoch's update.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ParameterRecord {
    pub epoch: usize,
    pub params: Vec<f64>,
}

/// Labeled parameter history captured by `fit_with_trace`.
///
/// `labels` describes the order of every `params` vector. The records align
/// one-to-one with [`TrainingHistory`] records produced by the same fit:
/// both start at epoch `0` and contain one record per epoch.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ParameterHistory {
    pub labels: Vec<String>,
    pub records: Vec<ParameterRecord>,
}

impl ParameterHistory {
    pub fn new(labels: Vec<String>) -> Self {
        Self {
            labels,
            records: Vec::new(),
        }
    }

    pub fn push(&mut self, epoch: usize, params: Vec<f64>) {
        assert_eq!(
            params.len(),
            self.labels.len(),
            "parameter record has {} values but {} labels",
            params.len(),
            self.labels.len()
        );
        self.records.push(ParameterRecord { epoch, params });
    }

    /// Parameters recorded at `epoch`, if that epoch was captured.
    pub fn params_at(&self, epoch: usize) -> Option<&[f64]> {
        self.records
            .iter()
            .find(|r| r.epoch == epoch)
            .map(|r| r.params.as_slice())
    }

    /// Parameters after the final epoch.
    pub fn final_params(&self) -> Option<&[f64]> {
        self.records.last().map(|r| r.params.as_slice())
    }

    /// Save parameter history as pretty JSON.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), ModelIoError> {
        save_json(self, path)
    }

    /// Load parameter history from JSON.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, ModelIoError> {
        load_json(path)
    }
}

/// Likelihood history and labeled parameter history from one fit.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct FitTrace {
    pub history: TrainingHistory,
    pub parameters: ParameterHistory,
}

impl FitTrace {
    pub fn new(history: TrainingHistory, parameters: ParameterHistory) -> Self {
        Self {
            history,
            parameters,
        }
    }

    pub fn final_log_likelihood(&self) -> Option<f64> {
        self.history.final_log_likelihood()
    }

    pub fn final_params(&self) -> Option<&[f64]> {
        self.parameters.final_params()
    }

    /// Save the complete trace as pretty JSON.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), ModelIoError> {
        save_json(self, path)
    }

    /// Load a complete trace from JSON.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, ModelIoError> {
        load_json(path)
    }
}
