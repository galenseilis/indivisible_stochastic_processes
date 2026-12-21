use crate::io::{load_json, save_json, ModelIoError};
use serde::{Deserialize, Serialize};
use std::path::Path;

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
