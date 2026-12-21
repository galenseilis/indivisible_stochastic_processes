use crate::complex::{CMatrix, Complex};
use crate::io::{load_json, save_json, ModelIoError};
use crate::rng::Rng;
use crate::training::{hermitian_param_labels, FitTrace, ParameterHistory, TrainingHistory};
use serde::{Deserialize, Serialize};

/// Observation for a DISCRETE-TIME, DISCRETE-STATE indivisible process.
/// `steps` is the integer number of time steps since the last division event.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct DiscreteTimeTransitionObservation {
    pub from_state: usize,
    pub steps: usize,
    pub to_state: usize,
}

/// DISCRETE TIME, DISCRETE STATE indivisible stochastic process.
///
/// Time is integer-valued (`k = 0,1,2,...`) with a fixed step size `dt_step`.
/// The indivisible kernel is
///   `Gamma(k)_{ij} = |<i| exp(-i H k dt_step) |j>|^2`.
/// It is conditioned at division events but need not satisfy Chapman-Kolmogorov
/// across arbitrary step compositions (indivisible/non-Markovian).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscreteTimeDiscreteStateProcess {
    pub n_states: usize,
    pub dt_step: f64,
    pub h_real: Vec<f64>,
    pub h_imag: Vec<f64>,
}

impl DiscreteTimeDiscreteStateProcess {
    pub fn new(n_states: usize, dt_step: f64) -> Self {
        Self {
            n_states,
            dt_step,
            h_real: vec![0.0; n_states * n_states],
            h_imag: vec![0.0; n_states * n_states],
        }
    }

    pub fn random(n_states: usize, dt_step: f64, scale: f64, rng: &mut Rng) -> Self {
        let mut p = Self::new(n_states, dt_step);
        let params: Vec<f64> = (0..(n_states * n_states))
            .map(|_| (rng.next_f64() - 0.5) * 2.0 * scale)
            .collect();
        p.set_params(&params);
        p
    }

    pub fn get_params(&self) -> Vec<f64> {
        let n = self.n_states;
        let mut params = Vec::with_capacity(n * n);
        for i in 0..n {
            params.push(self.h_real[i * n + i]);
        }
        for i in 0..n {
            for j in (i + 1)..n {
                params.push(self.h_real[i * n + j]);
                params.push(self.h_imag[i * n + j]);
            }
        }
        params
    }

    pub fn set_params(&mut self, params: &[f64]) {
        let n = self.n_states;
        assert_eq!(params.len(), n * n);
        let mut idx = 0;
        for i in 0..n {
            self.h_real[i * n + i] = params[idx];
            self.h_imag[i * n + i] = 0.0;
            idx += 1;
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let re = params[idx];
                let im = params[idx + 1];
                idx += 2;
                self.h_real[i * n + j] = re;
                self.h_real[j * n + i] = re;
                self.h_imag[i * n + j] = im;
                self.h_imag[j * n + i] = -im;
            }
        }
    }

    fn generator_matrix(&self, dt: f64) -> CMatrix {
        let n = self.n_states;
        let mut a = CMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let re = self.h_real[i * n + j];
                let im = self.h_imag[i * n + j];
                a.set(i, j, Complex::new(im * dt, -re * dt)); // -i*(re+i*im)
            }
        }
        a
    }

    /// Transition matrix for an integer number of steps.
    pub fn transition_matrix_steps(&self, steps: usize) -> Vec<Vec<f64>> {
        let dt = (steps as f64) * self.dt_step;
        let n = self.n_states;
        let u = self.generator_matrix(dt).expm();
        let mut gamma = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                gamma[i][j] = u.get(i, j).norm_sqr();
            }
        }
        gamma
    }

    pub fn indivisibility_violation_steps(&self, k1: usize, k2: usize) -> f64 {
        let n = self.n_states;
        let g_total = self.transition_matrix_steps(k1 + k2);
        let g1 = self.transition_matrix_steps(k1);
        let g2 = self.transition_matrix_steps(k2);
        let mut v = 0.0;
        for i in 0..n {
            for j in 0..n {
                let mut prod = 0.0;
                for k in 0..n {
                    prod += g2[i][k] * g1[k][j];
                }
                v += (g_total[i][j] - prod).abs();
            }
        }
        v
    }

    pub fn sample_trajectory(
        &self,
        initial_state: usize,
        division_steps: &[usize],
        rng: &mut Rng,
    ) -> Vec<(usize, usize)> {
        let mut path = Vec::with_capacity(division_steps.len() + 1);
        let mut current = initial_state;
        let mut t: usize = 0;
        path.push((t, current));
        for &t_next in division_steps {
            let steps = t_next.saturating_sub(t);
            let gamma = self.transition_matrix_steps(steps);
            let col: Vec<f64> = (0..self.n_states).map(|i| gamma[i][current]).collect();
            current = rng.sample_categorical(&col);
            t = t_next;
            path.push((t, current));
        }
        path
    }

    pub fn log_likelihood(&self, dataset: &[DiscreteTimeTransitionObservation]) -> f64 {
        if dataset.is_empty() {
            return 0.0;
        }
        let mut ll = 0.0;
        for obs in dataset {
            let gamma = self.transition_matrix_steps(obs.steps);
            let p = gamma[obs.to_state][obs.from_state].max(1e-12);
            ll += p.ln();
        }
        ll / (dataset.len() as f64)
    }

    /// Fit parameters and return `(final_log_likelihood, history)`.
    pub fn fit_with_history(
        &mut self,
        dataset: &[DiscreteTimeTransitionObservation],
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> (f64, TrainingHistory) {
        self.fit_core(dataset, epochs, lr, verbose_every, None)
    }

    /// Fit parameters and return `(final_log_likelihood, trace)`.
    ///
    /// Epoch `0` in `trace.parameters` holds the parameters before any update.
    /// Epoch `k + 1` holds the parameters after epoch `k` completes.
    pub fn fit_with_trace(
        &mut self,
        dataset: &[DiscreteTimeTransitionObservation],
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> (f64, FitTrace) {
        let mut parameters = ParameterHistory::new(hermitian_param_labels(self.n_states));
        let (ll, history) =
            self.fit_core(dataset, epochs, lr, verbose_every, Some(&mut parameters));
        (ll, FitTrace::new(history, parameters))
    }

    fn fit_core(
        &mut self,
        dataset: &[DiscreteTimeTransitionObservation],
        epochs: usize,
        mut lr: f64,
        verbose_every: usize,
        mut parameters: Option<&mut ParameterHistory>,
    ) -> (f64, TrainingHistory) {
        let eps = 1e-5;
        let mut params = self.get_params();
        let mut history = TrainingHistory::new();
        let mut last_ll = self.log_likelihood(dataset);
        history.push(0, last_ll);
        if let Some(trace) = parameters.as_mut() {
            trace.push(0, params.clone());
        }
        for epoch in 0..epochs {
            let mut grad = vec![0.0; params.len()];
            for k in 0..params.len() {
                let orig = params[k];
                params[k] = orig + eps;
                self.set_params(&params);
                let lp = self.log_likelihood(dataset);
                params[k] = orig - eps;
                self.set_params(&params);
                let lm = self.log_likelihood(dataset);
                params[k] = orig;
                grad[k] = (lp - lm) / (2.0 * eps);
            }
            for k in 0..params.len() {
                params[k] += lr * grad[k];
            }
            self.set_params(&params);
            last_ll = self.log_likelihood(dataset);
            history.push(epoch + 1, last_ll);
            if let Some(trace) = parameters.as_mut() {
                trace.push(epoch + 1, params.clone());
            }
            if verbose_every > 0 && (epoch % verbose_every == 0 || epoch + 1 == epochs) {
                println!("Epoch {:>4} | mean log-likelihood: {:.6}", epoch, last_ll);
            }
            if epoch > 0 && epoch % 100 == 0 {
                lr *= 0.9;
            }
        }
        (last_ll, history)
    }

    /// Fit parameters and return final mean log-likelihood.
    pub fn fit(
        &mut self,
        dataset: &[DiscreteTimeTransitionObservation],
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> f64 {
        self.fit_with_history(dataset, epochs, lr, verbose_every).0
    }
    /// Save this model as pretty JSON.
    pub fn save_json(&self, path: impl AsRef<std::path::Path>) -> Result<(), ModelIoError> {
        save_json(self, path)
    }

    /// Load a model from JSON.
    pub fn load_json(path: impl AsRef<std::path::Path>) -> Result<Self, ModelIoError> {
        load_json(path)
    }
}
