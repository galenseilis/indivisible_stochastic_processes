use crate::complex::{CMatrix, Complex};
use crate::io::{load_json, save_json, ModelIoError};
use crate::rng::Rng;
use crate::training::{hermitian_param_labels, FitTrace, ParameterHistory, TrainingHistory};
use serde::{Deserialize, Serialize};

/// Observation for a DISCRETE-TIME, CONTINUOUS-STATE indivisible process.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscreteTimeContinuousObservation {
    pub from_x: f64,
    pub steps: usize,
    pub to_x: f64,
}

/// DISCRETE TIME, CONTINUOUS STATE indivisible stochastic process.
///
/// Time is integer-valued (`k` steps of `dt_step`). A latent discrete mode evolves
/// indivisibly via `Gamma(k)=|exp(-i H k dt_step)|^2`, and emits a continuous value
/// from a Gaussian anchor per mode:
///   p(x | j, k) = sum_i Gamma(k)_{ij} N(x; mu_i, sigma_i^2).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscreteTimeContinuousStateProcess {
    pub n_modes: usize,
    pub dt_step: f64,
    pub h_real: Vec<f64>,
    pub h_imag: Vec<f64>,
    pub mu: Vec<f64>,
    pub log_sigma: Vec<f64>,
}

impl DiscreteTimeContinuousStateProcess {
    pub fn new(n_modes: usize, dt_step: f64) -> Self {
        Self {
            n_modes,
            dt_step,
            h_real: vec![0.0; n_modes * n_modes],
            h_imag: vec![0.0; n_modes * n_modes],
            mu: (0..n_modes).map(|i| i as f64).collect(),
            log_sigma: vec![0.0; n_modes],
        }
    }
    pub fn random(n_modes: usize, dt_step: f64, scale: f64, rng: &mut Rng) -> Self {
        let mut p = Self::new(n_modes, dt_step);
        let params: Vec<f64> = (0..(n_modes * n_modes))
            .map(|_| (rng.next_f64() - 0.5) * 2.0 * scale)
            .collect();
        p.set_h_params(&params);
        for i in 0..n_modes {
            p.mu[i] = (rng.next_f64() - 0.5) * 2.0 * scale;
            p.log_sigma[i] = (rng.next_f64() - 0.5) * 0.3;
        }
        p
    }
    fn set_h_params(&mut self, params: &[f64]) {
        let n = self.n_modes;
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
    fn get_h_params(&self) -> Vec<f64> {
        let n = self.n_modes;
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
    /// Full parameter vector: Hermitian generator, means, then log standard deviations.
    pub fn get_params(&self) -> Vec<f64> {
        let mut out = self.get_h_params();
        out.extend_from_slice(&self.mu);
        out.extend_from_slice(&self.log_sigma);
        out
    }

    /// Replace all parameters from the packed vector produced by [`Self::get_params`].
    pub fn set_params(&mut self, params: &[f64]) {
        let n = self.n_modes;
        let h = n * n;
        assert_eq!(params.len(), h + 2 * n);
        self.set_h_params(&params[..h]);
        self.mu.copy_from_slice(&params[h..h + n]);
        self.log_sigma.copy_from_slice(&params[h + n..h + 2 * n]);
    }
    fn generator_matrix(&self, dt: f64) -> CMatrix {
        let n = self.n_modes;
        let mut a = CMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let re = self.h_real[i * n + j];
                let im = self.h_imag[i * n + j];
                a.set(i, j, Complex::new(im * dt, -re * dt));
            }
        }
        a
    }
    pub fn transition_matrix_steps(&self, steps: usize) -> Vec<Vec<f64>> {
        let dt = (steps as f64) * self.dt_step;
        let n = self.n_modes;
        let u = self.generator_matrix(dt).expm();
        let mut g = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                g[i][j] = u.get(i, j).norm_sqr();
            }
        }
        g
    }
    fn gaussian_log_pdf(x: f64, mu: f64, sigma: f64) -> f64 {
        let z = (x - mu) / sigma;
        -0.5 * z * z - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
    }
    fn mode_from_x(&self, x: f64) -> usize {
        let mut best = 0;
        let mut bd = f64::INFINITY;
        for i in 0..self.n_modes {
            let d = (x - self.mu[i]).abs();
            if d < bd {
                bd = d;
                best = i;
            }
        }
        best
    }
    pub fn transition_log_density(&self, from_x: f64, steps: usize, to_x: f64) -> f64 {
        let j = self.mode_from_x(from_x);
        let gamma = self.transition_matrix_steps(steps);
        let mut terms = Vec::with_capacity(self.n_modes);
        for i in 0..self.n_modes {
            let sigma = self.log_sigma[i].exp().max(1e-4);
            terms.push(
                gamma[i][j].max(1e-15).ln() + Self::gaussian_log_pdf(to_x, self.mu[i], sigma),
            );
        }
        let m = terms.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        m + terms.iter().map(|v| (v - m).exp()).sum::<f64>().ln()
    }
    pub fn log_likelihood(&self, dataset: &[DiscreteTimeContinuousObservation]) -> f64 {
        if dataset.is_empty() {
            return 0.0;
        }
        dataset
            .iter()
            .map(|o| self.transition_log_density(o.from_x, o.steps, o.to_x))
            .sum::<f64>()
            / (dataset.len() as f64)
    }
    /// Fit parameters and return `(final_log_likelihood, history)`.
    pub fn fit_with_history(
        &mut self,
        dataset: &[DiscreteTimeContinuousObservation],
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
        dataset: &[DiscreteTimeContinuousObservation],
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> (f64, FitTrace) {
        let mut labels = hermitian_param_labels(self.n_modes);
        for i in 0..self.n_modes {
            labels.push(format!("mu_{i}"));
        }
        for i in 0..self.n_modes {
            labels.push(format!("log_sigma_{i}"));
        }
        let mut parameters = ParameterHistory::new(labels);
        let (ll, history) =
            self.fit_core(dataset, epochs, lr, verbose_every, Some(&mut parameters));
        (ll, FitTrace::new(history, parameters))
    }

    fn fit_core(
        &mut self,
        dataset: &[DiscreteTimeContinuousObservation],
        epochs: usize,
        mut lr: f64,
        verbose_every: usize,
        mut parameters: Option<&mut ParameterHistory>,
    ) -> (f64, TrainingHistory) {
        let eps = 1e-5;
        let mut params = self.get_params();
        let mut history = TrainingHistory::new();
        let mut last = self.log_likelihood(dataset);
        history.push(0, last);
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
            let n = self.n_modes;
            let h = n * n;
            for i in 0..n {
                params[h + n + i] = params[h + n + i].clamp(-4.0, 2.0);
            }
            self.set_params(&params);
            last = self.log_likelihood(dataset);
            history.push(epoch + 1, last);
            if let Some(trace) = parameters.as_mut() {
                trace.push(epoch + 1, params.clone());
            }
            if verbose_every > 0 && (epoch % verbose_every == 0 || epoch + 1 == epochs) {
                println!("Epoch {:>4} | mean log-likelihood: {:.6}", epoch, last);
            }
            if epoch > 0 && epoch % 100 == 0 {
                lr *= 0.9;
            }
        }
        (last, history)
    }

    /// Fit parameters and return final mean log-likelihood.
    pub fn fit(
        &mut self,
        dataset: &[DiscreteTimeContinuousObservation],
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> f64 {
        self.fit_with_history(dataset, epochs, lr, verbose_every).0
    }

    pub fn sample_trajectory(
        &self,
        initial_x: f64,
        division_steps: &[usize],
        rng: &mut Rng,
    ) -> Vec<(usize, f64, usize)> {
        let mut out = Vec::new();
        let mut mode = self.mode_from_x(initial_x);
        let mut t: usize = 0;
        out.push((t, initial_x, mode));
        for &t_next in division_steps {
            let steps = t_next.saturating_sub(t);
            let gamma = self.transition_matrix_steps(steps);
            let col: Vec<f64> = (0..self.n_modes).map(|i| gamma[i][mode]).collect();
            mode = rng.sample_categorical(&col);
            let sigma = self.log_sigma[mode].exp().max(1e-4);
            let u1 = rng.next_f64().max(1e-12);
            let u2 = rng.next_f64().max(1e-12);
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let x = self.mu[mode] + sigma * z;
            t = t_next;
            out.push((t, x, mode));
        }
        out
    }
    pub fn indivisibility_violation_steps(&self, k1: usize, k2: usize) -> f64 {
        let n = self.n_modes;
        let gt = self.transition_matrix_steps(k1 + k2);
        let g1 = self.transition_matrix_steps(k1);
        let g2 = self.transition_matrix_steps(k2);
        let mut v = 0.0;
        for i in 0..n {
            for j in 0..n {
                let mut p = 0.0;
                for k in 0..n {
                    p += g2[i][k] * g1[k][j];
                }
                v += (gt[i][j] - p).abs();
            }
        }
        v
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
