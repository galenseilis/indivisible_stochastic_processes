use crate::complex::{CMatrix, Complex};
use crate::io::{load_json, save_json, ModelIoError};
use crate::rng::Rng;
use crate::training::{hermitian_param_labels, FitTrace, ParameterHistory, TrainingHistory};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Simple whitespace tokenizer / vocabulary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Vocab {
    pub word_to_id: HashMap<String, usize>,
    pub id_to_word: Vec<String>,
    pub division_tokens: Vec<bool>,
}

impl Vocab {
    /// Build a vocabulary from raw sentences. Division tokens are punctuation/conjunctions
    /// that mark clause boundaries (syntactic division events).
    pub fn build(corpus: &[&str]) -> (Self, Vec<Vec<usize>>) {
        let mut word_to_id = HashMap::new();
        let mut id_to_word = Vec::new();
        let mut division_tokens = Vec::new();
        let mut encoded_sentences = Vec::new();

        for &sentence in corpus {
            let mut seq = Vec::new();
            for raw_tok in sentence.split_whitespace() {
                let tok = raw_tok.to_lowercase();
                let is_div = matches!(tok.as_str(), "." | "," | ";" | "and" | "but" | "while");
                let id = if let Some(&existing) = word_to_id.get(&tok) {
                    existing
                } else {
                    let new_id = id_to_word.len();
                    word_to_id.insert(tok.clone(), new_id);
                    id_to_word.push(tok);
                    division_tokens.push(is_div);
                    new_id
                };
                seq.push(id);
            }
            encoded_sentences.push(seq);
        }

        (
            Self {
                word_to_id,
                id_to_word,
                division_tokens,
            },
            encoded_sentences,
        )
    }

    pub fn len(&self) -> usize {
        self.id_to_word.len()
    }

    pub fn is_empty(&self) -> bool {
        self.id_to_word.is_empty()
    }
}

fn softmax(logits: &[f64]) -> Vec<f64> {
    let max_v = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = logits.iter().map(|&x| (x - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum();
    if sum == 0.0 {
        return vec![1.0 / (logits.len() as f64); logits.len()];
    }
    exps.into_iter().map(|e| e / sum).collect()
}

/// Indivisible stochastic language model.
///
/// Between division events the latent state evolves indivisibly from the last
/// division anchor via `Gamma(k*dt) = |exp(-i H k dt)|^2`. Each token is
/// emitted from the current latent state. Division tokens (punctuation/conjunctions)
/// trigger a new anchor conditioned at the start of the next clause.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IndivisibleLanguageModel {
    pub n_states: usize,
    pub vocab_size: usize,
    pub dt_step: f64,
    pub init_logits: Vec<f64>,
    pub h_real: Vec<f64>,
    pub h_imag: Vec<f64>,
    pub emit_logits: Vec<f64>, // [n_states * vocab_size]
}

impl IndivisibleLanguageModel {
    pub fn new(n_states: usize, vocab_size: usize, dt_step: f64, rng: &mut Rng) -> Self {
        let mut model = Self {
            n_states,
            vocab_size,
            dt_step,
            init_logits: (0..n_states)
                .map(|_| (rng.next_f64() - 0.5) * 0.5)
                .collect(),
            h_real: vec![0.0; n_states * n_states],
            h_imag: vec![0.0; n_states * n_states],
            emit_logits: (0..(n_states * vocab_size))
                .map(|_| (rng.next_f64() - 0.5) * 0.8)
                .collect(),
        };
        let h_init: Vec<f64> = (0..(n_states * n_states))
            .map(|_| (rng.next_f64() - 0.5) * 1.2)
            .collect();
        model.set_h_params(&h_init);
        model
    }

    fn set_h_params(&mut self, params: &[f64]) {
        let n = self.n_states;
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

    /// Full parameter vector: initial logits, Hermitian generator, then emission logits.
    pub fn get_params(&self) -> Vec<f64> {
        let n = self.n_states;
        let mut out = Vec::with_capacity(n + n * n + n * self.vocab_size);
        out.extend_from_slice(&self.init_logits);
        for i in 0..n {
            out.push(self.h_real[i * n + i]);
        }
        for i in 0..n {
            for j in (i + 1)..n {
                out.push(self.h_real[i * n + j]);
                out.push(self.h_imag[i * n + j]);
            }
        }
        out.extend_from_slice(&self.emit_logits);
        out
    }

    /// Replace all parameters from the packed vector produced by [`Self::get_params`].
    pub fn set_params(&mut self, params: &[f64]) {
        let n = self.n_states;
        let expected = n + n * n + n * self.vocab_size;
        assert_eq!(params.len(), expected);
        let mut offset = 0;
        self.init_logits
            .copy_from_slice(&params[offset..offset + n]);
        offset += n;
        self.set_h_params(&params[offset..offset + n * n]);
        offset += n * n;
        self.emit_logits.copy_from_slice(&params[offset..]);
    }

    fn param_labels(&self, vocab: &Vocab) -> Vec<String> {
        let n = self.n_states;
        let mut labels = Vec::with_capacity(n + n * n + n * self.vocab_size);
        for i in 0..n {
            labels.push(format!("init_logit_{i}"));
        }
        labels.extend(hermitian_param_labels(n));
        for state in 0..n {
            for token in 0..self.vocab_size {
                let word = vocab
                    .id_to_word
                    .get(token)
                    .map(String::as_str)
                    .unwrap_or("?");
                labels.push(format!("emit_logit_{state}_{word}"));
            }
        }
        labels
    }

    fn emission_probs(&self) -> Vec<Vec<f64>> {
        (0..self.n_states)
            .map(|s| {
                let start = s * self.vocab_size;
                softmax(&self.emit_logits[start..start + self.vocab_size])
            })
            .collect()
    }

    /// Unistochastic transition matrix Gamma(elapsed_dt) = |exp(-i H elapsed_dt)|^2.
    pub fn unistochastic_gamma(&self, elapsed_dt: f64) -> Vec<Vec<f64>> {
        let n = self.n_states;
        let mut a = CMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let re = self.h_real[i * n + j];
                let im = self.h_imag[i * n + j];
                a.set(i, j, Complex::new(im * elapsed_dt, -re * elapsed_dt));
            }
        }
        let u = a.expm();
        let mut gamma = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                gamma[i][j] = u.get(i, j).norm_sqr();
            }
        }
        gamma
    }

    /// Exact marginal log-likelihood of a token sequence.
    pub fn sentence_log_likelihood(&self, tokens: &[usize], vocab: &Vocab) -> f64 {
        let n = self.n_states;
        let pi0 = softmax(&self.init_logits);
        let emit = self.emission_probs();
        let mut gamma_cache: Vec<Vec<Vec<f64>>> = Vec::new();
        gamma_cache.push(vec![vec![0.0; n]; n]); // index 0 unused

        let mut total_ll = 0.0;
        let mut clause_start = 0;
        while clause_start < tokens.len() {
            let mut clause_end = clause_start;
            while clause_end + 1 < tokens.len() && !vocab.division_tokens[tokens[clause_end]] {
                clause_end += 1;
            }
            let clause = &tokens[clause_start..=clause_end];
            let len = clause.len();
            while gamma_cache.len() <= len {
                let k = gamma_cache.len();
                gamma_cache.push(self.unistochastic_gamma((k as f64) * self.dt_step));
            }

            let mut block_prob = 0.0;
            for z0 in 0..n {
                let mut path_prob = pi0[z0] * emit[z0][clause[0]];
                for k in 1..len {
                    let gamma_k = &gamma_cache[k];
                    let mut p_tok_k = 0.0;
                    for zk in 0..n {
                        p_tok_k += gamma_k[zk][z0] * emit[zk][clause[k]];
                    }
                    path_prob *= p_tok_k;
                }
                block_prob += path_prob;
            }
            total_ll += block_prob.max(1e-15).ln();
            clause_start = clause_end + 1;
        }
        total_ll
    }

    /// Mean token log-likelihood over a corpus.
    pub fn corpus_log_likelihood(&self, corpus: &[Vec<usize>], vocab: &Vocab) -> f64 {
        let mut total = 0.0;
        let mut tok_count = 0usize;
        for seq in corpus {
            total += self.sentence_log_likelihood(seq, vocab);
            tok_count += seq.len();
        }
        if tok_count == 0 {
            0.0
        } else {
            total / (tok_count as f64)
        }
    }

    /// Fit parameters and return `(final_log_likelihood, history)`.
    pub fn fit_with_history(
        &mut self,
        corpus: &[Vec<usize>],
        vocab: &Vocab,
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> (f64, TrainingHistory) {
        self.fit_core(corpus, vocab, epochs, lr, verbose_every, None)
    }

    /// Fit parameters and return `(final_log_likelihood, trace)`.
    ///
    /// Epoch `0` in `trace.parameters` holds the parameters before any update.
    /// Epoch `k + 1` holds the parameters after epoch `k` completes. Emission
    /// labels include the token word from `vocab`.
    pub fn fit_with_trace(
        &mut self,
        corpus: &[Vec<usize>],
        vocab: &Vocab,
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> (f64, FitTrace) {
        let mut parameters = ParameterHistory::new(self.param_labels(vocab));
        let (ll, history) = self.fit_core(
            corpus,
            vocab,
            epochs,
            lr,
            verbose_every,
            Some(&mut parameters),
        );
        (ll, FitTrace::new(history, parameters))
    }

    fn fit_core(
        &mut self,
        corpus: &[Vec<usize>],
        vocab: &Vocab,
        epochs: usize,
        lr: f64,
        verbose_every: usize,
        mut parameters: Option<&mut ParameterHistory>,
    ) -> (f64, TrainingHistory) {
        let eps = 1e-5;
        let mut params = self.get_params();
        let mut velocity = vec![0.0; params.len()];
        let momentum = 0.85;
        let mut history = TrainingHistory::new();
        let mut last_ll = self.corpus_log_likelihood(corpus, vocab);
        history.push(0, last_ll);
        if let Some(trace) = parameters.as_mut() {
            trace.push(0, params.clone());
        }

        for epoch in 0..epochs {
            let mut grad = vec![0.0; params.len()];
            for i in 0..params.len() {
                let orig = params[i];
                params[i] = orig + eps;
                self.set_params(&params);
                let ll_plus = self.corpus_log_likelihood(corpus, vocab);
                params[i] = orig - eps;
                self.set_params(&params);
                let ll_minus = self.corpus_log_likelihood(corpus, vocab);
                params[i] = orig;
                grad[i] = (ll_plus - ll_minus) / (2.0 * eps);
            }
            for i in 0..params.len() {
                velocity[i] = momentum * velocity[i] + lr * grad[i];
                params[i] += velocity[i];
            }
            self.set_params(&params);
            last_ll = self.corpus_log_likelihood(corpus, vocab);
            history.push(epoch + 1, last_ll);
            if let Some(trace) = parameters.as_mut() {
                trace.push(epoch + 1, params.clone());
            }

            if verbose_every > 0 && (epoch % verbose_every == 0 || epoch + 1 == epochs) {
                println!(
                    "Epoch {:>4} | token mean log-likelihood: {:.6}",
                    epoch, last_ll
                );
            }
        }
        (last_ll, history)
    }

    /// Fit parameters by finite-difference gradient ascent with momentum.
    pub fn fit(
        &mut self,
        corpus: &[Vec<usize>],
        vocab: &Vocab,
        epochs: usize,
        lr: f64,
        verbose_every: usize,
    ) -> f64 {
        self.fit_with_history(corpus, vocab, epochs, lr, verbose_every)
            .0
    }

    /// Sample a sequence. Division tokens reset the latent anchor.
    pub fn sample_sequence(&self, vocab: &Vocab, max_tokens: usize, rng: &mut Rng) -> String {
        let pi0 = softmax(&self.init_logits);
        let emit = self.emission_probs();

        let mut words = Vec::new();
        let mut z_div = rng.sample_categorical(&pi0);
        let mut steps_since_div = 0usize;

        for _ in 0..max_tokens {
            let z_curr = if steps_since_div == 0 {
                z_div
            } else {
                let gamma = self.unistochastic_gamma((steps_since_div as f64) * self.dt_step);
                let col_probs: Vec<f64> = (0..self.n_states).map(|i| gamma[i][z_div]).collect();
                rng.sample_categorical(&col_probs)
            };

            let tok_id = rng.sample_categorical(&emit[z_curr]);
            let word = &vocab.id_to_word[tok_id];
            words.push(word.clone());
            if word == "." {
                break;
            }
            if vocab.division_tokens[tok_id] {
                z_div = rng.sample_categorical(&pi0);
                steps_since_div = 0;
            } else {
                steps_since_div += 1;
            }
        }

        let mut out = String::new();
        for (idx, w) in words.iter().enumerate() {
            if idx > 0 && w != "." && w != "," && w != ";" {
                out.push(' ');
            }
            out.push_str(w);
        }
        out
    }

    /// Chapman-Kolmogorov violation at the model's step size (non-Markovianity score).
    pub fn indivisibility_score(&self) -> f64 {
        let g1 = self.unistochastic_gamma(self.dt_step);
        let g2 = self.unistochastic_gamma(2.0 * self.dt_step);
        let n = self.n_states;
        let mut diff = 0.0;
        for i in 0..n {
            for j in 0..n {
                let mut markov_2step = 0.0;
                for k in 0..n {
                    markov_2step += g1[i][k] * g1[k][j];
                }
                diff += (g2[i][j] - markov_2step).abs();
            }
        }
        diff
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
