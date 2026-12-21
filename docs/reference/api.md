# API reference

The library crate is named `indivisible`:

```toml
[dependencies]
indivisible_stochastic_processes = { git = "https://github.com/galenseilis/indivisible_stochastic_processes" }
```

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, Rng, TrainingHistory};
```

## Crate root re-exports

| Kind | Names |
|---|---|
| Processes | `DiscreteTimeDiscreteStateProcess`, `DiscreteTimeContinuousStateProcess`, `ContinuousTimeDiscreteStateProcess`, `ContinuousTimeContinuousStateProcess` |
| Observations | `DiscreteTimeTransitionObservation`, `DiscreteTimeContinuousObservation`, `ContinuousTimeTransitionObservation`, `ContinuousTimeContinuousObservation` |
| Language | `IndivisibleLanguageModel`, `Vocab` |
| Utilities | `Rng`, `TrainingHistory`, `TrainingRecord`, `ParameterHistory`, `ParameterRecord`, `FitTrace`, `hermitian_param_labels`, `ModelIoError` |

## Modules

| Module | Exports |
|---|---|
| `indivisible::complex` | `Complex`, `CMatrix` |
| `indivisible::io` | `save_json`, `load_json`, `ModelIoError` |
| `indivisible::language` | `Vocab`, `IndivisibleLanguageModel` |
| `indivisible::process::discrete_time::discrete_state` | DT–DS process and observation |
| `indivisible::process::discrete_time::continuous_state` | DT–CS process and observation |
| `indivisible::process::continuous_time::discrete_state` | CT–DS process and observation |
| `indivisible::process::continuous_time::continuous_state` | CT–CS process and observation |
| `indivisible::process` | Convenience re-exports of all four variants |
| `indivisible::rng` | `Rng` |
| `indivisible::training` | `TrainingRecord`, `TrainingHistory`, `ParameterRecord`, `ParameterHistory`, `FitTrace`, `hermitian_param_labels` |

## Observation types

```rust
pub struct DiscreteTimeTransitionObservation {
    pub from_state: usize,
    pub steps: usize,
    pub to_state: usize,
}

pub struct DiscreteTimeContinuousObservation {
    pub from_x: f64,
    pub steps: usize,
    pub to_x: f64,
}

pub struct ContinuousTimeTransitionObservation {
    pub from_state: usize,
    pub dt: f64,
    pub to_state: usize,
}

pub struct ContinuousTimeContinuousObservation {
    pub from_x: f64,
    pub dt: f64,
    pub to_x: f64,
}
```

All observation structs derive `Clone`, `Debug`, `Serialize`, and `Deserialize`. The discrete-state variants also derive `Copy`.

## Process methods

The four process types share the same method names where their data permits.

### Construction and parameters

| Method | DT–DS | DT–CS | CT–DS | CT–CS |
|---|:---:|:---:|:---:|:---:|
| `new(...)` | `(n_states, dt_step)` | `(n_modes, dt_step)` | `(n_states)` | `(n_modes)` |
| `random(...)` | `(n_states, dt_step, scale, rng)` | `(n_modes, dt_step, scale, rng)` | `(n_states, scale, rng)` | `(n_modes, scale, rng)` |
| `get_params()` | ✓ | ✓ | ✓ | ✓ |
| `set_params(&[f64])` | ✓ | ✓ | ✓ | ✓ |

### Kernels and scoring

| Method | DT–DS | DT–CS | CT–DS | CT–CS |
|---|:---:|:---:|:---:|:---:|
| `transition_matrix_steps(k)` | ✓ | ✓ | — | — |
| `transition_matrix(dt)` | — | — | ✓ | ✓ |
| `transition_log_density(...)` | — | ✓ | — | ✓ |
| `log_likelihood(&data)` | ✓ | ✓ | ✓ | ✓ |
| `indivisibility_violation_steps(k1, k2)` | ✓ | ✓ | — | — |
| `indivisibility_violation(t1, t2)` | — | — | ✓ | ✓ |

### Training and sampling

| Method | DT–DS | DT–CS | CT–DS | CT–CS |
|---|:---:|:---:|:---:|:---:|
| `fit(&data, epochs, lr, verbose_every)` | ✓ | ✓ | ✓ | ✓ |
| `fit_with_history(...)` | ✓ | ✓ | ✓ | ✓ |
| `fit_with_trace(...)` | ✓ | ✓ | ✓ | ✓ |
| `sample_trajectory(initial, events, rng)` | ✓ | ✓ | ✓ | ✓ |
| `save_json(path)` | ✓ | ✓ | ✓ | ✓ |
| `load_json(path)` | ✓ | ✓ | ✓ | ✓ |

Sampling returns:

| Type | Return value |
|---|---|
| DT–DS | `Vec<(usize, usize)>` |
| DT–CS | `Vec<(usize, f64, usize)>` |
| CT–DS | `Vec<(f64, usize)>` |
| CT–CS | `Vec<(f64, f64, usize)>` |

## Language model

```rust
pub struct Vocab {
    pub word_to_id: std::collections::HashMap<String, usize>,
    pub id_to_word: Vec<String>,
    pub division_tokens: Vec<bool>,
}
```

`Vocab::build(&[&str]) -> (Vocab, Vec<Vec<usize>>)` lowercases whitespace-separated tokens and marks `.`, `,`, `;`, `and`, `but`, and `while` as division tokens.

```rust
pub struct IndivisibleLanguageModel {
    pub n_states: usize,
    pub vocab_size: usize,
    pub dt_step: f64,
    pub init_logits: Vec<f64>,
    pub h_real: Vec<f64>,
    pub h_imag: Vec<f64>,
    pub emit_logits: Vec<f64>,
}
```

| Method | Signature summary |
|---|---|
| `new` | `(n_states, vocab_size, dt_step, &mut Rng) -> Self` |
| `get_params()` / `set_params(&[f64])` | Full packed parameter vector |
| `unistochastic_gamma` | `(&self, elapsed_dt: f64) -> Vec<Vec<f64>>` |
| `sentence_log_likelihood` | `(&self, tokens: &[usize], vocab: &Vocab) -> f64` |
| `corpus_log_likelihood` | `(&self, corpus: &[Vec<usize>], vocab: &Vocab) -> f64` |
| `fit` | `(&mut self, corpus, vocab, epochs, lr, verbose_every) -> f64` |
| `fit_with_history` | same arguments, returns `(f64, TrainingHistory)` |
| `fit_with_trace` | same arguments, returns `(f64, FitTrace)` |
| `sample_sequence` | `(&self, vocab: &Vocab, max_tokens: usize, rng: &mut Rng) -> String` |
| `indivisibility_score` | `(&self) -> f64` |
| `save_json` / `load_json` | JSON persistence |

## Training history and traces

```rust
pub struct TrainingRecord {
    pub epoch: usize,
    pub mean_log_likelihood: f64,
}

pub struct TrainingHistory {
    pub records: Vec<TrainingRecord>,
}

pub struct ParameterRecord {
    pub epoch: usize,
    pub params: Vec<f64>,
}

pub struct ParameterHistory {
    pub labels: Vec<String>,
    pub records: Vec<ParameterRecord>,
}

pub struct FitTrace {
    pub history: TrainingHistory,
    pub parameters: ParameterHistory,
}
```

Methods:

- `TrainingHistory::new()`, `push(...)`, `final_log_likelihood()`
- `ParameterHistory::new(labels)`, `push(...)`, `params_at(epoch)`, `final_params()`
- `FitTrace::new(history, parameters)`, `final_log_likelihood()`, `final_params()`
- `save_json(path)` / `load_json(path)` on all three history types
- `hermitian_param_labels(n) -> Vec<String>`

`fit_with_trace` records epoch `0` before any update and one record per completed epoch. The parameter vectors match `get_params()` ordering. See [Parameter traces](../guides/parameter-traces.md).

## Random number generator

```rust
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self;
    pub fn next_u64(&mut self) -> u64;
    pub fn next_f64(&mut self) -> f64;
    pub fn sample_categorical(&mut self, probs: &[f64]) -> usize;
}
```

`Rng` derives `Clone` and `Debug`. It is deterministic for a given seed and is not a cryptographically secure generator.

## Serialization

These helpers live in `indivisible::io`:

```rust
use indivisible::io::{load_json, save_json};
```

```rust
pub enum ModelIoError {
    Io(std::io::Error),
    Json(serde_json::Error),
}

pub fn save_json<T: serde::Serialize>(value: &T, path: impl AsRef<std::path::Path>)
    -> Result<(), ModelIoError>;

pub fn load_json<T: serde::de::DeserializeOwned>(path: impl AsRef<std::path::Path>)
    -> Result<T, ModelIoError>;
```

See the [save and load guide](../guides/serialization.md).

## Low-level complex utilities

`Complex` provides `new`, `zero`, `one`, `conj`, `norm_sqr`, `add`, `mul`, and `scale`. `CMatrix` is row-major and provides `zeros`, `identity`, `get`, `set`, `matmul`, `expm`, and `expm_frechet`.

These are public because the transition kernel is constructed from `exp(-iHt)`. Most users do not need to call them directly.

## Documentation generation

Rustdoc is available:

```bash
cargo doc --no-deps --open
```

The site you are reading is the narrative documentation; Rustdoc remains the canonical signature reference when this manual and the source disagree.
