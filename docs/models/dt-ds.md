# Discrete time, discrete state

`DiscreteTimeDiscreteStateProcess` models categorical states observed at integer time steps. It is the simplest implementation and a good place to start.

## When to use it

Use DT–DS when:

- transitions are indexed by an integer lag $k$;
- the state is a label such as `0`, `1`, `2`;
- you know a fixed base interval $\Delta t_{\text{step}}$.

Examples include survey waves, discrete game turns, and token positions between syntactic divisions.

## Model

With `n_states` and `dt_step`, the kernel after `k` steps is

$$
\Gamma_{ij}(k)
=
\left|\langle i|e^{-iH(k\,\Delta t_{\text{step}})}|j\rangle\right|^2.
$$

Rows are destination states and columns are source states.

## Public data

| Type | Field | Meaning |
|---|---|---|
| `DiscreteTimeDiscreteStateProcess` | `n_states: usize` | Number of categorical states |
|  | `dt_step: f64` | Real duration represented by one step |
|  | `h_real: Vec<f64>` | Real parts of $H$, row-major |
|  | `h_imag: Vec<f64>` | Imaginary parts of $H$, row-major |
| `DiscreteTimeTransitionObservation` | `from_state: usize` | Source state |
|  | `steps: usize` | Steps since the last division event |
|  | `to_state: usize` | Destination state |

## Core methods

```rust
use indivisible::{DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation, Rng};

let mut model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.8, &mut Rng::new(7));

let gamma = model.transition_matrix_steps(2);
let violation = model.indivisibility_violation_steps(1, 2);

let data = vec![DiscreteTimeTransitionObservation {
    from_state: 0,
    steps: 1,
    to_state: 1,
}];
let before = model.log_likelihood(&data);
let (final_ll, history) = model.fit_with_history(&data, 60, 0.08, 10);

let path = model.sample_trajectory(0, &[1, 3, 4, 7], &mut Rng::new(8));
assert_eq!(path.len(), 5);
```

| Method | Returns | Purpose |
|---|---|---|
| `new(n_states, dt_step)` | `Self` | Zero generator; useful when supplying parameters manually |
| `random(n_states, dt_step, scale, rng)` | `Self` | Seeded random Hermitian generator |
| `get_params()` / `set_params(&[f64])` | `Vec<f64>` / `()` | Inspect or replace independent generator parameters |
| `transition_matrix_steps(k)` | `Vec<Vec<f64>>` | $\Gamma(k)$ |
| `indivisibility_violation_steps(k1, k2)` | `f64` | $\ell_1$ difference from a two-step Markov composition |
| `log_likelihood(&data)` | `f64` | Mean per-observation log probability |
| `fit(&data, epochs, lr, verbose_every)` | `f64` | Final mean log-likelihood |
| `fit_with_history(...)` | `(f64, TrainingHistory)` | Final score plus epoch records |
| `sample_trajectory(initial, steps, rng)` | `Vec<(usize, usize)>` | `(step, state)` pairs |
| `save_json` / `load_json` | `Result<..., ModelIoError>` | JSON persistence |

## Fitting

The log-likelihood for one observation is

$$
\log \Gamma[\text{to}][\text{from}](k).
$$

Probabilities are clipped at `1e-12` before taking the logarithm, which prevents infinite penalties for very unlikely transitions. Gradients are finite differences over the packed parameter vector; process fits decay the learning rate by 10% every 100 epochs.

## Sampling

`sample_trajectory` receives **absolute** division steps, not intervals. For example:

```rust
let path = model.sample_trajectory(0, &[2, 5, 9], &mut Rng::new(11));
```

This samples transitions over intervals of 2, 3, and 4 steps. The returned path includes the initial state at step `0`.

## CLI

```bash
cargo run --release -- dt-ds-demo --states 3 --epochs 120 --step 1
cargo run --release -- dt-ds-fit transitions.csv --states 3 --epochs 200
cargo run --release -- dt-ds-demo --history-out history.json
```

`dt-ds-fit` reads:

```csv
from_state,steps,to_state
0,1,1
1,2,2
2,1,0
```

The first line is skipped if it contains `from`; blank lines and `#` comments are ignored. The `--dt` flag controls the model's `dt_step` in demos and fit initialization.

## See also

- [Concepts](../concepts.md) for the kernel and division events.
- [Fitting](../guides/fitting.md) for optimizer details.
- [Indivisibility scores](../guides/indivisibility.md) for interpretation.
