# Continuous time, discrete state

`ContinuousTimeDiscreteStateProcess` models categorical states observed after real-valued durations.

## When to use it

Use CT–DS when sampling intervals are irregular or when elapsed time is measured rather than counted in steps. It is the most direct continuous-time analogue of the core unistochastic kernel.

## Model

For elapsed duration $\Delta t$:

$$
\Gamma_{ij}(\Delta t)
=
\left|\langle i|e^{-iH\Delta t}|j\rangle\right|^2.
$$

Unlike the discrete-time variant, there is no stored `dt_step`; the observation itself supplies the duration.

## Public data

| Type | Field | Meaning |
|---|---|---|
| `ContinuousTimeDiscreteStateProcess` | `n_states: usize` | Number of categorical states |
|  | `h_real`, `h_imag: Vec<f64>` | Hermitian generator, row-major |
| `ContinuousTimeTransitionObservation` | `from_state: usize` | Source state |
|  | `dt: f64` | Real elapsed time since division |
|  | `to_state: usize` | Destination state |

## Core methods

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.5, &mut Rng::new(1));

let gamma = model.transition_matrix(0.5);
let violation = model.indivisibility_violation(0.5, 0.7);

let data = vec![
    ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 },
    ContinuousTimeTransitionObservation { from_state: 1, dt: 1.0, to_state: 2 },
];
let before = model.log_likelihood(&data);
let after = model.fit(&data, 100, 0.08, 20);

let path = model.sample_trajectory(0, &[0.5, 1.0, 1.5], &mut Rng::new(2));
assert_eq!(path.len(), 4);
```

| Method | Returns | Purpose |
|---|---|---|
| `new(n_states)` | `Self` | Zero generator |
| `random(n_states, scale, rng)` | `Self` | Seeded random generator |
| `get_params()` / `set_params(&[f64])` | `Vec<f64>` / `()` | Independent generator parameters |
| `transition_matrix(dt)` | `Vec<Vec<f64>>` | $\Gamma(\Delta t)$ |
| `indivisibility_violation(t1, t2)` | `f64` | CK violation at that split |
| `log_likelihood(&data)` | `f64` | Mean per-observation log probability |
| `fit` / `fit_with_history` | `f64` / `(f64, TrainingHistory)` | Gradient-ascent training |
| `sample_trajectory(initial, times, rng)` | `Vec<(f64, usize)>` | `(time, state)` pairs |
| `save_json` / `load_json` | `Result<..., ModelIoError>` | JSON persistence |

## Fitting and likelihood

The mean log-likelihood is

$$
\frac{1}{N}\sum_{m=1}^{N}
\log \Gamma[\text{to}_m][\text{from}_m](\Delta t_m),
$$

with probabilities clipped at `1e-12`. The optimizer uses central finite differences and decays the learning rate every 100 epochs.

## Sampling

Division times are absolute and should be increasing. Decrements are clamped to zero by the implementation, but passing increasing times makes intent clear:

```rust
let path = model.sample_trajectory(0, &[0.25, 0.75, 2.0], &mut Rng::new(9));
```

The result begins with `(0.0, initial_state)` and contains one entry per division time.

## CLI

```bash
cargo run --release -- ct-ds-demo --states 3 --epochs 120
cargo run --release -- ct-ds-fit transitions.csv --states 3 --epochs 200
cargo run --release -- ct-ds-demo --history-out history.json
```

CSV schema:

```csv
from_state,dt,to_state
0,0.5,1
1,1.0,2
2,0.25,2
```

The `--dt` flag affects demo data generation and the printed violation split, but fitted durations come from the CSV.

## See also

- [Concepts](../concepts.md) for continuous-time interpretation.
- [API reference](../reference/api.md) for module paths and exact signatures.
