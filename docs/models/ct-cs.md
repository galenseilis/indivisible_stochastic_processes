# Continuous time, continuous state

`ContinuousTimeContinuousStateProcess` combines real-time indivisible latent dynamics with Gaussian emission densities.

## When to use it

Use CT–CS when you observe scalar measurements at irregular real intervals and want a tractable latent-mode model whose modal dynamics can violate Chapman–Kolmogorov composition.

## Model

The latent mode kernel is

$$
\Gamma_{ij}(\Delta t)
=
\left|\langle i|e^{-iH\Delta t}|j\rangle\right|^2.
$$

An observation $x$ emitted from latent mode $j$ after time $\Delta t$ has density

$$
p(x \mid j, \Delta t)
=
\sum_i \Gamma_{ij}(\Delta t)\,\mathcal N(x;\mu_i,\sigma_i^2).
$$

As in DT–CS, the latent source mode is approximated by the nearest Gaussian anchor to `from_x`.

## Public data

| Type | Field | Meaning |
|---|---|---|
| `ContinuousTimeContinuousStateProcess` | `n_modes: usize` | Number of latent modes |
|  | `h_real`, `h_imag: Vec<f64>` | Hermitian generator, row-major |
|  | `mu: Vec<f64>` | Gaussian means |
|  | `log_sigma: Vec<f64>` | Log standard deviations |
| `ContinuousTimeContinuousObservation` | `from_x: f64` | Source observation |
|  | `dt: f64` | Real elapsed time since division |
|  | `to_x: f64` | Destination observation |

## Core methods

```rust
use indivisible::{ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess, Rng};

let mut model = ContinuousTimeContinuousStateProcess::random(3, 0.8, &mut Rng::new(31));

let density = model.transition_log_density(-0.8, 0.3, -0.2);
let violation = model.indivisibility_violation(0.3, 0.5);

let data = vec![ContinuousTimeContinuousObservation {
    from_x: -0.8,
    dt: 0.3,
    to_x: -0.2,
}];
let (ll, history) = model.fit_with_history(&data, 60, 0.04, 10);

let path = model.sample_trajectory(0.0, &[0.2, 0.5, 1.0], &mut Rng::new(32));
```

| Method | Returns | Purpose |
|---|---|---|
| `new(n_modes)` | `Self` | Zero generator and anchors at `0, 1, 2, ...` |
| `random(n_modes, scale, rng)` | `Self` | Seeded random generator and emissions |
| `transition_matrix(dt)` | `Vec<Vec<f64>>` | Modal kernel $\Gamma(\Delta t)$ |
| `transition_log_density(from_x, dt, to_x)` | `f64` | Log density of one observation |
| `log_likelihood(&data)` | `f64` | Mean log density |
| `fit` / `fit_with_history` | `f64` / `(f64, TrainingHistory)` | Parameter optimization |
| `sample_trajectory(initial_x, times, rng)` | `Vec<(f64, f64, usize)>` | `(time, x, mode)` triples |
| `indivisibility_violation(t1, t2)` | `f64` | Modal-kernel CK violation |
| `save_json` / `load_json` | `Result<..., ModelIoError>` | JSON persistence |

## Numerical details

- `log_sigma` is clamped to `[-4, 2]` during fitting.
- Standard deviations are floored at `1e-4`.
- Mixture log-densities use log-sum-exp for numerical stability.
- The likelihood is a mean over observations, not a sum.

## Sampling

```rust
for (time, x, mode) in model.sample_trajectory(0.0, &[0.25, 0.8, 1.5], &mut Rng::new(41)) {
    println!("t={time:.2}, x={x:.3}, mode={mode}");
}
```

Each interval begins at the previous division event. The sampled mode is drawn from $\Gamma$ and the observed value from that mode's Gaussian.

## CLI

```bash
cargo run --release -- ct-cs-demo --modes 3 --epochs 120
cargo run --release -- ct-cs-fit values.csv --modes 3 --epochs 150
cargo run --release -- ct-cs-demo --history-out history.json
```

CSV schema:

```csv
from_x,dt,to_x
-0.8,0.3,-0.2
-0.2,0.3,0.4
0.4,0.7,-0.6
```

## Choosing between CT–CS and DT–CS

Pick CT–CS when durations vary continuously. Pick [DT–CS](dt-cs.md) when observations occur on a known integer grid and you want `dt_step` to define the grid explicitly.

## See also

- [Continuous-state concepts](../concepts.md#continuous-state).
- [Save and load](../guides/serialization.md).
