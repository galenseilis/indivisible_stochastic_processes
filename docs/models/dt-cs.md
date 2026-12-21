# Discrete time, continuous state

`DiscreteTimeContinuousStateProcess` combines integer-time indivisible latent dynamics with real-valued emissions.

## When to use it

Use DT–CS when observations are scalar measurements collected at discrete lags and you want a simple latent-state explanation for multimodal or drifting distributions.

## Model

There are `n_modes` latent modes. Mode dynamics use the discrete-time kernel

$$
\Gamma_{ij}(k)
=
\left|\langle i|e^{-iH(k\,\Delta t_{\text{step}})}|j\rangle\right|^2.
$$

Starting from latent mode $j$, the observed value $x$ has density

$$
p(x \mid j, k)
=
\sum_i \Gamma_{ij}(k)\,\mathcal N(x;\mu_i,\sigma_i^2).
$$

The source mode $j$ is chosen as the Gaussian anchor nearest to `from_x`:

$$
j = \arg\min_i |x-\mu_i|.
$$

## Public data

| Type | Field | Meaning |
|---|---|---|
| `DiscreteTimeContinuousStateProcess` | `n_modes: usize` | Number of latent modes |
|  | `dt_step: f64` | Real duration represented by one step |
|  | `h_real`, `h_imag: Vec<f64>` | Hermitian generator, row-major |
|  | `mu: Vec<f64>` | Gaussian means |
|  | `log_sigma: Vec<f64>` | Log standard deviations |
| `DiscreteTimeContinuousObservation` | `from_x: f64` | Source observation |
|  | `steps: usize` | Steps since the last division event |
|  | `to_x: f64` | Destination observation |

## Core methods

```rust
use indivisible::{DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess, Rng};

let mut model = DiscreteTimeContinuousStateProcess::random(3, 0.5, 0.8, &mut Rng::new(21));

let density = model.transition_log_density(-0.8, 1, -0.2);
let violation = model.indivisibility_violation_steps(1, 2);

let data = vec![DiscreteTimeContinuousObservation {
    from_x: -0.8,
    steps: 1,
    to_x: -0.2,
}];
let (ll, history) = model.fit_with_history(&data, 60, 0.04, 10);

let path = model.sample_trajectory(0.0, &[1, 2, 4, 7], &mut Rng::new(22));
```

| Method | Returns | Purpose |
|---|---|---|
| `new(n_modes, dt_step)` | `Self` | Zero generator and anchors at `0, 1, 2, ...` |
| `random(n_modes, dt_step, scale, rng)` | `Self` | Seeded random generator and emission parameters |
| `transition_matrix_steps(k)` | `Vec<Vec<f64>>` | Modal kernel $\Gamma(k)$ |
| `transition_log_density(from_x, k, to_x)` | `f64` | Log density of one observation |
| `log_likelihood(&data)` | `f64` | Mean log density |
| `fit` / `fit_with_history` | `f64` / `(f64, TrainingHistory)` | Parameter optimization |
| `sample_trajectory(initial_x, steps, rng)` | `Vec<(usize, f64, usize)>` | `(step, x, mode)` triples |
| `indivisibility_violation_steps(k1, k2)` | `f64` | Modal-kernel CK violation |
| `save_json` / `load_json` | `Result<..., ModelIoError>` | JSON persistence |

## Fitting details

The fitted parameter vector packs:

1. independent Hermitian generator parameters;
2. all means `mu`;
3. all `log_sigma` values.

During fitting, `log_sigma` is clamped to `[-4, 2]`. The emission standard deviation is floored at `1e-4` in density and sampling code. These guards keep optimization stable for small datasets.

!!! warning "Nearest-anchor inference"
    `from_x` is mapped to the closest mean; the model does not maintain a posterior over latent modes. Observations far from every anchor can therefore be assigned to a mode that surprises the kernel. Scale or center your data before fitting if needed.

## Sampling

Each sampled path entry includes the latent mode:

```rust
for (step, x, mode) in model.sample_trajectory(0.0, &[2, 5, 9], &mut Rng::new(31)) {
    println!("k={step}, x={x:.3}, mode={mode}");
}
```

The mode is drawn from the column of $\Gamma$ corresponding to the current mode; $x$ is then drawn from that destination mode's Gaussian.

## CLI

```bash
cargo run --release -- dt-cs-demo --modes 3 --epochs 120 --step 1
cargo run --release -- dt-cs-fit values.csv --modes 3 --epochs 150
cargo run --release -- dt-cs-demo --history-out history.json
```

CSV schema:

```csv
from_x,steps,to_x
-0.8,1,-0.2
-0.2,2,0.4
0.4,1,-0.6
```

## See also

- [CT–CS](ct-cs.md) for real-valued intervals.
- [Sampling guide](../guides/sampling.md) for division-event conventions.
