# Indivisible Stochastic Processes

A small Rust library and CLI for fitting, sampling, and diagnosing **indivisible (unistochastic) stochastic processes** in the Barandes style. Narrative documentation is built with [Zensical](https://zensical.org/).

Core kernel (Hermitian generator `H`):

- `Gamma_{ij}(t) = |<i| exp(-i * H * t) |j>|^2`

`Gamma(t)` is stochastic for each `t`, but is **not required** to satisfy Chapman–Kolmogorov composition (`Gamma(t1+t2) = Gamma(t2) * Gamma(t1)`). Violations indicate indivisibility / non-Markovianity. Dynamics are conditioned at *division events*.

## Implementations (4-way split: time × state)

The crate provides four implementations:

1. **Discrete time, discrete state** — `DiscreteTimeDiscreteStateProcess`  
   - module: `process::discrete_time::discrete_state`
   - time: integer steps `k` with fixed `dt_step` (`t = k * dt_step`)
   - observations: `from_state, steps, to_state`

2. **Discrete time, continuous state** — `DiscreteTimeContinuousStateProcess`  
   - module: `process::discrete_time::continuous_state`
   - time: integer steps `k`
   - state: real-valued `x`, emitted from a Gaussian mixture whose latent mode kernel is indivisible
   - observations: `from_x, steps, to_x`

3. **Continuous time, discrete state** — `ContinuousTimeDiscreteStateProcess`  
   - module: `process::continuous_time::discrete_state`
   - time: real-valued `dt`
   - observations: `from_state, dt, to_state`

4. **Continuous time, continuous state** — `ContinuousTimeContinuousStateProcess`  
   - module: `process::continuous_time::continuous_state`
   - time: real-valued `dt`
   - state: real-valued `x` via indivisible latent-mode Gaussian mixture
   - observations: `from_x, dt, to_x`

Also included: `IndivisibleLanguageModel` (toy text model with indivisible latent dynamics and division events at clause boundaries).

## Build

```bash
cargo build --release
```

## Documentation

The narrative documentation is a [Zensical](https://zensical.org/) site published at
<https://galenseilis.github.io/indivisible_stochastic_processes/>.

To preview it locally:

```bash
pip install zensical
zensical serve
```

## CLI

```bash
cargo run -- help

# Discrete time, discrete state
cargo run -- dt-ds-demo --states 3 --epochs 120 --step 1
cargo run -- dt-ds-fit data.csv --states 3 --epochs 200

# Discrete time, continuous state
cargo run -- dt-cs-demo --modes 3 --epochs 120 --step 1
cargo run -- dt-cs-fit data.csv --modes 3 --epochs 150

# Continuous time, discrete state
cargo run -- ct-ds-demo --states 3 --epochs 120
cargo run -- ct-ds-fit data.csv --states 3 --epochs 200

# Continuous time, continuous state
cargo run -- ct-cs-demo --modes 3 --epochs 120
cargo run -- ct-cs-fit data.csv --modes 3 --epochs 150

# Language model
cargo run -- lm-demo --states 4 --epochs 80
```

Add `--history-out history.json --params-out params.json` to any fit or demo command to save the likelihood history and the labeled per-epoch parameter trace. The library equivalent is `fit_with_trace`.

## Examples

Runnable library examples (fit + sample) for each variant:

```bash
cargo run --example discrete_time_discrete_state
cargo run --example discrete_time_continuous_state
cargo run --example continuous_time_discrete_state
cargo run --example continuous_time_continuous_state
cargo run --example language_model
```

Aliases (backward compatible): `process-demo`/`discrete-demo` -> `ct-ds-demo`, `process-fit`/`discrete-fit` -> `ct-ds-fit`, `continuous-demo/fit` -> `ct-cs-*`.

## CSV formats

- `dt-ds`: `from_state,steps,to_state`
- `dt-cs`: `from_x,steps,to_x`
- `ct-ds`: `from_state,dt,to_state`
- `ct-cs`: `from_x,dt,to_x`

(`steps` is an integer number of time steps since the last division event; `dt` is real-valued.)

## Library usage (example)

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

fn main() {
    let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.5, &mut Rng::new(1));
    let data = vec![
        ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 },
        ContinuousTimeTransitionObservation { from_state: 1, dt: 1.0, to_state: 2 },
    ];
    let ll = model.fit(&data, 100, 0.08, 20);
    println!("ll={ll} violation={}", model.indivisibility_violation(0.5, 0.7));
}
```

## Saving training history

`fit` returns the final mean log-likelihood. Use `fit_with_history` to also capture per-epoch history:

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

let mut model = ContinuousTimeDiscreteStateProcess::random(2, 0.5, &mut Rng::new(1));
let data = vec![ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 }];
let (final_ll, history) = model.fit_with_history(&data, 10, 0.05, 0);
history.save_json("history.json").unwrap();
let _ = (final_ll, history);
```

The CLI can also save history: `indivisible ct-ds-demo --history-out history.json`.

## Saving and loading models

All model types implement JSON save/load:

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, Rng};

let model = ContinuousTimeDiscreteStateProcess::random(3, 0.8, &mut Rng::new(1));
model.save_json("model.json").unwrap();
let loaded = ContinuousTimeDiscreteStateProcess::load_json("model.json").unwrap();
let _ = loaded;
```

The same API is available for the other 3 process variants and `IndivisibleLanguageModel`.

## Notes

- Small, numerically simple implementation (dense matrices, finite-difference gradients, Taylor-series `expm`) for experimentation/clarity.
- Continuous-state models are latent-mode indivisible Gaussian-mixture processes (simple but extensible).
- Model serialization uses `serde`/JSON for portability and inspection.
