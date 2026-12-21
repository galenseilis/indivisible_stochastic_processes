# Fitting

All five models maximize mean log-likelihood with finite-difference gradient ascent. This guide explains what the optimizer accepts, what it returns, and how to use it reliably.

## The common signature

For the four process models, fitting takes:

```rust
fit(&mut self, dataset: &[Observation], epochs: usize, lr: f64, verbose_every: usize) -> f64
fit_with_history(&mut self, dataset: &[Observation], epochs: usize, lr: f64, verbose_every: usize)
    -> (f64, TrainingHistory)
```

The language model additionally takes `&Vocab` between the dataset and optimizer settings.

!!! warning "Fitting mutates the model"
    Both methods update parameters in place. Clone the model first if you need to preserve the initialization.

## Arguments

| Argument | Meaning | Practical guidance |
|---|---|---|
| `dataset` | Transition or sentence observations | Must match the model variant |
| `epochs` | Gradient-ascent iterations | Start with 50–200 for small demos |
| `lr` | Initial learning rate | Roughly `0.08` for discrete-state models, `0.04–0.05` for continuous-state models, `0.8` for the language model |
| `verbose_every` | Print cadence | `0` disables logging; print every 10–20 epochs while exploring |

Process models decay the learning rate by 10% every 100 epochs. The language model instead applies momentum `0.85` with a constant learning rate.

## What is optimized

### Discrete state

Each observation contributes $\log\Gamma[\text{to}][\text{from}](\Delta t)$. Parameters are the independent entries of the Hermitian generator.

### Continuous state

Each observation contributes a mixture log density. Parameters include the generator, Gaussian means, and log standard deviations. `log_sigma` is constrained during training, and standard deviations have a lower floor.

### Language model

The objective is mean per-token log-likelihood, marginalizing latent states within each clause. Parameters include initial logits, generator entries, and emission logits.

## Return value and history

`fit` returns the final mean log-likelihood. `fit_with_history` returns that same value plus a `TrainingHistory` containing:

- one record for epoch `0`, computed before any updates;
- one record after each epoch.

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.5, &mut Rng::new(1));
let data = vec![
    ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 },
    ContinuousTimeTransitionObservation { from_state: 1, dt: 1.0, to_state: 2 },
];

let (ll, history) = model.fit_with_history(&data, 100, 0.08, 10);
assert_eq!(history.records.first().unwrap().epoch, 0);
assert_eq!(history.records.last().unwrap().epoch, 100);
assert_eq!(Some(ll), history.final_log_likelihood());
history.save_json("history.json").unwrap();
```

Use the history to detect plateaus, divergence, or sudden drops. See [Save and load](serialization.md).

## Parameter traces

Use `fit_with_trace` when you also need the parameter vector at epoch `0` and after every update. It returns `(final_ll, FitTrace)`, where `FitTrace` contains both the likelihood history and a labeled parameter history:

```rust
let initial = model.get_params();
let (ll, trace) = model.fit_with_trace(&data, 100, 0.08, 0);
assert_eq!(Some(ll), trace.final_log_likelihood());
assert_eq!(trace.parameters.params_at(0).unwrap(), initial.as_slice());
```

See [Parameter traces](parameter-traces.md) for labels, JSON format, and the CLI `--params-out` flag.

## Data preparation

Use the observation struct for your variant:

| Model | Observation fields |
|---|---|
| DT–DS | `from_state`, `steps`, `to_state` |
| DT–CS | `from_x`, `steps`, `to_x` |
| CT–DS | `from_state`, `dt`, `to_state` |
| CT–CS | `from_x`, `dt`, `to_x` |

For the CLI, supply these as CSV columns. See [CLI reference](../reference/cli.md#csv-formats).

!!! tip "Match intervals to assumptions"
    A discrete-time model treats every observation with the same `steps` value identically. A continuous-time model can distinguish `dt = 0.25` from `dt = 0.5`. Use the representation that reflects how data were collected.

## Computational cost

For each epoch, the optimizer evaluates the likelihood twice per parameter using a central finite difference. Each likelihood evaluation computes a dense matrix exponential of size $n\times n$.

This is fine for small state counts but grows quickly:

- discrete-state parameter count is $n^2$;
- continuous-state parameter count is $n^2 + 2n$;
- language-model parameter count is $n + n^2 + n\,|\text{vocab}|$.

For large vocabularies or state spaces, expect fitting to be slow. The implementation prioritizes clarity over throughput.

## Practical workflow

1. **Start with a demo.** Run the CLI demo for your variant to see realistic output.
2. **Choose a seed.** `Rng` is deterministic; record the seed with your results.
3. **Try several restarts.** Finite-difference ascent can settle in local optima.
4. **Inspect the curve.** A flat history can mean a small learning rate, an unidentifiable model, or mis-specified intervals.
5. **Check divisibility.** Compare the score before and after fitting at relevant splits.
6. **Persist artifacts.** Save the model, training history, and `Vocab` used for text data.

## Common problems

| Symptom | Likely cause | What to try |
|---|---|---|
| Likelihood is `NaN` | Invalid parameter scale or overflow | Reduce `lr`, use fewer parameters, reinitialize |
| No improvement | `lr` too small or gradient near zero | Increase `lr`, try another seed, check data variation |
| Oscillation or divergence | `lr` too large | Reduce `lr`, add more observations |
| Continuous-state fit stuck | Poor Gaussian anchor placement | Center/scale data, try a different mode count |
| Perfect-looking training score | Too many parameters for the data | Reduce state or mode count and validate on held-out data |

## API links

- [API reference](../reference/api.md)
- [Discrete-state models](../models/dt-ds.md), [CT–DS](../models/ct-ds.md)
- [Continuous-state models](../models/dt-cs.md), [CT–CS](../models/ct-cs.md)
- [Language model](../models/language.md)
