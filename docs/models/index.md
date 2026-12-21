# Models

The crate exposes a $2\times2$ matrix of process implementations plus a language model built on the same kernel.

## Selection guide

|  | **Discrete state** | **Continuous state** |
|---|---|---|
| **Discrete time** | [DT–DS](dt-ds.md) | [DT–CS](dt-cs.md) |
| **Continuous time** | [CT–DS](ct-ds.md) | [CT–CS](ct-cs.md) |

Choose by asking two questions:

1. **Is time observed as steps or durations?**
    - Steps (for example, turns, days, tokens between divisions): discrete time.
    - Real durations or irregular sampling intervals: continuous time.
2. **Is the observed state categorical or real-valued?**
    - Categorical labels: discrete state.
    - Scalar measurements: continuous state via latent Gaussian modes.

## Shared design

Every process implements:

- Construction from explicit parameters or a seeded random initialization.
- A transition kernel built from a Hermitian generator $H$.
- `log_likelihood` for a dataset of observations.
- `fit` and `fit_with_history` for maximum-likelihood training.
- `sample_trajectory` for generating paths at supplied division events.
- `save_json` and `load_json` for persistence.

Discrete-state models expose public transition matrices directly. Continuous-state models also expose `transition_log_density` for scoring a single observation.

## API names at a glance

| Page | Process type | Observation type | Kernel method | Violation method |
|---|---|---|---|---|
| [DT–DS](dt-ds.md) | `DiscreteTimeDiscreteStateProcess` | `DiscreteTimeTransitionObservation` | `transition_matrix_steps` | `indivisibility_violation_steps` |
| [DT–CS](dt-cs.md) | `DiscreteTimeContinuousStateProcess` | `DiscreteTimeContinuousObservation` | `transition_matrix_steps` | `indivisibility_violation_steps` |
| [CT–DS](ct-ds.md) | `ContinuousTimeDiscreteStateProcess` | `ContinuousTimeTransitionObservation` | `transition_matrix` | `indivisibility_violation` |
| [CT–CS](ct-cs.md) | `ContinuousTimeContinuousStateProcess` | `ContinuousTimeContinuousObservation` | `transition_matrix` | `indivisibility_violation` |

All types are re-exported at the crate root, so you can import them with `use indivisible::{...}`.

## Language model

[IndivisibleLanguageModel](language.md) uses discrete-time latent dynamics between syntactic division events. It is a toy model intended to demonstrate how division events can be embedded in a sequence model, not a competitive text model.

## Parameter storage

The generator $H$ is serialized as `h_real` and `h_imag` vectors. The public `get_params`/`set_params` methods on discrete-state models expose the independent real and imaginary degrees of freedom; continuous-state models pack generator, means, and log-standard-deviations internally for fitting. See the relevant model page and the [API reference](../reference/api.md).
