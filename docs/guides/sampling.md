# Sampling

Sampling is explicit about division events. You provide event times; the model returns states observed at those events plus the initial state.

## Division events are absolute

The sampling APIs take a slice of **absolute** times or steps, not durations:

```rust
let path = model.sample_trajectory(0, &[2, 5, 9], &mut Rng::new(7));
// intervals: 0..2, 2..5, 5..9
```

The result includes the initial state at time `0`, so `path.len() == division_events.len() + 1`.

| Model | Input | Output |
|---|---|---|
| DT–DS | `&[usize]`, absolute steps | `Vec<(usize, usize)>` — `(step, state)` |
| DT–CS | `&[usize]`, absolute steps | `Vec<(usize, f64, usize)>` — `(step, x, mode)` |
| CT–DS | `&[f64]`, absolute times | `Vec<(f64, usize)>` — `(time, state)` |
| CT–CS | `&[f64]`, absolute times | `Vec<(f64, f64, usize)>` — `(time, x, mode)` |

!!! note "Monotonicity"
    Continuous-time sampling clamps negative increments to zero. Pass increasing times to make the intended trajectory unambiguous; integer steps use `saturating_sub` similarly.

## One sampling interval

For an interval from $t$ to $t'$:

1. Compute $\Gamma(\Delta t)$ with $\Delta t=t'-t$.
2. Select the destination state or latent mode from the column for the current state.
3. For continuous-state models, draw $x$ from the destination Gaussian.
4. Append the result and continue from the new state or mode.

## Discrete-state example

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, Rng};

let model = ContinuousTimeDiscreteStateProcess::random(3, 0.5, &mut Rng::new(1));
let path = model.sample_trajectory(0, &[0.5, 1.0, 1.5, 2.5], &mut Rng::new(2));

for (time, state) in path {
    println!("t={time:.2} state={state}");
}
```

## Continuous-state example

```rust
use indivisible::{ContinuousTimeContinuousStateProcess, Rng};

let model = ContinuousTimeContinuousStateProcess::random(3, 0.8, &mut Rng::new(3));
let path = model.sample_trajectory(0.0, &[0.25, 0.75, 1.5], &mut Rng::new(4));

for (time, x, mode) in path {
    println!("t={time:.2} x={x:.3} mode={mode}");
}
```

The returned mode is useful for inspecting the latent process, even though fitting only sees `from_x` and `to_x`.

## Discrete-time example

```rust
use indivisible::{DiscreteTimeDiscreteStateProcess, Rng};

let model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.8, &mut Rng::new(5));
let path = model.sample_trajectory(0, &[1, 3, 6, 8], &mut Rng::new(6));
```

The model's `dt_step` converts steps into latent time, but the sampling API still uses integer step indices.

## Language-model sampling

`IndivisibleLanguageModel::sample_sequence` does not take division positions. It detects division tokens from the `Vocab`:

```rust
use indivisible::{IndivisibleLanguageModel, Rng, Vocab};

let corpus = ["a coherent wave links distant events , while a sudden division resets the clock ."];
let (vocab, encoded) = Vocab::build(&corpus);
let model = IndivisibleLanguageModel::new(4, vocab.len(), 0.65, &mut Rng::new(7));

let text = model.sample_sequence(&vocab, 24, &mut Rng::new(99));
println!("{text}");
```

Generation stops at `.` or after `max_tokens`. A division token resets the latent anchor; ordinary tokens advance the latent clock by one step.

## Reproducibility

`Rng` is a small deterministic generator. Reuse the same seed to reproduce sampling:

```rust
let mut rng = Rng::new(42);
let a = model.sample_trajectory(0, &[1, 2, 3], &mut rng.clone());

let mut rng = Rng::new(42);
let b = model.sample_trajectory(0, &[1, 2, 3], &mut rng);
assert_eq!(a, b);
```

Use different seeds for independent replicates. Fitting also consumes random values only during `random(...)` initialization, so save the initialization seed alongside fitted models.

## CLI sampling

Demos sample trajectories automatically:

```bash
cargo run --release -- dt-ds-demo --trajectory 12
cargo run --release -- ct-ds-demo --trajectory 12
cargo run --release -- dt-cs-demo --trajectory 12
cargo run --release -- ct-cs-demo --trajectory 12
```

`--seed` controls both synthetic data creation and the sampling stream. `lm-demo` uses `--samples` and `--max-tokens` instead.

## See also

- [Concepts](../concepts.md#division-events) for the interpretation of divisions.
- [Model pages](../models/index.md) for type-specific output tuples.
