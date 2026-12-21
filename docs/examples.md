# Examples

Every example is a complete program in `examples/`. Run one with:

```bash
cargo run --example <name>
```

All examples use a seeded `Rng`, fit a small synthetic dataset, print the likelihood change and indivisibility score, and sample a trajectory.

| Example name | Model | Source |
|---|---|---|
| `discrete_time_discrete_state` | DT–DS | [`examples/discrete_time_discrete_state.rs`](https://github.com/galenseilis/indivisible_stochastic_processes/blob/main/examples/discrete_time_discrete_state.rs) |
| `discrete_time_continuous_state` | DT–CS | [`examples/discrete_time_continuous_state.rs`](https://github.com/galenseilis/indivisible_stochastic_processes/blob/main/examples/discrete_time_continuous_state.rs) |
| `continuous_time_discrete_state` | CT–DS | [`examples/continuous_time_discrete_state.rs`](https://github.com/galenseilis/indivisible_stochastic_processes/blob/main/examples/continuous_time_discrete_state.rs) |
| `continuous_time_continuous_state` | CT–CS | [`examples/continuous_time_continuous_state.rs`](https://github.com/galenseilis/indivisible_stochastic_processes/blob/main/examples/continuous_time_continuous_state.rs) |
| `language_model` | Indivisible LM | [`examples/language_model.rs`](https://github.com/galenseilis/indivisible_stochastic_processes/blob/main/examples/language_model.rs) |

## Discrete time, discrete state

```bash
cargo run --example discrete_time_discrete_state
```

```rust
use indivisible::{DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation, Rng};

fn main() {
    let mut rng = Rng::new(7);
    let mut model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.8, &mut rng);

    let data = vec![
        DiscreteTimeTransitionObservation { from_state: 0, steps: 1, to_state: 1 },
        DiscreteTimeTransitionObservation { from_state: 1, steps: 1, to_state: 2 },
        DiscreteTimeTransitionObservation { from_state: 2, steps: 2, to_state: 0 },
        DiscreteTimeTransitionObservation { from_state: 0, steps: 3, to_state: 2 },
        DiscreteTimeTransitionObservation { from_state: 2, steps: 1, to_state: 1 },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.08, 20);
    println!("mean log-likelihood: {before:.4} -> {after:.4}");
    println!(
        "violation: {:.6}",
        model.indivisibility_violation_steps(1, 2)
    );

    let path = model.sample_trajectory(0, &[1, 2, 4, 7, 8], &mut Rng::new(8));
    println!("sampled trajectory: {path:?}");
}
```

The observation `steps` value is an integer lag since the last division event. The sampled path uses absolute steps `1, 2, 4, 7, 8`, so the intervals are 1, 1, 2, 3, and 1 steps.

## Discrete time, continuous state

```bash
cargo run --example discrete_time_continuous_state
```

```rust
use indivisible::{DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess, Rng};

fn main() {
    let mut model = DiscreteTimeContinuousStateProcess::random(3, 0.5, 0.8, &mut Rng::new(21));
    let data = vec![
        DiscreteTimeContinuousObservation { from_x: -0.8, steps: 1, to_x: -0.2 },
        DiscreteTimeContinuousObservation { from_x: -0.2, steps: 1, to_x: 0.4 },
        DiscreteTimeContinuousObservation { from_x: 0.4, steps: 2, to_x: -0.6 },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.04, 20);
    println!("mean log density: {before:.4} -> {after:.4}");

    let path = model.sample_trajectory(0.0, &[1, 2, 4, 7, 8], &mut Rng::new(22));
    for (step, x, mode) in path {
        println!("k={step} x={x:.4} mode={mode}");
    }
}
```

The printed `mode` is the latent Gaussian component selected at each division event.

## Continuous time, discrete state

```bash
cargo run --example continuous_time_discrete_state
```

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

fn main() {
    let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.8, &mut Rng::new(11));
    let data = vec![
        ContinuousTimeTransitionObservation { from_state: 0, dt: 0.3, to_state: 1 },
        ContinuousTimeTransitionObservation { from_state: 1, dt: 0.3, to_state: 2 },
        ContinuousTimeTransitionObservation { from_state: 2, dt: 0.7, to_state: 0 },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.08, 20);
    println!("mean log-likelihood: {before:.4} -> {after:.4}");
    println!(
        "violation: {:.6}",
        model.indivisibility_violation(0.3, 0.5)
    );

    let path = model.sample_trajectory(0, &[0.2, 0.5, 1.0, 1.6, 2.1], &mut Rng::new(12));
    println!("sampled trajectory: {path:?}");
}
```

Use this variant when durations vary continuously instead of lying on a fixed integer grid.

## Continuous time, continuous state

```bash
cargo run --example continuous_time_continuous_state
```

```rust
use indivisible::{ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess, Rng};

fn main() {
    let mut model = ContinuousTimeContinuousStateProcess::random(3, 0.8, &mut Rng::new(31));
    let data = vec![
        ContinuousTimeContinuousObservation { from_x: -0.8, dt: 0.3, to_x: -0.2 },
        ContinuousTimeContinuousObservation { from_x: -0.2, dt: 0.3, to_x: 0.4 },
        ContinuousTimeContinuousObservation { from_x: 0.4, dt: 0.7, to_x: -0.6 },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.04, 20);
    println!("mean log density: {before:.4} -> {after:.4}");
    println!(
        "modal violation: {:.6}",
        model.indivisibility_violation(0.3, 0.5)
    );

    let path = model.sample_trajectory(0.0, &[0.2, 0.5, 1.0], &mut Rng::new(32));
    for (time, x, mode) in path {
        println!("t={time:.2} x={x:.4} mode={mode}");
    }
}
```

The indivisibility score describes the latent modal kernel, not the Gaussian emissions.

## Language model

```bash
cargo run --example language_model
```

The shipped example uses a longer corpus so that fitting has repeated syntactic divisions. The essential pattern is:

```rust
use indivisible::{IndivisibleLanguageModel, Rng, Vocab};

fn main() {
    let corpus = [
        "a coherent wave links distant events , while a sudden division resets the clock .",
        "the hidden phase carries memory , but the observer sees only one outcome .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
    ];

    let (vocab, encoded) = Vocab::build(&corpus);
    let mut model = IndivisibleLanguageModel::new(4, vocab.len(), 0.65, &mut Rng::new(2026));

    let before = model.corpus_log_likelihood(&encoded, &vocab);
    let after = model.fit(&encoded, &vocab, 40, 0.8, 10);
    println!("token mean log-likelihood: {before:.4} -> {after:.4}");
    println!("score: {:.6}", model.indivisibility_score());

    let samples = model.sample_sequence(&vocab, 20, &mut Rng::new(99));
    println!("{samples}");
}
```

Punctuation and conjunctions in `Vocab` mark division events; ordinary tokens advance the latent kernel within a clause.

## Fitting with history

Continuing from any process example above, replace `fit` with `fit_with_history` to capture the training curve:

```rust
let (final_ll, history) = model.fit_with_history(&data, 60, 0.04, 10);
history.save_json("history.json").unwrap();
assert_eq!(Some(final_ll), history.final_log_likelihood());
```

See [Save and load](guides/serialization.md) for the JSON shape.

## Troubleshooting examples

| Problem | Check |
|---|---|
| Likelihood does not improve | Increase epochs, try a different seed, or adjust `--lr` |
| Continuous-state fit looks flat | Center/scale the observations and try fewer modes |
| Sample path seems short | Sampling events are absolute; include the final event you want |
| Text generation repeats a phrase | Expected for this toy model; increase corpus diversity or latent states |

## See also

- [Get started](get-started.md) for installation and CLI commands.
- [Models](models/index.md) for choosing a variant.
- [Fitting](guides/fitting.md) for optimizer details.
- [Project](project.md) for repository layout and tests.
