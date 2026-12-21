# Parameter traces

A *parameter trace* records the full model parameter vector at every epoch of a fit. Unlike the likelihood history, it lets you inspect optimization paths, restarts, and early stopping decisions.

## The three fit methods

| Method | Returns | Use when |
|---|---|---|
| `fit` | `f64` | You only need the final likelihood |
| `fit_with_history` | `(f64, TrainingHistory)` | You want the likelihood curve |
| `fit_with_trace` | `(f64, FitTrace)` | You also want parameters at each epoch |

`FitTrace` contains both a `TrainingHistory` and a labeled `ParameterHistory`. The two histories align exactly:

- epoch `0` is recorded before any parameter update;
- epoch `k + 1` is recorded after epoch `k` completes;
- `trace.history.records[i].epoch == trace.parameters.records[i].epoch`.

## Example

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.5, &mut Rng::new(1));
let data = vec![
    ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 },
    ContinuousTimeTransitionObservation { from_state: 1, dt: 0.7, to_state: 2 },
];

let (final_ll, trace) = model.fit_with_trace(&data, 100, 0.08, 0);

for (ll, params) in trace
    .history
    .records
    .iter()
    .zip(&trace.parameters.records)
{
    println!(
        "epoch={} ll={:.6} h_re_0_0={:.6}",
        ll.epoch, ll.mean_log_likelihood, params.params[0]
    );
}

assert_eq!(Some(final_ll), trace.final_log_likelihood());
assert_eq!(trace.parameters.labels[0], "h_re_0_0");
```

The final recorded parameters match `model.get_params()` after fitting.

## Reading the labels

Every process and language model exposes `get_params()` and `set_params(&params)`, and every parameter record uses the same ordering.

| Model family | Parameter order |
|---|---|
| Discrete state | Hermitian generator only: `h_re_i_i`, then `h_re_i_j` and `h_im_i_j` for `i < j` |
| Continuous state | Hermitian generator, then `mu_i`, then `log_sigma_i` |
| Language model | `init_logit_i`, Hermitian generator, then `emit_logit_state_word` |

The Hermitian labels come from `hermitian_param_labels(n)`. The imaginary parts of the diagonal are fixed at zero, so they are not free parameters. Language-model emission labels include the actual vocabulary word, for example `emit_logit_0_while`.

For a continuous-state model with `n_modes`, the parameter count is `n_modes^2 + 2 * n_modes`. For a language model with `n_states` and vocabulary size `V`, it is `n_states + n_states^2 + n_states * V`.

## JSON shape

`FitTrace` implements `Serialize`/`Deserialize` and can be saved directly:

```rust
trace.save_json("fit-trace.json").unwrap();
let loaded = indivisible::FitTrace::load_json("fit-trace.json").unwrap();
```

The file looks like this:

```json
{
  "history": {
    "records": [
      { "epoch": 0, "mean_log_likelihood": -1.2048 },
      { "epoch": 1, "mean_log_likelihood": -1.1813 }
    ]
  },
  "parameters": {
    "labels": ["h_re_0_0", "h_re_1_1", "h_re_0_1", "h_im_0_1"],
    "records": [
      { "epoch": 0, "params": [0.12, -0.08, 0.35, -0.11] },
      { "epoch": 1, "params": [0.13, -0.07, 0.39, -0.14] }
    ]
  }
}
```

See [Save and load](serialization.md) for the other serializable artifacts.

!!! note "Comparing floats after round-trip"
    JSON round-trips preserve double-precision values but can differ by one unit in the last place. Compare loaded traces with a small tolerance in tests rather than exact `f64` equality.

## CLI export

Every demo and fit command accepts `--params-out`:

```bash
cargo run --release -- ct-ds-demo --history-out history.json --params-out params.json
cargo run --release -- lm-fit --corpus sentences.txt --params-out params.json
```

The CLI writes a `ParameterHistory` to `--params-out` and a `TrainingHistory` to `--history-out`. The paths are independent; use either or both.

!!! warning "Trace size grows with training"
    A trace stores `epochs + 1` full parameter vectors. Long language-model fits with large vocabularies can produce large files. Reduce `--epochs` or restrict tracing to exploratory runs when storage is a concern.

## Restoring a recorded state

Because parameters are packed consistently, a recorded vector can be restored with `set_params`:

```rust
let initial = trace.parameters.params_at(0).unwrap();
let mut restarted = ContinuousTimeDiscreteStateProcess::new(3);
restarted.set_params(initial);
```

This is useful for branching a fit from an earlier epoch. Recreate any vocabulary before restoring a language model, since its emission parameter count depends on `vocab_size`.

## See also

- [Fitting](fitting.md) for optimizer details and convergence advice.
- [API reference](../reference/api.md#training-history-and-traces) for exact types.
- [CLI reference](../reference/cli.md) for `--params-out`.
