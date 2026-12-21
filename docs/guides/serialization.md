# Save and load

Every model and training history uses `serde` JSON serialization. This makes artifacts inspectable and portable across machines.

## Models

Each model type provides instance and associated methods:

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, Rng};

let model = ContinuousTimeDiscreteStateProcess::random(3, 0.8, &mut Rng::new(1));
model.save_json("model.json").unwrap();

let loaded = ContinuousTimeDiscreteStateProcess::load_json("model.json").unwrap();
```

The same API exists on:

- `DiscreteTimeDiscreteStateProcess`
- `DiscreteTimeContinuousStateProcess`
- `ContinuousTimeDiscreteStateProcess`
- `ContinuousTimeContinuousStateProcess`
- `IndivisibleLanguageModel`

!!! important "The JSON does not record the Rust type"
    `load_json` reconstructs the type you call it on. Keep track of which model produced a file. Loading the wrong type may fail or silently produce structurally valid but semantically wrong data.

## Example model JSON

A two-state continuous-time, discrete-state model has this shape:

```json
{
  "n_states": 2,
  "h_real": [0.12, -0.3, -0.3, -0.08],
  "h_imag": [0.0, 0.17, -0.17, 0.0]
}
```

The vectors are row-major representations of the Hermitian generator. Discrete-time models also store `dt_step`; continuous-state models additionally store `mu` and `log_sigma`.

## Training history

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng, TrainingHistory};

let mut model = ContinuousTimeDiscreteStateProcess::random(2, 0.5, &mut Rng::new(1));
let data = vec![ContinuousTimeTransitionObservation {
    from_state: 0,
    dt: 0.5,
    to_state: 1,
}];
let (_ll, history) = model.fit_with_history(&data, 10, 0.05, 0);

history.save_json("history.json").unwrap();
let loaded = TrainingHistory::load_json("history.json").unwrap();
assert_eq!(loaded.records, history.records);
```

History JSON:

```json
{
  "records": [
    { "epoch": 0, "mean_log_likelihood": -0.6931471805599453 },
    { "epoch": 1, "mean_log_likelihood": -0.6512 }
  ]
}
```

## Parameter traces

`fit_with_trace` returns a `FitTrace` that bundles the likelihood history with a labeled parameter history:

```rust
trace.save_json("fit-trace.json").unwrap();
let loaded = indivisible::FitTrace::load_json("fit-trace.json").unwrap();
```

The parameter history can also be saved on its own:

```rust
trace.parameters.save_json("params.json").unwrap();
let loaded = indivisible::ParameterHistory::load_json("params.json").unwrap();
```

See [Parameter traces](parameter-traces.md) for the JSON shape and label ordering.

## CLI history export

All demo and fit commands accept `--history-out` and `--params-out`:

```bash
cargo run --release -- dt-ds-demo --history-out dt-ds-history.json --params-out dt-ds-params.json
cargo run --release -- ct-ds-fit transitions.csv --history-out ct-ds-history.json
cargo run --release -- lm-fit --corpus sentences.txt --params-out lm-params.json
```

The CLI does not currently save fitted models automatically. Use the library API when you need model artifacts.

## Language-model vocabulary

`Vocab` is serializable too:

```rust
use indivisible::{io::save_json, Vocab};

let corpus = ["a bright wave carries memory ."];
let (vocab, _encoded) = Vocab::build(&corpus);
save_json(&vocab, "vocab.json").unwrap();
```

The model does not embed the vocabulary, so save both if you want to reconstruct generated text after loading.

## Error handling

`save_json` and `load_json` return `Result<_, ModelIoError>`:

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ModelIoError};

match ContinuousTimeDiscreteStateProcess::load_json("model.json") {
    Ok(model) => println!("states: {}", model.n_states),
    Err(ModelIoError::Io(err)) => eprintln!("file problem: {err}"),
    Err(ModelIoError::Json(err)) => eprintln!("schema problem: {err}"),
}
```

`ModelIoError` implements `Display` and `std::error::Error`.

## Versioning

The serialized structures do not include a schema version. There are no compatibility guarantees while the project has no users; keep model files paired with the crate revision that produced them. If long-lived artifacts are needed, wrap them in your own versioned envelope.

## See also

- [API reference](../reference/api.md#serialization)
- [Get started](../get-started.md#capture-training-history)
