# CLI reference

The binary is named `indivisible`:

```bash
cargo run --release -- <command> [options]
cargo run --release -- help
```

After installation you can invoke `indivisible <command>` directly.

## Commands

| Command | Purpose | Required input |
|---|---|---|
| `dt-ds-demo` | Fit and sample a synthetic DT–DS process | none |
| `dt-ds-fit <csv>` | Fit a DT–DS process | CSV path |
| `dt-cs-demo` | Fit and sample a synthetic DT–CS process | none |
| `dt-cs-fit <csv>` | Fit a DT–CS process | CSV path |
| `ct-ds-demo` | Fit and sample a synthetic CT–DS process | none |
| `ct-ds-fit <csv>` | Fit a CT–DS process | CSV path |
| `ct-cs-demo` | Fit and sample a synthetic CT–CS process | none |
| `ct-cs-fit <csv>` | Fit a CT–CS process | CSV path |
| `lm-demo` | Fit and sample the built-in text corpus | none |
| `lm-fit` | Fit a language model to a text corpus | `--corpus <path>` |
| `help` | Print command and option help | none |

## CSV formats

| Command | Columns | Example |
|---|---|---|
| `dt-ds-fit` | `from_state,steps,to_state` | `0,1,1` |
| `dt-cs-fit` | `from_x,steps,to_x` | `-0.8,2,0.4` |
| `ct-ds-fit` | `from_state,dt,to_state` | `0,0.5,1` |
| `ct-cs-fit` | `from_x,dt,to_x` | `-0.8,0.3,-0.2` |

The parser:

- skips blank lines;
- skips lines beginning with `#`;
- skips the first line if it contains `from`;
- trims whitespace around comma-separated fields;
- reports the line number on parse errors.

!!! warning "No header is required"
    A header is optional. If the first line contains `from`, it is skipped; otherwise it is parsed as data. Keep headers simple and avoid extra metadata lines.

## Options

| Flag | Default | Applies to | Meaning |
|---|---:|---|---|
| `--states <n>` | `3` (`4` for LM) | all | Number of states or latent modes |
| `--modes <n>` | alias of `--states` | all | Same as `--states` |
| `--epochs <n>` | `120` (`80` LM demo, `100` LM fit) | all | Training epochs |
| `--lr <f>` | `0.08` discrete-state, `0.05` continuous-state, `0.8` LM | all | Initial learning rate |
| `--seed <n>` | `42` (`2026` LM) | all | RNG seed |
| `--samples <n>` | `400` (`6` LM) | demos | Synthetic observations or generated samples |
| `--dt <f>` | `0.5` (`0.65` LM) | demos and discrete-time fits | Base step duration or latent token step |
| `--step <n>` | `1` | DT demos | Base integer step used for generated lags |
| `--trajectory <n>` | `10` | process demos | Number of sampled division events |
| `--corpus <path>` | required | `lm-fit` | Text corpus, one sentence per line |
| `--max-tokens <n>` | `24` | LM | Maximum generated tokens per sample |
| `--history-out <path>` | none | all fit/demo commands | Save `TrainingHistory` as JSON |
| `--params-out <path>` | none | all fit/demo commands | Save labeled `ParameterHistory` as JSON |

Flags may appear before or after a positional CSV path. Parse failures fall back to defaults, so check the printed configuration when experimenting.

## Demos

Every process demo:

1. Generates synthetic observations from a hidden model.
2. Prints the ground-truth divisibility violation where applicable.
3. Initializes a new model and reports its log-likelihood.
4. Fits the model and reports the final log-likelihood.
5. Prints the fitted violation score.
6. Samples and prints a trajectory.

Examples:

```bash
cargo run --release -- dt-ds-demo --states 3 --epochs 100 --step 1
cargo run --release -- dt-cs-demo --modes 3 --epochs 120
cargo run --release -- ct-ds-demo --states 3 --epochs 120 --seed 7
cargo run --release -- ct-cs-demo --modes 3 --epochs 120 --trajectory 8
```

## Fit commands

```bash
cargo run --release -- dt-ds-fit transitions.csv --states 3 --epochs 200
cargo run --release -- dt-cs-fit values.csv --modes 4 --lr 0.04
cargo run --release -- ct-ds-fit transitions.csv --states 3
cargo run --release -- ct-cs-fit values.csv --modes 2 --history-out history.json
```

Fit commands print observation count, initial likelihood, and final likelihood. They do not print trajectories and do not save the fitted model; use the library API for model persistence.

## Language model

```bash
cargo run --release -- lm-demo --states 4 --epochs 80
cargo run --release -- lm-fit --corpus sentences.txt --states 4 --epochs 100
```

`lm-fit` ignores empty lines and lines beginning with `#`. Generation stops at `.` or after `--max-tokens`.

## Training history and parameter traces

```bash
cargo run --release -- ct-ds-demo --history-out history.json --params-out params.json
```

`--history-out` writes:

```json
{
  "records": [
    { "epoch": 0, "mean_log_likelihood": -1.2 },
    { "epoch": 1, "mean_log_likelihood": -1.15 }
  ]
}
```

`--params-out` writes:

```json
{
  "labels": ["h_re_0_0", "h_re_1_1", "h_re_0_1", "h_im_0_1"],
  "records": [
    { "epoch": 0, "params": [0.12, -0.08, 0.35, -0.11] },
    { "epoch": 1, "params": [0.13, -0.07, 0.39, -0.14] }
  ]
}
```

Both files include epoch `0`, which holds the parameters before the first update. See [Parameter traces](../guides/parameter-traces.md) and [Save and load](../guides/serialization.md).

## Legacy aliases

These names remain in the CLI but are not needed for new scripts:

| Alias | Equivalent |
|---|---|
| `process-demo`, `discrete-demo` | `ct-ds-demo` |
| `process-fit`, `discrete-fit` | `ct-ds-fit` |
| `continuous-demo` | `ct-cs-demo` |
| `continuous-fit` | `ct-cs-fit` |

## Exit behavior

Unknown commands and invalid inputs print an error and exit with status `1`. `help` exits successfully.
