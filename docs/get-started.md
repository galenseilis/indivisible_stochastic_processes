# Get started

This page takes you from a fresh checkout to a fitted model and a sampled trajectory.

## Requirements

- Rust stable with Cargo
- Python 3.11+ if you want to build or preview these Zensical docs locally

The Rust crate uses `serde` and `serde_json` for persistence; no external BLAS or linear-algebra backend is required.

## Install and build

```bash
git clone https://github.com/galenseilis/indivisible_stochastic_processes.git
cd indivisible_stochastic_processes
cargo build --release
```

The workspace produces two artifacts:

| Artifact | Name | Purpose |
|---|---|---|
| Library | `indivisible` | Rust API for models, fitting, sampling, and I/O |
| Binary | `indivisible` | Command-line demos and dataset fitting |

Add the library to another crate with:

```toml
[dependencies]
indivisible_stochastic_processes = { git = "https://github.com/galenseilis/indivisible_stochastic_processes" }
```

The crate name for `use` statements is `indivisible`:

```rust
use indivisible::Rng;
```

## Run a demo

```bash
cargo run --release -- help
cargo run --release -- dt-ds-demo --states 3 --epochs 120
cargo run --release -- ct-ds-demo --states 3 --epochs 120
cargo run --release -- ct-cs-demo --modes 3 --epochs 120
cargo run --release -- lm-demo --epochs 80
```

A demo prints:

1. Configuration and observation count.
2. A ground-truth indivisibility violation where applicable.
3. Initial and final mean log-likelihoods.
4. The fitted violation score.
5. A sampled trajectory or generated text.

## Fit a CSV dataset

Create `transitions.csv`:

```csv
from_state,dt,to_state
0,0.5,1
1,1.0,2
2,0.25,2
```

Then fit a continuous-time, discrete-state model:

```bash
cargo run --release -- ct-ds-fit transitions.csv --states 3 --epochs 200 --seed 7
```

Every variant has its own CSV schema; see [CSV formats](reference/cli.md#csv-formats).

## Capture training history

Add `--history-out` to any demo or fit command:

```bash
cargo run --release -- ct-ds-demo --history-out history.json
```

The resulting JSON contains one record per logged epoch, beginning with epoch `0`:

```json
{
  "records": [
    { "epoch": 0, "mean_log_likelihood": -1.204815 },
    { "epoch": 1, "mean_log_likelihood": -1.181302 }
  ]
}
```

## Use the library

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

fn main() {
    let mut rng = Rng::new(42);
    let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.8, &mut rng);

    let data = vec![
        ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 },
        ContinuousTimeTransitionObservation { from_state: 1, dt: 0.5, to_state: 2 },
    ];

    let (final_ll, history) = model.fit_with_history(&data, 50, 0.08, 10);
    history.save_json("history.json").unwrap();

    let path = model.sample_trajectory(0, &[0.5, 1.0, 1.5], &mut Rng::new(7));
    println!("ll={final_ll:.4}, path={path:?}");
}
```

## Run the test suite

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all
cargo doc --no-deps
```

## Preview these docs

Zensical is distributed as a Python package:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install zensical
zensical serve
```

Open <http://localhost:8000>. Run `zensical build --clean` to produce the static site in `site/`.

## Where to go next

- [Concepts](concepts.md) explains why the kernel is not required to compose.
- [Models](models/index.md) helps choose a variant.
- [Fitting](guides/fitting.md) covers data, optimization, and convergence.
- [Examples](examples.md) contains complete programs.
