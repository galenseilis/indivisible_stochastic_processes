# Project

This page describes the repository layout, implementation choices, verification workflow, and known limitations.

## Repository layout

```text
indivisible_stochastic_processes/
├── Cargo.toml
├── zensical.toml
├── src/
│   ├── lib.rs                  # crate root and public re-exports
│   ├── main.rs                 # indivisible CLI
│   ├── complex.rs              # minimal complex arithmetic and matrix exponential
│   ├── io.rs                   # JSON save/load helpers and ModelIoError
│   ├── rng.rs                  # deterministic RNG
│   ├── training.rs             # TrainingRecord and TrainingHistory
│   ├── language.rs             # Vocab and IndivisibleLanguageModel
│   └── process/
│       ├── mod.rs
│       └── discrete_time|continuous_time/
│           └── discrete_state|continuous_state.rs
├── examples/                   # five runnable fit/sample programs
├── tests/
│   ├── processes.rs            # behavior tests for models and language model
│   └── save_load.rs            # model and history serialization tests
├── docs/                       # this Zensical site
├── .github/workflows/
│   ├── ci.yml                  # format, clippy, tests, rustdoc
│   └── docs.yml                # build and deploy documentation
├── README.md
└── LICENSE                     # MIT
```

## Dependencies

The crate uses two Rust dependencies:

| Dependency | Purpose |
|---|---|
| `serde` with `derive` | Derive serialization for models, observations, vocabularies, and history |
| `serde_json` | Pretty JSON output and parsing |

Complex arithmetic, the matrix exponential, and random sampling are implemented locally in `src/complex.rs` and `src/rng.rs`; no external BLAS or linear-algebra backend is needed.

## Implementation notes

### Kernel construction

`CMatrix::expm` uses a truncated Taylor series with a fixed number of terms. It is adequate for small dense matrices and the parameter scales used in the examples. It is not a general-purpose, adaptive matrix-exponential routine.

### Parameterization

The Hermitian generator is stored as two row-major vectors, `h_real` and `h_imag`. Discrete-state models expose independent real and imaginary degrees of freedom through `get_params` and `set_params`. Continuous-state models pack the generator together with means and log standard deviations for fitting.

### Gradients

Fitting uses central finite differences with step `1e-5`. Each parameter requires two likelihood evaluations per epoch, so cost grows quickly with state count and vocabulary size. See [Fitting](guides/fitting.md).

### Numerical guards

- Transition probabilities are clipped at `1e-12` before logarithms.
- Emission standard deviations are floored at `1e-4`.
- `log_sigma` is clamped to `[-4, 2]` during continuous-state fitting.
- Continuous-time sampling clamps negative elapsed intervals to zero.

These guards favor stability in small examples over strict numerical rigor.

### Continuous-state approximation

The latent mode behind `from_x` is approximated by the nearest Gaussian anchor. A full filtering posterior would be more expressive but more complex. This choice keeps the API small and the implementation inspectable.

## Verification

Run the complete Rust check locally:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all
cargo doc --no-deps
```

CI runs the same commands on every push and pull request. `cargo test --all` includes:

- likelihood improvement for each process variant;
- indivisibility score behavior;
- trajectory lengths and deterministic sampling;
- language-model likelihood, fitting, and generation;
- round-trip JSON save/load for every model and training history.

The CLI is exercised through its demos and fit commands during development; the CLI argument parser is intentionally simple and uses fallback defaults for malformed values.

## Documentation workflow

The narrative docs are native Zensical Markdown configured by `zensical.toml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install zensical
zensical serve      # local preview at http://localhost:8000
zensical build --clean
```

The generated site is written to `site/` and is ignored by Git. On pushes to `main`, `.github/workflows/docs.yml` builds the site with Zensical and deploys it to GitHub Pages.

Documentation conventions:

- Start every page with a single H1.
- Prefer task-oriented headings and short tables over long prose.
- Keep code examples importable and consistent with the current public API.
- Use admonitions for caveats, not for core explanations.
- Use MathJax delimiters `\\(...\\)` and `\\[...\\]` for equations.
- Update `zensical.toml` nav whenever a page is added.

Rustdoc remains the signature-level source of truth:

```bash
cargo doc --no-deps --open
```

## Versioning and compatibility

The crate is version `0.1.0`. There are no backward-compatibility guarantees while the project has no users. Public names, JSON schemas, and documentation may change freely.

Legacy CLI aliases still work, but new scripts should use the explicit `dt-ds-*`, `dt-cs-*`, `ct-ds-*`, `ct-cs-*`, and `lm-*` command names.

## Known limitations

- Dense matrices and a fixed-term Taylor exponential limit scalability.
- Finite-difference fitting is slower and less precise than analytic gradients or autodifferentiation.
- Continuous-state latent-mode inference uses a nearest-anchor heuristic rather than filtering.
- The language model is a toy demonstration, not a competitive text model.
- Model JSON has no schema version field.
- Indivisibility scores are descriptive diagnostics without confidence intervals.
- The CLI does not save fitted models; use the library API for that.

These limitations are deliberate scope choices. The code favors transparency so each component can be inspected, serialized, or replaced.

## Contributing

A useful contribution typically falls into one of these categories:

1. Add a test that captures a behavior before changing code.
2. Keep public API changes reflected in the crate docs, `README.md`, and this site.
3. Update both the example and the matching guide when behavior changes.
4. Run the full verification command list before opening a pull request.

## License

This project is distributed under the [MIT License](https://github.com/galenseilis/indivisible_stochastic_processes/blob/main/LICENSE).
