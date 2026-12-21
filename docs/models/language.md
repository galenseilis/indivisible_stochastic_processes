# Indivisible language model

`IndivisibleLanguageModel` is a toy text model that applies the indivisible kernel to token sequences. It demonstrates how **division events** can be derived from syntax rather than supplied externally.

!!! warning "Toy model"
    This model exists to illustrate indivisible latent dynamics in a sequence setting. It is not a competitive language model and should not be used for production text generation.

## Division events

`Vocab::build` lowercases whitespace-separated tokens and marks these tokens as division tokens:

- `.`
- `,`
- `;`
- `and`
- `but`
- `while`

Each clause is treated as one indivisible interval. At a division token, the latent anchor is reset from the initial-state distribution; within a clause, token positions advance the kernel by `dt_step`.

## Model components

| Field | Meaning |
|---|---|
| `n_states` | Number of latent states |
| `vocab_size` | Number of tokens |
| `dt_step` | Latent time advanced per token |
| `init_logits` | Initial-state logits |
| `h_real`, `h_imag` | Hermitian generator |
| `emit_logits` | Token emission logits, `n_states * vocab_size` entries |

The kernel is

$$
\Gamma(k\,\Delta t) = |\exp(-iHk\Delta t)|^2,
$$

where $k$ is the token position within the current clause.

## Build a vocabulary

```rust
use indivisible::Vocab;

let corpus = [
    "the bright wave carries deep memory , while the quiet observer records each phase .",
    "the quantum system evolves without collapse , and the hidden state guides every word .",
];

let (vocab, encoded) = Vocab::build(&corpus);
assert_eq!(encoded.len(), corpus.len());
assert_eq!(vocab.len(), vocab.id_to_word.len());
```

`Vocab` implements `Serialize`/`Deserialize`, but the model's likelihood and sampling methods take a `&Vocab` argument; save the vocabulary alongside the model if you need to reconstruct text later.

## Fit and sample

```rust
use indivisible::{IndivisibleLanguageModel, Rng, Vocab};

let corpus = [
    "a coherent wave links distant events , while a sudden division resets the clock .",
    "the hidden phase carries memory , but the observer sees only one outcome .",
];
let (vocab, encoded) = Vocab::build(&corpus);
let mut model = IndivisibleLanguageModel::new(4, vocab.len(), 0.65, &mut Rng::new(2026));

let before = model.corpus_log_likelihood(&encoded, &vocab);
let (after, history) = model.fit_with_history(&encoded, &vocab, 40, 0.8, 10);

let score = model.indivisibility_score();
let sample = model.sample_sequence(&vocab, 24, &mut Rng::new(99));
println!("{before:.3} -> {after:.3}, score={score:.6}");
println!("{sample}");
```

## Methods

| Method | Purpose |
|---|---|
| `new(n_states, vocab_size, dt_step, rng)` | Seeded random initialization |
| `unistochastic_gamma(elapsed_dt)` | $\Gamma(\Delta t)$ |
| `sentence_log_likelihood(tokens, vocab)` | Exact marginal likelihood of one token sequence |
| `corpus_log_likelihood(corpus, vocab)` | Mean per-token likelihood |
| `fit` / `fit_with_history` | Finite-difference gradient ascent with momentum |
| `sample_sequence(vocab, max_tokens, rng)` | Generate text until `.` or the token limit |
| `indivisibility_score()` | CK violation over one model step |
| `save_json` / `load_json` | JSON persistence |

## Indivisibility score

The score compares the two-step kernel with the square of the one-step kernel:

$$
\sum_{ij}
\left|
\Gamma_{ij}(2\Delta t)
-
\sum_k \Gamma_{ik}(\Delta t)\Gamma_{kj}(\Delta t)
\right|.
$$

Unlike the process models, the language-model optimizer uses momentum `0.85` and does not apply the 100-epoch learning-rate decay.

## CLI

```bash
cargo run --release -- lm-demo --states 4 --epochs 80
cargo run --release -- lm-fit --corpus sentences.txt --states 4 --epochs 100
cargo run --release -- lm-demo --history-out history.json
```

`lm-fit` reads one sentence per non-empty line from `--corpus`; lines beginning with `#` are ignored. The demo uses a built-in corpus.

## See also

- [Concepts](../concepts.md#division-events) for the division-event interpretation.
- [Examples](../examples.md) for the complete runnable program.
