# Concepts

This page defines what the library means by an *indivisible stochastic process* and how that idea is implemented.

## From a Hermitian generator to a stochastic kernel

A finite process has $n$ states. Let $H$ be an $n\times n$ Hermitian matrix and define

$$
U(t) = e^{-iHt}.
$$

Because $H$ is Hermitian, $U(t)$ is unitary. Taking squared magnitudes elementwise gives

$$
\Gamma_{ij}(t) = |U_{ij}(t)|^2.
$$

The result is a **unistochastic** matrix: each row and each column sums to one, so it is a valid stochastic matrix. In this crate, $\Gamma_{ij}$ is read as the probability of moving from column state $j$ to row state $i$:

$$
P(i \mid j, t) = \Gamma_{ij}(t).
$$

!!! note "Why elementwise squaring matters"
    Squaring $|U_{ij}|^2$ discards phases. The full unitary composition $U(t_1+t_2)=U(t_2)U(t_1)$ therefore does not imply the same identity for $\Gamma$.

## Divisibility and Chapman–Kolmogorov composition

A homogeneous Markov process satisfies

$$
\Gamma(t_1+t_2) = \Gamma(t_2)\,\Gamma(t_1).
$$

This property says that the two-step transition can be reconstructed from two one-step transitions. A general unistochastic kernel has no such guarantee:

$$
\Gamma(t_1+t_2) \neq \Gamma(t_2)\Gamma(t_1).
$$

When composition fails, the intermediate time cannot be treated as an ordinary conditioning point without changing the process. The dynamics are **indivisible** over that interval; in the language-model example this is used as a non-Markovianity signal.

!!! warning "A score is local to a split"
    Zero violation at one pair $(t_1,t_2)$ does not prove divisibility for all splits. The library reports the violation you ask for; choose splits relevant to your sampling or data-collection intervals.

See [Indivisibility scores](guides/indivisibility.md) for the exact metric and examples.

## Division events

An indivisible process is specified at **division events**: moments where the process is re-conditioned on an observed or latent state. Between events, transition probabilities come directly from $\Gamma(\Delta t)$; at an event, a new interval starts from the sampled or observed state.

```mermaid
timeline
    title Trajectory with division events
    section Latent interval 1
        t = 0 : state a
        t = t1 : state b
    section Latent interval 2
        t = t1 : division event
        t = t2 : state c
    section Latent interval 3
        t = t2 : division event
        t = t3 : state d
```

The sampling APIs ask you to supply the event times explicitly:

- Discrete time: absolute integer steps `&[usize]`.
- Continuous time: absolute real times `&[f64]`.
- Language model: division tokens in the vocabulary trigger resets automatically.

The first sample is always the supplied initial state at time `0`. Each subsequent transition uses the elapsed time since the previous event.

## Time handling

| Variant | Time value | Kernel call | Step convention |
|---|---|---|---|
| Discrete | `k` | `transition_matrix_steps(k)` | $t = k\,\Delta t_{\text{step}}$ |
| Continuous | `t` | `transition_matrix(t)` | $t$ is already in model time units |

Discrete-time models store `dt_step`; continuous-time models take real elapsed `dt` directly. Both are implemented with the same Hermitian-generator construction.

## State handling

### Discrete state

Observed states are integer indices `0..n_states`. A transition observation is `(from_state, elapsed_time, to_state)`, and fitting maximizes

$$
\frac{1}{N}\sum_{m=1}^{N}\log \Gamma[\text{to}_m][\text{from}_m](\Delta t_m).
$$

### Continuous state

Continuous-state models introduce `n_modes` latent discrete modes. The modes evolve indivisibly under $\Gamma$, and each mode $i$ has a Gaussian anchor $\mathcal N(\mu_i,\sigma_i^2)$. The observation density is

$$
p(x \mid j, \Delta t)
=
\sum_i \Gamma_{ij}(\Delta t)\,\mathcal N(x;\mu_i,\sigma_i^2),
$$

where $j$ is inferred as the latent mode whose mean $\mu_j$ is nearest to `from_x`. Sampling draws a destination mode from $\Gamma$, then draws $x$ from that mode's Gaussian.

!!! info "A deliberate simplification"
    The latent mode of an observed real value is not inferred by a full filtering pass. The nearest-anchor rule keeps the example transparent and fast. If you need richer emission models, this is the first component to replace.

## Fitting

All models optimize their parameters by finite-difference gradient ascent on mean log-likelihood. `fit` returns the final score; `fit_with_history` also returns epoch-zero and per-epoch records. See [Fitting](guides/fitting.md) for convergence advice and cost considerations.

## Persistence

Models and training histories derive `Serialize`/`Deserialize` through `serde`. `save_json` writes pretty JSON and `load_json` reconstructs the value. See [Save and load](guides/serialization.md).

## A small mental model

```text
H (Hermitian generator)
  -> U(t) = exp(-i H t)        unitary
  -> Gamma(t) = |U(t)|^2       stochastic, unistochastic
  -> transitions at divisions  trajectories / likelihoods
  -> Gamma(t1+t2) vs Gamma(t2)Gamma(t1)  indivisibility score
```

The crate keeps this pipeline explicit so that each stage can be inspected, serialized, or replaced.
