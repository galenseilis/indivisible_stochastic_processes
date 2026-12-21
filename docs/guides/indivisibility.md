# Indivisibility scores

An indivisibility score measures how far the kernel is from Chapman–Kolmogorov composition at a chosen time split.

## Definition

For a discrete-state model:

$$
S(t_1,t_2)
=
\sum_{i,j}
\left|
\Gamma_{ij}(t_1+t_2)
-
\sum_k \Gamma_{ik}(t_2)\Gamma_{kj}(t_1)
\right|.
$$

The discrete-time methods take step counts instead of real times. Continuous-state models compute the same quantity on the **latent modal kernel**, not on emitted real values. The language model compares a two-step kernel with the square of its one-step kernel.

## Methods by model

| Model | Method | Arguments |
|---|---|---|
| DT–DS | `indivisibility_violation_steps` | `k1, k2` |
| DT–CS | `indivisibility_violation_steps` | `k1, k2` |
| CT–DS | `indivisibility_violation` | `t1, t2` |
| CT–CS | `indivisibility_violation` | `t1, t2` |
| Language model | `indivisibility_score` | none; uses `dt_step` |

## Example

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, Rng};

let model = ContinuousTimeDiscreteStateProcess::random(3, 0.5, &mut Rng::new(1));

for (t1, t2) in [(0.25, 0.25), (0.5, 0.7), (1.0, 0.25)] {
    let score = model.indivisibility_violation(t1, t2);
    println!("split=({t1},{t2}) score={score:.6}");
}
```

## Interpretation

- **Zero**: composition holds exactly at that split. This is consistent with divisibility there, but does not prove it for all intervals.
- **Small positive**: near-Markovian at the chosen scale.
- **Large positive**: the two-step kernel cannot be reconstructed from the two one-step kernels; intermediate conditioning would change the process.

!!! warning "The score is descriptive, not a hypothesis test"
    There is no sampling distribution, confidence interval, or noise model attached to the score. Treat it as a diagnostic quantity for the fitted kernel.

## Comparing scores fairly

The score is a raw $\ell_1$ sum over an $n\times n$ matrix. It generally grows with the number of states because more entries are summed.

Compare scores only when:

- the state or mode count is the same;
- the split times or step counts are comparable;
- the same model family and emission convention are used.

For cross-model comparisons where counts differ, report the count and split alongside the score rather than relying on the number alone.

## Fitting and scores

The optimizer is not given an explicit penalty for divisibility violation. It fits transition likelihood only, so a score may rise or fall after training.

```rust
use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.5, &mut Rng::new(1));
let data = vec![
    ContinuousTimeTransitionObservation { from_state: 0, dt: 0.5, to_state: 1 },
    ContinuousTimeTransitionObservation { from_state: 1, dt: 0.7, to_state: 2 },
];

let before = model.indivisibility_violation(0.5, 0.7);
model.fit(&data, 60, 0.08, 0);
let after = model.indivisibility_violation(0.5, 0.7);

println!("violation: {before:.6} -> {after:.6}");
```

The CLI demos print ground-truth and fitted violations to demonstrate this pattern.

## Why phases matter

If the kernel were built from the unitary $U$ itself, composition would always hold. Elementwise squaring removes phase information:

$$
|U_{ij}|^2 \text{ does not retain enough information to compose like } U.
$$

This is the source of indivisibility in the model family used here. See [Concepts](../concepts.md).

## Practical checklist

1. Choose splits that match observation intervals or division-event intervals.
2. Report the split and count explicitly.
3. Compute scores for several splits, not just one.
4. Compare before and after fitting.
5. Do not interpret a nonzero score as evidence that the fitted likelihood is poor; the two objectives are different.
6. Remember that continuous-state scores describe the latent modes.

## See also

- [Model pages](../models/index.md) for method names.
- [Fitting](fitting.md) for what the optimizer actually maximizes.
