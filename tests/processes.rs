#![allow(clippy::needless_range_loop)]
use indivisible::{
    ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess,
    ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation,
    DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess,
    DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation, IndivisibleLanguageModel,
    Rng, Vocab,
};

fn assert_stochastic_matrix(gamma: &[Vec<f64>]) {
    let n = gamma.len();
    for j in 0..n {
        let col_sum: f64 = (0..n).map(|i| gamma[i][j]).sum();
        assert!((col_sum - 1.0).abs() < 1e-6, "column {j} sum {col_sum}");
        for i in 0..n {
            assert!(gamma[i][j] >= -1e-9, "negative prob");
            assert!(gamma[i][j] <= 1.0 + 1e-9, "prob > 1");
        }
    }
}

#[test]
fn dt_discrete_state_kernel_and_fit() {
    let mut rng = Rng::new(1);
    let mut true_model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 1.0, &mut rng);
    // make it structured
    let mut p = true_model.get_params();
    for (i, v) in p.iter_mut().enumerate() {
        *v += (i as f64 * 0.2).sin() * 0.3;
    }
    true_model.set_params(&p);

    let g = true_model.transition_matrix_steps(2);
    assert_stochastic_matrix(&g);
    let viol = true_model.indivisibility_violation_steps(1, 2);
    assert!(viol >= 0.0);

    // synthetic data
    let mut data = Vec::new();
    let mut s = Rng::new(2);
    for _ in 0..120 {
        let from = (s.next_u64() as usize) % 3;
        let steps = [1usize, 2, 3][(s.next_u64() as usize) % 3];
        let gamma = true_model.transition_matrix_steps(steps);
        let col: Vec<f64> = (0..3).map(|i| gamma[i][from]).collect();
        let to = s.sample_categorical(&col);
        data.push(DiscreteTimeTransitionObservation {
            from_state: from,
            steps,
            to_state: to,
        });
    }
    let mut model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.4, &mut Rng::new(3));
    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 20, 0.08, 0);
    assert!(after.is_finite());
    assert!(
        after >= before - 0.2,
        "fit should not degrade badly: {before} -> {after}"
    );

    let path = model.sample_trajectory(0, &[1, 2, 4, 5], &mut Rng::new(4));
    assert_eq!(path.len(), 5);
    assert_eq!(path[0], (0, 0));
    assert!(path.windows(2).all(|w| w[1].0 >= w[0].0));
}

#[test]
fn ct_discrete_state_kernel_and_fit() {
    let mut rng = Rng::new(10);
    let mut true_model = ContinuousTimeDiscreteStateProcess::random(3, 1.0, &mut rng);
    let mut p = true_model.get_params();
    for (i, v) in p.iter_mut().enumerate() {
        *v += (i as f64 * 0.17).cos() * 0.4;
    }
    true_model.set_params(&p);

    let g = true_model.transition_matrix(0.7);
    assert_stochastic_matrix(&g);
    assert!(true_model.indivisibility_violation(0.3, 0.5) >= 0.0);

    let mut data = Vec::new();
    let mut s = Rng::new(11);
    for _ in 0..120 {
        let from = (s.next_u64() as usize) % 3;
        let dt = [0.2, 0.5, 1.0][(s.next_u64() as usize) % 3];
        let gamma = true_model.transition_matrix(dt);
        let col: Vec<f64> = (0..3).map(|i| gamma[i][from]).collect();
        let to = s.sample_categorical(&col);
        data.push(ContinuousTimeTransitionObservation {
            from_state: from,
            dt,
            to_state: to,
        });
    }
    let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.4, &mut Rng::new(12));
    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 20, 0.08, 0);
    assert!(after >= before - 0.2);

    let path = model.sample_trajectory(1, &[0.2, 0.5, 1.0], &mut Rng::new(13));
    assert_eq!(path.len(), 4);
    assert_eq!(path[0].1, 1);
}

#[test]
fn dt_continuous_state_density_and_fit() {
    let true_model = DiscreteTimeContinuousStateProcess::random(3, 0.5, 1.0, &mut Rng::new(20));
    let g = true_model.transition_matrix_steps(2);
    assert_stochastic_matrix(&g);

    // synthetic observations
    let mut rng = Rng::new(21);
    let mut data = Vec::new();
    for _ in 0..120 {
        let from_x = (rng.next_f64() - 0.5) * 2.0;
        let steps = [1usize, 2, 4][(rng.next_u64() as usize) % 3];
        // sample to_x
        let j = {
            let mut best = 0;
            let mut bd = f64::INFINITY;
            for i in 0..3 {
                let d = (from_x - true_model.mu[i]).abs();
                if d < bd {
                    bd = d;
                    best = i;
                }
            }
            best
        };
        let gamma = true_model.transition_matrix_steps(steps);
        let col: Vec<f64> = (0..3).map(|i| gamma[i][j]).collect();
        let mode = rng.sample_categorical(&col);
        let sigma = true_model.log_sigma[mode].exp();
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64().max(1e-12);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        data.push(DiscreteTimeContinuousObservation {
            from_x,
            steps,
            to_x: true_model.mu[mode] + sigma * z,
        });
    }

    let mut model = DiscreteTimeContinuousStateProcess::random(3, 0.5, 0.5, &mut Rng::new(22));
    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 15, 0.03, 0);
    assert!(after.is_finite());
    assert!(after > before - 0.5);

    let lp = model.transition_log_density(0.0, 1, 0.1);
    assert!(lp.is_finite());
    let path = model.sample_trajectory(0.0, &[1, 2, 4], &mut Rng::new(23));
    assert_eq!(path.len(), 4);
}

#[test]
fn ct_continuous_state_density_and_fit() {
    let true_model = ContinuousTimeContinuousStateProcess::random(3, 1.0, &mut Rng::new(30));
    let g = true_model.transition_matrix(0.7);
    assert_stochastic_matrix(&g);
    assert!(true_model.indivisibility_violation(0.2, 0.4) >= 0.0);

    let mut rng = Rng::new(31);
    let mut data = Vec::new();
    for _ in 0..120 {
        let from_x = (rng.next_f64() - 0.5) * 2.0;
        let dt = [0.2, 0.5, 1.0][(rng.next_u64() as usize) % 3];
        let j = {
            let mut best = 0;
            let mut bd = f64::INFINITY;
            for i in 0..3 {
                let d = (from_x - true_model.mu[i]).abs();
                if d < bd {
                    bd = d;
                    best = i;
                }
            }
            best
        };
        let gamma = true_model.transition_matrix(dt);
        let col: Vec<f64> = (0..3).map(|i| gamma[i][j]).collect();
        let mode = rng.sample_categorical(&col);
        let sigma = true_model.log_sigma[mode].exp();
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64().max(1e-12);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        data.push(ContinuousTimeContinuousObservation {
            from_x,
            dt,
            to_x: true_model.mu[mode] + sigma * z,
        });
    }

    let mut model = ContinuousTimeContinuousStateProcess::random(3, 0.5, &mut Rng::new(32));
    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 15, 0.03, 0);
    assert!(after.is_finite());
    assert!(after > before - 0.5);
    let path = model.sample_trajectory(0.0, &[0.2, 0.5, 1.0], &mut Rng::new(33));
    assert_eq!(path.len(), 4);
}

#[test]
fn language_model_fit_and_sample() {
    let corpus = [
        "the bright wave carries deep memory , while the quiet observer records each phase .",
        "the quantum system evolves without collapse , and the hidden state guides every word .",
        "a coherent wave links distant events , while a sudden division resets the clock .",
        "the quiet observer measures the system , and the bright wave shifts its phase .",
    ];
    let (vocab, encoded) = Vocab::build(&corpus);
    assert!(!vocab.is_empty());
    let mut rng = Rng::new(99);
    let mut model = IndivisibleLanguageModel::new(3, vocab.len(), 0.6, &mut rng);
    let before = model.corpus_log_likelihood(&encoded, &vocab);
    let after = model.fit(&encoded, &vocab, 10, 0.6, 0);
    assert!(after.is_finite());
    assert!(after >= before - 0.5);
    let s = model.sample_sequence(&vocab, 12, &mut rng);
    assert!(!s.is_empty());
    let score = model.indivisibility_score();
    assert!(score.is_finite() && score >= 0.0);
}
