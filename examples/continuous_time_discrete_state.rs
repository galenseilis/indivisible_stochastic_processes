use indivisible::{ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation, Rng};

fn main() {
    // Continuous time (real dt), discrete observed states.
    let mut rng = Rng::new(11);
    let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.8, &mut rng);

    // Synthetic observations: (from_state, dt, to_state)
    let data = vec![
        ContinuousTimeTransitionObservation {
            from_state: 0,
            dt: 0.3,
            to_state: 1,
        },
        ContinuousTimeTransitionObservation {
            from_state: 1,
            dt: 0.3,
            to_state: 2,
        },
        ContinuousTimeTransitionObservation {
            from_state: 2,
            dt: 0.7,
            to_state: 0,
        },
        ContinuousTimeTransitionObservation {
            from_state: 0,
            dt: 1.1,
            to_state: 2,
        },
        ContinuousTimeTransitionObservation {
            from_state: 2,
            dt: 0.4,
            to_state: 1,
        },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.08, 20);
    println!("continuous-time / discrete-state");
    println!("mean log-likelihood: {before:.4} -> {after:.4}");
    println!(
        "indivisibility violation (t1=0.3, t2=0.5): {:.6}",
        model.indivisibility_violation(0.3, 0.5)
    );

    let path = model.sample_trajectory(0, &[0.2, 0.5, 1.0, 1.6, 2.1], &mut Rng::new(12));
    println!("sampled trajectory (time, state):");
    for (t, state) in path {
        println!("  t={t:>4.2}  state={state}");
    }
}
