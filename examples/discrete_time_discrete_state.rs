use indivisible::{DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation, Rng};

fn main() {
    // Discrete time (integer steps), discrete observed states.
    let mut rng = Rng::new(7);
    let mut model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.8, &mut rng);

    // Synthetic observations: (from_state, steps_since_division, to_state)
    let data = vec![
        DiscreteTimeTransitionObservation {
            from_state: 0,
            steps: 1,
            to_state: 1,
        },
        DiscreteTimeTransitionObservation {
            from_state: 1,
            steps: 1,
            to_state: 2,
        },
        DiscreteTimeTransitionObservation {
            from_state: 2,
            steps: 2,
            to_state: 0,
        },
        DiscreteTimeTransitionObservation {
            from_state: 0,
            steps: 3,
            to_state: 2,
        },
        DiscreteTimeTransitionObservation {
            from_state: 2,
            steps: 1,
            to_state: 1,
        },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.08, 20);
    println!("discrete-time / discrete-state");
    println!("mean log-likelihood: {before:.4} -> {after:.4}");
    println!(
        "indivisibility violation (k1=1, k2=2): {:.6}",
        model.indivisibility_violation_steps(1, 2)
    );

    let path = model.sample_trajectory(0, &[1, 2, 4, 7, 8], &mut Rng::new(8));
    println!("sampled trajectory (step, state):");
    for (step, state) in path {
        println!("  k={step:>2}  state={state}");
    }
}
