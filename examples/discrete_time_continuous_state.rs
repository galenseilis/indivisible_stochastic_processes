use indivisible::{DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess, Rng};

fn main() {
    // Discrete time (integer steps), continuous observed values.
    let mut rng = Rng::new(21);
    let mut model = DiscreteTimeContinuousStateProcess::random(3, 0.5, 0.8, &mut rng);

    // Synthetic observations: (from_x, steps_since_division, to_x)
    let data = vec![
        DiscreteTimeContinuousObservation {
            from_x: -0.8,
            steps: 1,
            to_x: -0.2,
        },
        DiscreteTimeContinuousObservation {
            from_x: -0.2,
            steps: 1,
            to_x: 0.4,
        },
        DiscreteTimeContinuousObservation {
            from_x: 0.4,
            steps: 2,
            to_x: -0.6,
        },
        DiscreteTimeContinuousObservation {
            from_x: -0.6,
            steps: 3,
            to_x: 0.9,
        },
        DiscreteTimeContinuousObservation {
            from_x: 0.9,
            steps: 1,
            to_x: 0.1,
        },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.04, 20);
    println!("discrete-time / continuous-state");
    println!("mean log-likelihood: {before:.4} -> {after:.4}");
    println!(
        "modal indivisibility violation (k1=1, k2=2): {:.6}",
        model.indivisibility_violation_steps(1, 2)
    );

    let path = model.sample_trajectory(0.0, &[1, 2, 4, 7, 8], &mut Rng::new(22));
    println!("sampled trajectory (step, x, mode):");
    for (step, x, mode) in path {
        println!("  k={step:>2}  x={x:>7.4}  mode={mode}");
    }
}
