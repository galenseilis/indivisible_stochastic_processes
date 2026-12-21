use indivisible::{ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess, Rng};

fn main() {
    // Continuous time (real dt), continuous observed values.
    let mut rng = Rng::new(31);
    let mut model = ContinuousTimeContinuousStateProcess::random(3, 0.8, &mut rng);

    // Synthetic observations: (from_x, dt, to_x)
    let data = vec![
        ContinuousTimeContinuousObservation {
            from_x: -0.8,
            dt: 0.3,
            to_x: -0.2,
        },
        ContinuousTimeContinuousObservation {
            from_x: -0.2,
            dt: 0.3,
            to_x: 0.4,
        },
        ContinuousTimeContinuousObservation {
            from_x: 0.4,
            dt: 0.7,
            to_x: -0.6,
        },
        ContinuousTimeContinuousObservation {
            from_x: -0.6,
            dt: 1.1,
            to_x: 0.9,
        },
        ContinuousTimeContinuousObservation {
            from_x: 0.9,
            dt: 0.4,
            to_x: 0.1,
        },
    ];

    let before = model.log_likelihood(&data);
    let after = model.fit(&data, 60, 0.04, 20);
    println!("continuous-time / continuous-state");
    println!("mean log-likelihood: {before:.4} -> {after:.4}");
    println!(
        "modal indivisibility violation (t1=0.3, t2=0.5): {:.6}",
        model.indivisibility_violation(0.3, 0.5)
    );

    let path = model.sample_trajectory(0.0, &[0.2, 0.5, 1.0, 1.6, 2.1], &mut Rng::new(32));
    println!("sampled trajectory (time, x, mode):");
    for (t, x, mode) in path {
        println!("  t={t:>4.2}  x={x:>7.4}  mode={mode}");
    }
}
