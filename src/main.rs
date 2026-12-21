#![allow(clippy::too_many_arguments, clippy::get_first)]
#![allow(clippy::needless_range_loop)]
use indivisible::{
    ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess,
    ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation,
    DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess,
    DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation, FitTrace,
    IndivisibleLanguageModel, Rng, Vocab,
};
use std::env;
use std::fs;
use std::process;

fn main() {
    let mut args = env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".to_string());
    let rest: Vec<String> = args.collect();

    let result = match cmd.as_str() {
        "help" | "--help" | "-h" => {
            print_help();
            Ok(())
        }
        // 4 explicit variants
        "dt-ds-demo" => cmd_dt_ds_demo(&rest),
        "dt-ds-fit" => cmd_dt_ds_fit(&rest),
        "dt-cs-demo" => cmd_dt_cs_demo(&rest),
        "dt-cs-fit" => cmd_dt_cs_fit(&rest),
        "ct-ds-demo" => cmd_ct_ds_demo(&rest),
        "ct-ds-fit" => cmd_ct_ds_fit(&rest),
        "ct-cs-demo" => cmd_ct_cs_demo(&rest),
        "ct-cs-fit" => cmd_ct_cs_fit(&rest),
        // Backward-compatible aliases
        "process-demo" | "discrete-demo" => cmd_ct_ds_demo(&rest),
        "process-fit" | "discrete-fit" => cmd_ct_ds_fit(&rest),
        "continuous-demo" => cmd_ct_cs_demo(&rest),
        "continuous-fit" => cmd_ct_cs_fit(&rest),
        "lm-demo" => cmd_lm_demo(&rest),
        "lm-fit" => cmd_lm_fit(&rest),
        _ => {
            eprintln!("Unknown command: {cmd}\n");
            print_help();
            Err("unknown command".to_string())
        }
    };

    if let Err(e) = result {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn print_help() {
    println!(
        r#"indivisible - indivisible (unistochastic) stochastic processes

Implementations are split by TIME x STATE:
  - discrete-time, discrete-state   (dt-ds)
  - discrete-time, continuous-state (dt-cs)
  - continuous-time, discrete-state (ct-ds)
  - continuous-time, continuous-state (ct-cs)

USAGE:
  indivisible <command> [options]

COMMANDS:
  dt-ds-demo / dt-ds-fit   Discrete time, discrete state. CSV: from_state,steps,to_state
  dt-cs-demo / dt-cs-fit   Discrete time, continuous state. CSV: from_x,steps,to_x
  ct-ds-demo / ct-ds-fit   Continuous time, discrete state. CSV: from_state,dt,to_state
  ct-cs-demo / ct-cs-fit   Continuous time, continuous state. CSV: from_x,dt,to_x
  lm-demo / lm-fit         Indivisible language model (discrete-time latent dynamics)
  help

ALIASES:
  process-demo/discrete-demo -> ct-ds-demo
  process-fit/discrete-fit   -> ct-ds-fit
  continuous-demo/fit        -> ct-cs-demo/fit

OPTIONS:
  --states <n>      Discrete states/modes (default: 3)
  --modes <n>       Alias for --states
  --epochs <n>      Training epochs (default: 120)
  --lr <f>          Learning rate (default: 0.08 discrete / 0.05 continuous)
  --seed <n>        RNG seed (default: 42)
  --samples <n>     Synthetic observations for demo (default: 400)
  --dt <f>          Base time step / real dt (default: 0.5)
  --step <n>        Base integer step for discrete-time demos (default: 1)
  --trajectory <n>  Sampled division events (default: 10)
  --corpus <path>   Text corpus (lm-fit)
  --max-tokens <n>  Maximum generated tokens (default: 24, LM only)
  --history-out <p> Save training history as JSON (all fit/demo commands)
  --params-out <p> Save labeled parameter history as JSON (all fit/demo commands)

EXAMPLES:
  indivisible dt-ds-demo --states 3 --epochs 100
  indivisible ct-ds-fit data.csv --states 4
  indivisible ct-cs-demo --modes 3 --epochs 120
  indivisible lm-demo --epochs 60
"#
    );
}

fn get_flag(args: &[String], name: &str) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if args[i] == name {
            return args.get(i + 1).cloned();
        }
        i += 1;
    }
    None
}
fn flag_usize(args: &[String], name: &str, default: usize) -> usize {
    get_flag(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
fn flag_f64(args: &[String], name: &str, default: f64) -> f64 {
    get_flag(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
fn flag_u64(args: &[String], name: &str, default: u64) -> u64 {
    get_flag(args, name)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
fn save_trace_outputs(
    history_out: Option<String>,
    params_out: Option<String>,
    trace: &FitTrace,
) -> Result<(), String> {
    if let Some(path) = history_out {
        trace.history.save_json(&path).map_err(|e| e.to_string())?;
        println!("saved training history to {path}");
    }
    if let Some(path) = params_out {
        trace
            .parameters
            .save_json(&path)
            .map_err(|e| e.to_string())?;
        println!("saved parameter history to {path}");
    }
    Ok(())
}

fn states_or_modes(args: &[String], default: usize) -> usize {
    get_flag(args, "--states")
        .or_else(|| get_flag(args, "--modes"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}
fn positional(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i].starts_with("--") {
            i += 2;
        } else {
            out.push(args[i].clone());
            i += 1;
        }
    }
    out
}

fn cmd_dt_ds_demo(args: &[String]) -> Result<(), String> {
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.08);
    let seed = flag_u64(args, "--seed", 42);
    let n_obs = flag_usize(args, "--samples", 400);
    let dt = flag_f64(args, "--dt", 0.5);
    let base_step = flag_usize(args, "--step", 1).max(1);
    let traj = flag_usize(args, "--trajectory", 10);
    let mut rng = Rng::new(seed);
    let mut true_model =
        DiscreteTimeDiscreteStateProcess::random(n, dt, 1.1, &mut Rng::new(seed ^ 0xA5A5));
    let mut p = true_model.get_params();
    for (i, v) in p.iter_mut().enumerate() {
        *v += ((i * 7 + 3) as f64 * 0.13).sin() * 0.4;
    }
    true_model.set_params(&p);
    let lags = [base_step, base_step * 2, base_step * 3, base_step * 4];
    let mut data = Vec::new();
    for _ in 0..n_obs {
        let from = (rng.next_u64() as usize) % n;
        let steps = lags[(rng.next_u64() as usize) % lags.len()];
        let gamma = true_model.transition_matrix_steps(steps);
        let col: Vec<f64> = (0..n).map(|i| gamma[i][from]).collect();
        let to = rng.sample_categorical(&col);
        data.push(DiscreteTimeTransitionObservation {
            from_state: from,
            steps,
            to_state: to,
        });
    }
    println!("=== Discrete-Time Discrete-State Indivisible Process Demo ===");
    println!("states={n} dt_step={dt} epochs={epochs} lr={lr} observations={n_obs}");
    println!(
        "ground-truth violation k1={},k2={}: {:.6}",
        base_step,
        base_step * 2,
        true_model.indivisibility_violation_steps(base_step, base_step * 2)
    );
    let mut model = DiscreteTimeDiscreteStateProcess::random(n, dt, 0.5, &mut Rng::new(seed + 1));
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    println!(
        "fitted violation k1={},k2={}: {:.6}",
        base_step,
        base_step * 2,
        model.indivisibility_violation_steps(base_step, base_step * 2)
    );
    let mut times = Vec::new();
    let mut t = 0usize;
    for k in 0..traj {
        t += if k % 3 == 0 { base_step * 2 } else { base_step };
        times.push(t);
    }
    let path = model.sample_trajectory((rng.next_u64() as usize) % n, &times, &mut rng);
    println!("sampled trajectory (step, state):");
    for (t, s) in path {
        println!("  k={t:>4}  state={s}");
    }
    Ok(())
}

fn cmd_dt_ds_fit(args: &[String]) -> Result<(), String> {
    let path = positional(args)
        .get(0)
        .ok_or_else(|| "missing CSV path".to_string())?
        .clone();
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.08);
    let seed = flag_u64(args, "--seed", 42);
    let dt = flag_f64(args, "--dt", 0.5);
    let content = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
    let mut data = Vec::new();
    for (ln, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty()
            || line.starts_with('#')
            || (ln == 0 && line.to_lowercase().contains("from"))
        {
            continue;
        }
        let p: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if p.len() < 3 {
            return Err(format!(
                "line {}: expected from_state,steps,to_state",
                ln + 1
            ));
        }
        data.push(DiscreteTimeTransitionObservation {
            from_state: p[0].parse().map_err(|_| "bad from_state")?,
            steps: p[1].parse().map_err(|_| "bad steps")?,
            to_state: p[2].parse().map_err(|_| "bad to_state")?,
        });
    }
    if data.is_empty() {
        return Err("no observations".into());
    }
    let mut model = DiscreteTimeDiscreteStateProcess::random(n, dt, 0.5, &mut Rng::new(seed));
    println!(
        "=== Discrete-Time Discrete-State Fit === file={path} n={} states={n}",
        data.len()
    );
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    Ok(())
}

fn cmd_ct_ds_demo(args: &[String]) -> Result<(), String> {
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.08);
    let seed = flag_u64(args, "--seed", 42);
    let n_obs = flag_usize(args, "--samples", 400);
    let dt = flag_f64(args, "--dt", 0.5);
    let traj = flag_usize(args, "--trajectory", 10);
    let mut rng = Rng::new(seed);
    let mut true_model =
        ContinuousTimeDiscreteStateProcess::random(n, 1.1, &mut Rng::new(seed ^ 0xA5A5));
    let mut p = true_model.get_params();
    for (i, v) in p.iter_mut().enumerate() {
        *v += ((i * 7 + 3) as f64 * 0.13).sin() * 0.4;
    }
    true_model.set_params(&p);
    let lags = [dt * 0.5, dt, dt * 1.7, dt * 2.5];
    let mut data = Vec::new();
    for _ in 0..n_obs {
        let from = (rng.next_u64() as usize) % n;
        let lag = lags[(rng.next_u64() as usize) % lags.len()];
        let gamma = true_model.transition_matrix(lag);
        let col: Vec<f64> = (0..n).map(|i| gamma[i][from]).collect();
        let to = rng.sample_categorical(&col);
        data.push(ContinuousTimeTransitionObservation {
            from_state: from,
            dt: lag,
            to_state: to,
        });
    }
    println!("=== Continuous-Time Discrete-State Indivisible Process Demo ===");
    println!("states={n} epochs={epochs} lr={lr} observations={n_obs}");
    println!(
        "ground-truth violation t1={:.2},t2={:.2}: {:.6}",
        dt,
        dt * 1.3,
        true_model.indivisibility_violation(dt, dt * 1.3)
    );
    let mut model = ContinuousTimeDiscreteStateProcess::random(n, 0.5, &mut Rng::new(seed + 1));
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    println!(
        "fitted violation t1={:.2},t2={:.2}: {:.6}",
        dt,
        dt * 1.3,
        model.indivisibility_violation(dt, dt * 1.3)
    );
    let mut times = Vec::new();
    let mut t = 0.0;
    for k in 0..traj {
        t += if k % 3 == 0 { dt * 1.6 } else { dt * 0.8 };
        times.push(t);
    }
    let path = model.sample_trajectory((rng.next_u64() as usize) % n, &times, &mut rng);
    println!("sampled trajectory (time, state):");
    for (t, s) in path {
        println!("  t={t:>6.2}  state={s}");
    }
    Ok(())
}

fn cmd_ct_ds_fit(args: &[String]) -> Result<(), String> {
    let path = positional(args)
        .get(0)
        .ok_or_else(|| "missing CSV path".to_string())?
        .clone();
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.08);
    let seed = flag_u64(args, "--seed", 42);
    let content = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
    let mut data = Vec::new();
    for (ln, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty()
            || line.starts_with('#')
            || (ln == 0 && line.to_lowercase().contains("from"))
        {
            continue;
        }
        let p: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if p.len() < 3 {
            return Err(format!("line {}: expected from_state,dt,to_state", ln + 1));
        }
        data.push(ContinuousTimeTransitionObservation {
            from_state: p[0].parse().map_err(|_| "bad from_state")?,
            dt: p[1].parse().map_err(|_| "bad dt")?,
            to_state: p[2].parse().map_err(|_| "bad to_state")?,
        });
    }
    if data.is_empty() {
        return Err("no observations".into());
    }
    let mut model = ContinuousTimeDiscreteStateProcess::random(n, 0.5, &mut Rng::new(seed));
    println!(
        "=== Continuous-Time Discrete-State Fit === file={path} n={} states={n}",
        data.len()
    );
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    Ok(())
}

fn cmd_dt_cs_demo(args: &[String]) -> Result<(), String> {
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.05);
    let seed = flag_u64(args, "--seed", 42);
    let n_obs = flag_usize(args, "--samples", 400);
    let dt = flag_f64(args, "--dt", 0.5);
    let base_step = flag_usize(args, "--step", 1).max(1);
    let traj = flag_usize(args, "--trajectory", 10);
    let mut rng = Rng::new(seed);
    let true_model =
        DiscreteTimeContinuousStateProcess::random(n, dt, 1.0, &mut Rng::new(seed ^ 0xBEEF));
    let lags = [base_step, base_step * 2, base_step * 3, base_step * 4];
    let mut data = Vec::new();
    for _ in 0..n_obs {
        let from_x = (rng.next_f64() - 0.5) * 2.0;
        let steps = lags[(rng.next_u64() as usize) % lags.len()];
        // sample from true model
        let j = {
            let mut best = 0;
            let mut bd = f64::INFINITY;
            for i in 0..n {
                let d = (from_x - true_model.mu[i]).abs();
                if d < bd {
                    bd = d;
                    best = i;
                }
            }
            best
        };
        let gamma = true_model.transition_matrix_steps(steps);
        let col: Vec<f64> = (0..n).map(|i| gamma[i][j]).collect();
        let mode = rng.sample_categorical(&col);
        let sigma = true_model.log_sigma[mode].exp().max(1e-4);
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64().max(1e-12);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        data.push(DiscreteTimeContinuousObservation {
            from_x,
            steps,
            to_x: true_model.mu[mode] + sigma * z,
        });
    }
    println!("=== Discrete-Time Continuous-State Indivisible Process Demo ===");
    println!("modes={n} dt_step={dt} epochs={epochs} lr={lr} observations={n_obs}");
    println!(
        "ground-truth modal violation k1={},k2={}: {:.6}",
        base_step,
        base_step * 2,
        true_model.indivisibility_violation_steps(base_step, base_step * 2)
    );
    let mut model = DiscreteTimeContinuousStateProcess::random(n, dt, 0.6, &mut Rng::new(seed + 2));
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    let mut times = Vec::new();
    let mut t = 0usize;
    for k in 0..traj {
        t += if k % 3 == 0 { base_step * 2 } else { base_step };
        times.push(t);
    }
    let path = model.sample_trajectory(0.0, &times, &mut rng);
    println!("sampled trajectory (step, x, mode):");
    for (t, x, m) in path {
        println!("  k={t:>4}  x={x:>8.4}  mode={m}");
    }
    Ok(())
}

fn cmd_dt_cs_fit(args: &[String]) -> Result<(), String> {
    let path = positional(args)
        .get(0)
        .ok_or_else(|| "missing CSV path".to_string())?
        .clone();
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.05);
    let seed = flag_u64(args, "--seed", 42);
    let dt = flag_f64(args, "--dt", 0.5);
    let content = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
    let mut data = Vec::new();
    for (ln, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty()
            || line.starts_with('#')
            || (ln == 0 && line.to_lowercase().contains("from"))
        {
            continue;
        }
        let p: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if p.len() < 3 {
            return Err(format!("line {}: expected from_x,steps,to_x", ln + 1));
        }
        data.push(DiscreteTimeContinuousObservation {
            from_x: p[0].parse().map_err(|_| "bad from_x")?,
            steps: p[1].parse().map_err(|_| "bad steps")?,
            to_x: p[2].parse().map_err(|_| "bad to_x")?,
        });
    }
    if data.is_empty() {
        return Err("no observations".into());
    }
    let mut model = DiscreteTimeContinuousStateProcess::random(n, dt, 0.6, &mut Rng::new(seed));
    println!(
        "=== Discrete-Time Continuous-State Fit === file={path} n={} modes={n}",
        data.len()
    );
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    Ok(())
}

fn cmd_ct_cs_demo(args: &[String]) -> Result<(), String> {
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.05);
    let seed = flag_u64(args, "--seed", 42);
    let n_obs = flag_usize(args, "--samples", 400);
    let dt = flag_f64(args, "--dt", 0.5);
    let traj = flag_usize(args, "--trajectory", 10);
    let mut rng = Rng::new(seed);
    let true_model =
        ContinuousTimeContinuousStateProcess::random(n, 1.0, &mut Rng::new(seed ^ 0xBEEF));
    let lags = [dt * 0.5, dt, dt * 1.7, dt * 2.5];
    let mut data = Vec::new();
    for _ in 0..n_obs {
        let from_x = (rng.next_f64() - 0.5) * 2.0;
        let lag = lags[(rng.next_u64() as usize) % lags.len()];
        let j = {
            let mut best = 0;
            let mut bd = f64::INFINITY;
            for i in 0..n {
                let d = (from_x - true_model.mu[i]).abs();
                if d < bd {
                    bd = d;
                    best = i;
                }
            }
            best
        };
        let gamma = true_model.transition_matrix(lag);
        let col: Vec<f64> = (0..n).map(|i| gamma[i][j]).collect();
        let mode = rng.sample_categorical(&col);
        let sigma = true_model.log_sigma[mode].exp().max(1e-4);
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64().max(1e-12);
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        data.push(ContinuousTimeContinuousObservation {
            from_x,
            dt: lag,
            to_x: true_model.mu[mode] + sigma * z,
        });
    }
    println!("=== Continuous-Time Continuous-State Indivisible Process Demo ===");
    println!("modes={n} epochs={epochs} lr={lr} observations={n_obs}");
    println!(
        "ground-truth modal violation t1={:.2},t2={:.2}: {:.6}",
        dt,
        dt * 1.3,
        true_model.indivisibility_violation(dt, dt * 1.3)
    );
    let mut model = ContinuousTimeContinuousStateProcess::random(n, 0.6, &mut Rng::new(seed + 2));
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    let mut times = Vec::new();
    let mut t = 0.0;
    for k in 0..traj {
        t += if k % 3 == 0 { dt * 1.6 } else { dt * 0.8 };
        times.push(t);
    }
    let path = model.sample_trajectory(0.0, &times, &mut rng);
    println!("sampled trajectory (time, x, mode):");
    for (t, x, m) in path {
        println!("  t={t:>6.2}  x={x:>8.4}  mode={m}");
    }
    Ok(())
}

fn cmd_ct_cs_fit(args: &[String]) -> Result<(), String> {
    let path = positional(args)
        .get(0)
        .ok_or_else(|| "missing CSV path".to_string())?
        .clone();
    let n = states_or_modes(args, 3);
    let epochs = flag_usize(args, "--epochs", 120);
    let lr = flag_f64(args, "--lr", 0.05);
    let seed = flag_u64(args, "--seed", 42);
    let content = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
    let mut data = Vec::new();
    for (ln, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty()
            || line.starts_with('#')
            || (ln == 0 && line.to_lowercase().contains("from"))
        {
            continue;
        }
        let p: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if p.len() < 3 {
            return Err(format!("line {}: expected from_x,dt,to_x", ln + 1));
        }
        data.push(ContinuousTimeContinuousObservation {
            from_x: p[0].parse().map_err(|_| "bad from_x")?,
            dt: p[1].parse().map_err(|_| "bad dt")?,
            to_x: p[2].parse().map_err(|_| "bad to_x")?,
        });
    }
    if data.is_empty() {
        return Err("no observations".into());
    }
    let mut model = ContinuousTimeContinuousStateProcess::random(n, 0.6, &mut Rng::new(seed));
    println!(
        "=== Continuous-Time Continuous-State Fit === file={path} n={} modes={n}",
        data.len()
    );
    println!(
        "initial mean log-likelihood: {:.6}",
        model.log_likelihood(&data)
    );
    let (final_ll, trace) = model.fit_with_trace(&data, epochs, lr, 20.max(epochs / 6));
    println!("final   mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(
        get_flag(args, "--history-out"),
        get_flag(args, "--params-out"),
        &trace,
    )?;
    Ok(())
}

// LM commands
fn builtin_corpus() -> Vec<&'static str> {
    vec![
        "the bright wave carries deep memory , while the quiet observer records each phase .",
        "the quantum system evolves without collapse , and the hidden state guides every word .",
        "a coherent wave links distant events , while a sudden division resets the clock .",
        "the quiet observer measures the system , and the bright wave shifts its phase .",
        "every word reflects a hidden state , while every clause preserves quantum memory .",
        "a sudden division breaks the interference , and the coherent wave begins anew .",
        "the hidden phase carries memory , but the observer sees only one outcome .",
        "a bright signal travels far , while the silent system keeps its rhythm .",
    ]
}
fn cmd_lm_demo(args: &[String]) -> Result<(), String> {
    let history_out = get_flag(args, "--history-out");
    let params_out = get_flag(args, "--params-out");
    run_lm(
        &builtin_corpus(),
        states_or_modes(args, 4),
        flag_usize(args, "--epochs", 80),
        flag_f64(args, "--lr", 0.8),
        flag_u64(args, "--seed", 2026),
        flag_f64(args, "--dt", 0.65),
        flag_usize(args, "--samples", 6),
        flag_usize(args, "--max-tokens", 24),
        history_out,
        params_out,
    )
}
fn cmd_lm_fit(args: &[String]) -> Result<(), String> {
    let path = get_flag(args, "--corpus").ok_or_else(|| "missing --corpus <path>".to_string())?;
    let content = fs::read_to_string(&path).map_err(|e| format!("read {path}: {e}"))?;
    let lines: Vec<&str> = content
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    if lines.is_empty() {
        return Err("empty corpus".into());
    }
    let history_out = get_flag(args, "--history-out");
    let params_out = get_flag(args, "--params-out");
    run_lm(
        &lines,
        states_or_modes(args, 4),
        flag_usize(args, "--epochs", 100),
        flag_f64(args, "--lr", 0.8),
        flag_u64(args, "--seed", 2026),
        flag_f64(args, "--dt", 0.65),
        flag_usize(args, "--samples", 6),
        flag_usize(args, "--max-tokens", 24),
        history_out,
        params_out,
    )
}
fn run_lm(
    corpus: &[&str],
    n_states: usize,
    epochs: usize,
    lr: f64,
    seed: u64,
    dt: f64,
    n_samples: usize,
    max_tokens: usize,
    history_out: Option<String>,
    params_out: Option<String>,
) -> Result<(), String> {
    let (vocab, encoded) = Vocab::build(corpus);
    if vocab.is_empty() {
        return Err("empty vocabulary".into());
    }
    let mut rng = Rng::new(seed);
    let mut model = IndivisibleLanguageModel::new(n_states, vocab.len(), dt, &mut rng);
    println!("=== Indivisible Stochastic Language Model ===");
    println!(
        "sentences={} vocab={} states={} dt={} epochs={} lr={}",
        corpus.len(),
        vocab.len(),
        n_states,
        dt,
        epochs,
        lr
    );
    println!(
        "initial token mean log-likelihood: {:.6}",
        model.corpus_log_likelihood(&encoded, &vocab)
    );
    let (final_ll, trace) = model.fit_with_trace(&encoded, &vocab, epochs, lr, 10.max(epochs / 8));
    println!("final token mean log-likelihood: {final_ll:.6}");
    save_trace_outputs(history_out, params_out, &trace)?;
    println!(
        "indivisibility score (CK violation): {:.6}",
        model.indivisibility_score()
    );
    println!("\n--- samples ---");
    for i in 0..n_samples {
        println!(
            "[{}] {}",
            i + 1,
            model.sample_sequence(&vocab, max_tokens, &mut rng)
        );
    }
    Ok(())
}
