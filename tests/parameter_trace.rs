use indivisible::{
    ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess,
    ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation,
    DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess,
    DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation, FitTrace,
    IndivisibleLanguageModel, ParameterHistory, Rng, Vocab,
};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_path(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "indivisible_trace_{name}_{}_{nanos}.json",
        std::process::id()
    ))
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-12,
            "parameter {i}: {a} differs from {e}"
        );
    }
}

fn assert_trace_shape(trace: &FitTrace, epochs: usize, expected_params: usize) {
    assert_eq!(trace.history.records.len(), epochs + 1);
    assert_eq!(trace.parameters.records.len(), epochs + 1);
    assert_eq!(trace.parameters.labels.len(), expected_params);
    for epoch in 0..=epochs {
        assert_eq!(trace.history.records[epoch].epoch, epoch);
        assert_eq!(trace.parameters.records[epoch].epoch, epoch);
        assert_eq!(
            trace.parameters.records[epoch].params.len(),
            expected_params
        );
    }
    assert_eq!(
        trace.final_log_likelihood(),
        trace.history.final_log_likelihood()
    );
    assert_eq!(trace.final_params(), trace.parameters.final_params());
    assert!(trace.parameters.params_at(0).is_some());
}

fn assert_param_history_close(actual: &ParameterHistory, expected: &ParameterHistory) {
    assert_eq!(actual.labels, expected.labels);
    assert_eq!(actual.records.len(), expected.records.len());
    for (a, e) in actual.records.iter().zip(&expected.records) {
        assert_eq!(a.epoch, e.epoch);
        assert_close(&a.params, &e.params);
    }
}

fn assert_trace_close(actual: &FitTrace, expected: &FitTrace) {
    assert_eq!(actual.history.records.len(), expected.history.records.len());
    for (a, e) in actual.history.records.iter().zip(&expected.history.records) {
        assert_eq!(a.epoch, e.epoch);
        assert!(
            (a.mean_log_likelihood - e.mean_log_likelihood).abs() <= 1e-12,
            "epoch {} log-likelihood differs after JSON round-trip",
            a.epoch
        );
    }
    assert_param_history_close(&actual.parameters, &expected.parameters);
}

fn assert_roundtrip(trace: &FitTrace, name: &str) {
    let path = temp_path(name);
    trace.save_json(&path).unwrap();
    let loaded = FitTrace::load_json(&path).unwrap();
    assert_trace_close(&loaded, trace);

    let params_path = temp_path(&format!("{name}_params"));
    trace.parameters.save_json(&params_path).unwrap();
    let loaded_params = ParameterHistory::load_json(&params_path).unwrap();
    assert_param_history_close(&loaded_params, &trace.parameters);

    fs_remove(&path);
    fs_remove(&params_path);
}

fn fs_remove(path: &std::path::Path) {
    let _ = std::fs::remove_file(path);
}

#[test]
fn dt_discrete_state_trace_captures_initial_and_final_params() {
    let epochs = 3;
    let mut model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.8, &mut Rng::new(7));
    let initial = model.get_params();
    let data = vec![DiscreteTimeTransitionObservation {
        from_state: 0,
        steps: 1,
        to_state: 1,
    }];

    let (ll, trace) = model.fit_with_trace(&data, epochs, 0.02, 0);

    assert_trace_shape(&trace, epochs, 9);
    assert_close(trace.parameters.params_at(0).unwrap(), &initial);
    assert_close(
        trace.parameters.final_params().unwrap(),
        &model.get_params(),
    );
    assert_eq!(Some(ll), trace.final_log_likelihood());
    assert_eq!(trace.parameters.labels[0], "h_re_0_0");
    assert!(trace.parameters.labels.contains(&"h_im_0_1".to_string()));
    assert_roundtrip(&trace, "dt_ds");
}

#[test]
fn dt_continuous_state_trace_captures_generator_means_and_sigmas() {
    let epochs = 3;
    let mut model = DiscreteTimeContinuousStateProcess::random(3, 0.5, 0.8, &mut Rng::new(21));
    let initial = model.get_params();
    let data = vec![DiscreteTimeContinuousObservation {
        from_x: -0.8,
        steps: 1,
        to_x: -0.2,
    }];

    let (ll, trace) = model.fit_with_trace(&data, epochs, 0.01, 0);

    assert_trace_shape(&trace, epochs, 15);
    assert_close(trace.parameters.params_at(0).unwrap(), &initial);
    assert_close(
        trace.parameters.final_params().unwrap(),
        &model.get_params(),
    );
    assert_eq!(Some(ll), trace.final_log_likelihood());
    assert_eq!(trace.parameters.labels[9], "mu_0");
    assert_eq!(trace.parameters.labels[12], "log_sigma_0");
    assert_roundtrip(&trace, "dt_cs");
}

#[test]
fn ct_discrete_state_trace_captures_initial_and_final_params() {
    let epochs = 3;
    let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.8, &mut Rng::new(11));
    let initial = model.get_params();
    let data = vec![ContinuousTimeTransitionObservation {
        from_state: 0,
        dt: 0.3,
        to_state: 1,
    }];

    let (ll, trace) = model.fit_with_trace(&data, epochs, 0.02, 0);

    assert_trace_shape(&trace, epochs, 9);
    assert_close(trace.parameters.params_at(0).unwrap(), &initial);
    assert_close(
        trace.parameters.final_params().unwrap(),
        &model.get_params(),
    );
    assert_eq!(Some(ll), trace.final_log_likelihood());
    assert_roundtrip(&trace, "ct_ds");
}

#[test]
fn ct_continuous_state_trace_captures_initial_and_final_params() {
    let epochs = 3;
    let mut model = ContinuousTimeContinuousStateProcess::random(3, 0.8, &mut Rng::new(31));
    let initial = model.get_params();
    let data = vec![ContinuousTimeContinuousObservation {
        from_x: -0.8,
        dt: 0.3,
        to_x: -0.2,
    }];

    let (ll, trace) = model.fit_with_trace(&data, epochs, 0.01, 0);

    assert_trace_shape(&trace, epochs, 15);
    assert_close(trace.parameters.params_at(0).unwrap(), &initial);
    assert_close(
        trace.parameters.final_params().unwrap(),
        &model.get_params(),
    );
    assert_eq!(Some(ll), trace.final_log_likelihood());
    assert_roundtrip(&trace, "ct_cs");
}

#[test]
fn language_model_trace_labels_include_vocabulary_tokens() {
    let epochs = 2;
    let corpus = [
        "a coherent wave links distant events , while a sudden division resets the clock .",
        "the hidden phase carries memory , but the observer sees only one outcome .",
    ];
    let (vocab, encoded) = Vocab::build(&corpus);
    let mut model = IndivisibleLanguageModel::new(3, vocab.len(), 0.65, &mut Rng::new(2026));
    let initial = model.get_params();

    let (ll, trace) = model.fit_with_trace(&encoded, &vocab, epochs, 0.05, 0);

    let expected = 3 + 9 + 3 * vocab.len();
    assert_trace_shape(&trace, epochs, expected);
    assert_close(trace.parameters.params_at(0).unwrap(), &initial);
    assert_close(
        trace.parameters.final_params().unwrap(),
        &model.get_params(),
    );
    assert_eq!(Some(ll), trace.final_log_likelihood());
    assert_eq!(trace.parameters.labels[0], "init_logit_0");
    assert!(trace.parameters.labels.contains(&"h_re_0_0".to_string()));
    assert!(trace
        .parameters
        .labels
        .iter()
        .any(|label| label.starts_with("emit_logit_0_")));
    assert_roundtrip(&trace, "lm");
}

#[test]
fn trace_does_not_change_plain_fit_results() {
    let epochs = 3;
    let data = vec![DiscreteTimeTransitionObservation {
        from_state: 0,
        steps: 1,
        to_state: 1,
    }];
    let mut plain = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.8, &mut Rng::new(7));
    let mut traced = plain.clone();

    let (plain_ll, history) = plain.fit_with_history(&data, epochs, 0.02, 0);
    let (trace_ll, trace) = traced.fit_with_trace(&data, epochs, 0.02, 0);

    assert_eq!(plain_ll, trace_ll);
    assert_eq!(history, trace.history);
    assert_close(
        plain.get_params().as_slice(),
        traced.get_params().as_slice(),
    );
}

#[test]
fn zero_epoch_trace_contains_only_initial_parameters() {
    let mut model = DiscreteTimeDiscreteStateProcess::random(2, 0.4, 0.5, &mut Rng::new(5));
    let initial = model.get_params();
    let data = vec![DiscreteTimeTransitionObservation {
        from_state: 0,
        steps: 1,
        to_state: 1,
    }];

    let (_, trace) = model.fit_with_trace(&data, 0, 0.1, 0);

    assert_trace_shape(&trace, 0, 4);
    assert_close(trace.parameters.params_at(0).unwrap(), &initial);
    assert_close(&model.get_params(), &initial);
}
