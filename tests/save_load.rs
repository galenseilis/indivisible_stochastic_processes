use indivisible::{
    ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess,
    ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation,
    DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess,
    DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation, IndivisibleLanguageModel,
    Rng, Vocab,
};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_path(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("indivisible_{name}_{nanos}.json"))
}

#[test]
fn save_load_discrete_time_discrete_state() {
    let mut model = DiscreteTimeDiscreteStateProcess::random(3, 0.4, 0.7, &mut Rng::new(1));
    let data = vec![DiscreteTimeTransitionObservation {
        from_state: 0,
        steps: 1,
        to_state: 1,
    }];
    model.fit(&data, 5, 0.05, 0);
    let path = temp_path("dtds");
    model.save_json(&path).unwrap();
    let loaded = DiscreteTimeDiscreteStateProcess::load_json(&path).unwrap();
    fs::remove_file(&path).ok();
    assert_eq!(model.n_states, loaded.n_states);
    assert!((model.log_likelihood(&data) - loaded.log_likelihood(&data)).abs() < 1e-10);
}

#[test]
fn save_load_continuous_time_discrete_state() {
    let mut model = ContinuousTimeDiscreteStateProcess::random(3, 0.7, &mut Rng::new(2));
    let data = vec![ContinuousTimeTransitionObservation {
        from_state: 0,
        dt: 0.5,
        to_state: 2,
    }];
    model.fit(&data, 5, 0.05, 0);
    let path = temp_path("ctds");
    model.save_json(&path).unwrap();
    let loaded = ContinuousTimeDiscreteStateProcess::load_json(&path).unwrap();
    fs::remove_file(&path).ok();
    assert!((model.log_likelihood(&data) - loaded.log_likelihood(&data)).abs() < 1e-10);
}

#[test]
fn save_load_discrete_time_continuous_state() {
    let mut model = DiscreteTimeContinuousStateProcess::random(3, 0.5, 0.7, &mut Rng::new(3));
    let data = vec![DiscreteTimeContinuousObservation {
        from_x: 0.0,
        steps: 2,
        to_x: 0.3,
    }];
    model.fit(&data, 5, 0.03, 0);
    let path = temp_path("dtcs");
    model.save_json(&path).unwrap();
    let loaded = DiscreteTimeContinuousStateProcess::load_json(&path).unwrap();
    fs::remove_file(&path).ok();
    assert!((model.log_likelihood(&data) - loaded.log_likelihood(&data)).abs() < 1e-10);
}

#[test]
fn save_load_continuous_time_continuous_state() {
    let mut model = ContinuousTimeContinuousStateProcess::random(3, 0.7, &mut Rng::new(4));
    let data = vec![ContinuousTimeContinuousObservation {
        from_x: 0.0,
        dt: 0.5,
        to_x: -0.2,
    }];
    model.fit(&data, 5, 0.03, 0);
    let path = temp_path("ctcs");
    model.save_json(&path).unwrap();
    let loaded = ContinuousTimeContinuousStateProcess::load_json(&path).unwrap();
    fs::remove_file(&path).ok();
    assert!((model.log_likelihood(&data) - loaded.log_likelihood(&data)).abs() < 1e-10);
}

#[test]
fn save_load_language_model() {
    let corpus = ["a bright wave carries memory , while a quiet observer records phase ."];
    let (vocab, encoded) = Vocab::build(&corpus);
    let mut model = IndivisibleLanguageModel::new(3, vocab.len(), 0.6, &mut Rng::new(5));
    model.fit(&encoded, &vocab, 4, 0.5, 0);
    let path = temp_path("lm");
    model.save_json(&path).unwrap();
    let loaded = IndivisibleLanguageModel::load_json(&path).unwrap();
    fs::remove_file(&path).ok();
    let before = model.corpus_log_likelihood(&encoded, &vocab);
    let after = loaded.corpus_log_likelihood(&encoded, &vocab);
    assert!((before - after).abs() < 1e-10);
}

#[test]
fn save_load_training_history() {
    let mut model = ContinuousTimeDiscreteStateProcess::random(2, 0.5, &mut Rng::new(1));
    let data = vec![ContinuousTimeTransitionObservation {
        from_state: 0,
        dt: 0.5,
        to_state: 1,
    }];
    let (_ll, history) = model.fit_with_history(&data, 5, 0.05, 0);
    assert!(history.records.len() >= 2); // initial + epochs
    let path = temp_path("history");
    history.save_json(&path).unwrap();
    let loaded = indivisible::TrainingHistory::load_json(&path).unwrap();
    fs::remove_file(&path).ok();
    assert_eq!(history.records.len(), loaded.records.len());
    for (a, b) in history.records.iter().zip(&loaded.records) {
        assert_eq!(a.epoch, b.epoch);
        assert!((a.mean_log_likelihood - b.mean_log_likelihood).abs() < 1e-12);
    }
}
