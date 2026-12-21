pub mod continuous_time;
pub mod discrete_time;

// Convenience re-exports (explicit 2x2: time x state)
pub use continuous_time::continuous_state::{
    ContinuousTimeContinuousObservation, ContinuousTimeContinuousStateProcess,
};
pub use continuous_time::discrete_state::{
    ContinuousTimeDiscreteStateProcess, ContinuousTimeTransitionObservation,
};
pub use discrete_time::continuous_state::{
    DiscreteTimeContinuousObservation, DiscreteTimeContinuousStateProcess,
};
pub use discrete_time::discrete_state::{
    DiscreteTimeDiscreteStateProcess, DiscreteTimeTransitionObservation,
};
