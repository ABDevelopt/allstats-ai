use allstats_autograd::Var;

/// Common trait for neural network modules exposing named trainable parameters.
pub trait Module {
    fn named_parameters(&self) -> Vec<(String, Var)>;

    fn parameters(&self) -> Vec<Var> {
        self.named_parameters()
            .into_iter()
            .map(|(_, v)| v)
            .collect()
    }
}
