use allstats_autograd::Var;
use allstats_nn::{Linear, Module};
use allstats_tensor::{SeededRng, TensorError};

/// SwiGLU Feed-Forward Network: `w_down(silu(w_gate(x)) * w_up(x))`.
#[derive(Debug, Clone)]
pub struct SwiGluFfn {
    pub w_gate: Linear,
    pub w_up: Linear,
    pub w_down: Linear,
}

impl SwiGluFfn {
    pub fn new(d_model: usize, ffn_dim: usize, rng: &mut SeededRng) -> Self {
        Self {
            w_gate: Linear::new(d_model, ffn_dim, false, rng),
            w_up: Linear::new(d_model, ffn_dim, false, rng),
            w_down: Linear::new(ffn_dim, d_model, false, rng),
        }
    }

    pub fn forward(&self, x: &Var) -> Result<Var, TensorError> {
        let gated = self.w_gate.forward(x)?.silu();
        let up = self.w_up.forward(x)?;
        self.w_down.forward(&gated.mul(&up)?)
    }
}

impl Module for SwiGluFfn {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (prefix, layer) in [
            ("w_gate", &self.w_gate),
            ("w_up", &self.w_up),
            ("w_down", &self.w_down),
        ] {
            for (k, v) in layer.named_parameters() {
                params.push((format!("{prefix}.{k}"), v));
            }
        }
        params
    }
}
