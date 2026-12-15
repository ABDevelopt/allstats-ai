use crate::module::Module;
use allstats_autograd::Var;
use allstats_tensor::{Tensor, TensorError};

/// Layer Normalization over the last dimension.
#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub gamma: Var,
    pub beta: Var,
    pub normalized_dim: usize,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(normalized_dim: usize, eps: f32) -> Self {
        Self {
            gamma: Var::param(Tensor::ones(vec![normalized_dim])),
            beta: Var::param(Tensor::zeros(vec![normalized_dim])),
            normalized_dim,
            eps,
        }
    }

    pub fn forward(&self, x: &Var) -> Result<Var, TensorError> {
        let shape = x.shape();
        if shape.is_empty() || *shape.last().unwrap() != self.normalized_dim {
            return Err(TensorError::InvalidShape(format!(
                "LayerNorm expected last dim {}, got {:?}",
                self.normalized_dim, shape
            )));
        }
        let last_axis = shape.len() - 1;
        let mean = x.mean_axis(last_axis, true)?;
        let centered = x.sub(&mean)?;
        let var = centered.mul(&centered)?.mean_axis(last_axis, true)?;
        let std = var.add_scalar(self.eps).sqrt();
        let norm = centered.div(&std)?;
        norm.mul(&self.gamma)?.add(&self.beta)
    }
}

impl Module for LayerNorm {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![
            ("gamma".to_string(), self.gamma.clone()),
            ("beta".to_string(), self.beta.clone()),
        ]
    }
}

/// Root Mean Square Normalization over the last dimension.
#[derive(Debug, Clone)]
pub struct RMSNorm {
    pub gamma: Var,
    pub normalized_dim: usize,
    pub eps: f32,
}

impl RMSNorm {
    pub fn new(normalized_dim: usize, eps: f32) -> Self {
        Self {
            gamma: Var::param(Tensor::ones(vec![normalized_dim])),
            normalized_dim,
            eps,
        }
    }

    pub fn forward(&self, x: &Var) -> Result<Var, TensorError> {
        let shape = x.shape();
        if shape.is_empty() || *shape.last().unwrap() != self.normalized_dim {
            return Err(TensorError::InvalidShape(format!(
                "RMSNorm expected last dim {}, got {:?}",
                self.normalized_dim, shape
            )));
        }
        let last_axis = shape.len() - 1;
        let mean_sq = x.mul(x)?.mean_axis(last_axis, true)?;
        let rms = mean_sq.add_scalar(self.eps).sqrt();
        x.div(&rms)?.mul(&self.gamma)
    }
}

impl Module for RMSNorm {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![("gamma".to_string(), self.gamma.clone())]
    }
}
