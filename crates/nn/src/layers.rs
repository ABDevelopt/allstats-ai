use crate::module::Module;
use allstats_autograd::{embedding_lookup, is_grad_enabled, Var};
use allstats_tensor::{SeededRng, Tensor, TensorError};

/// Fully-connected linear transformation `y = x @ W + b`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Var,
    pub bias: Option<Var>,
    pub in_features: usize,
    pub out_features: usize,
}

impl Linear {
    /// Creates a `Linear(in_features, out_features)` layer with Xavier uniform initialization.
    pub fn new(
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        rng: &mut SeededRng,
    ) -> Self {
        let bound = (6.0_f32 / ((in_features + out_features) as f32)).sqrt();
        let w = Tensor::uniform(vec![in_features, out_features], -bound, bound, rng);
        let bias = if use_bias {
            Some(Var::param(Tensor::zeros(vec![out_features])))
        } else {
            None
        };
        Self {
            weight: Var::param(w),
            bias,
            in_features,
            out_features,
        }
    }

    /// Forward pass supporting 2D `[B, in]` and >=3D `[..., in]` inputs.
    pub fn forward(&self, x: &Var) -> Result<Var, TensorError> {
        let shape = x.shape();
        if shape.is_empty() || *shape.last().unwrap() != self.in_features {
            return Err(TensorError::InvalidShape(format!(
                "Linear expected last dim {}, got {:?}",
                self.in_features, shape
            )));
        }
        let y = if shape.len() == 2 {
            x.matmul(&self.weight)?
        } else {
            let leading: usize = shape[..shape.len() - 1].iter().copied().product();
            let flat = x.reshape(vec![leading, self.in_features])?;
            let out_flat = flat.matmul(&self.weight)?;
            let mut out_shape = shape[..shape.len() - 1].to_vec();
            out_shape.push(self.out_features);
            out_flat.reshape(out_shape)?
        };
        match &self.bias {
            Some(b) => y.add(b),
            None => Ok(y),
        }
    }
}

impl Module for Linear {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = vec![("weight".to_string(), self.weight.clone())];
        if let Some(b) = &self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }
}

/// Lookup table mapping discrete token IDs to dense vectors `[V, D]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    pub weight: Var,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
}

impl Embedding {
    /// Creates an embedding layer initialized from `N(0, 0.1^2)`.
    pub fn new(num_embeddings: usize, embedding_dim: usize, rng: &mut SeededRng) -> Self {
        let weight = Var::param(Tensor::randn(
            vec![num_embeddings, embedding_dim],
            0.0,
            0.1,
            rng,
        ));
        Self {
            weight,
            num_embeddings,
            embedding_dim,
        }
    }

    /// Forward pass for 1D token indices `[T]` returning `[T, D]`.
    pub fn forward_1d(&self, indices: &[usize]) -> Result<Var, TensorError> {
        embedding_lookup(&self.weight, indices, &[indices.len()])
    }

    /// Forward pass for rectangular 2D batch `[B, T]` returning `[B, T, D]`.
    pub fn forward_2d(&self, batch: &[Vec<usize>]) -> Result<Var, TensorError> {
        let b = batch.len();
        if b == 0 {
            return Err(TensorError::EmptyInput("Embedding::forward_2d"));
        }
        let t = batch[0].len();
        let mut flat = Vec::with_capacity(b * t);
        for row in batch {
            if row.len() != t {
                return Err(TensorError::InvalidShape(
                    "Embedding::forward_2d requires equal sequence lengths".to_string(),
                ));
            }
            flat.extend_from_slice(row);
        }
        embedding_lookup(&self.weight, &flat, &[b, t])
    }
}

impl Module for Embedding {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

/// Inverted dropout layer.
#[derive(Debug, Clone)]
pub struct Dropout {
    pub p: f32,
    pub training: bool,
}

impl Dropout {
    pub fn new(p: f32) -> Self {
        assert!((0.0..1.0).contains(&p), "dropout p must be in [0, 1)");
        Self { p, training: true }
    }

    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    pub fn forward(&self, x: &Var, rng: &mut SeededRng) -> Result<Var, TensorError> {
        if !self.training || self.p == 0.0 || !is_grad_enabled() {
            return Ok(x.clone());
        }
        let keep = 1.0_f32 - self.p;
        let inv_keep = 1.0_f32 / keep;
        let mask_data: Vec<f32> = (0..x.numel())
            .map(|_| if rng.next_f32() < keep { inv_keep } else { 0.0 })
            .collect();
        let mask = Var::constant(Tensor::new(mask_data, x.shape())?);
        x.mul(&mask)
    }
}
