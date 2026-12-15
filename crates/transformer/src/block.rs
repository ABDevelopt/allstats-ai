use crate::attention::MultiHeadAttention;
use crate::ffn::SwiGluFfn;
use allstats_autograd::Var;
use allstats_nn::{Module, RMSNorm};
use allstats_tensor::{SeededRng, Tensor, TensorError};

/// Pre-RMSNorm Transformer block: `x -> RMSNorm -> MHA + residual -> RMSNorm -> SwiGLU + residual`.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub norm1: RMSNorm,
    pub attn: MultiHeadAttention,
    pub norm2: RMSNorm,
    pub ffn: SwiGluFfn,
}

impl TransformerBlock {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        ffn_dim: usize,
        rms_eps: f32,
        rng: &mut SeededRng,
    ) -> Self {
        Self {
            norm1: RMSNorm::new(d_model, rms_eps),
            attn: MultiHeadAttention::new(d_model, n_heads, rng),
            norm2: RMSNorm::new(d_model, rms_eps),
            ffn: SwiGluFfn::new(d_model, ffn_dim, rng),
        }
    }

    pub fn forward(
        &self,
        x: &Var,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Var>,
        start_pos: usize,
    ) -> Result<Var, TensorError> {
        let attn_out = self
            .attn
            .forward(&self.norm1.forward(x)?, cos, sin, mask, start_pos)?;
        let h = x.add(&attn_out)?;
        let ffn_out = self.ffn.forward(&self.norm2.forward(&h)?)?;
        h.add(&ffn_out)
    }
}

impl Module for TransformerBlock {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (k, v) in self.norm1.named_parameters() {
            params.push((format!("norm1.{k}"), v));
        }
        for (k, v) in self.attn.named_parameters() {
            params.push((format!("attn.{k}"), v));
        }
        for (k, v) in self.norm2.named_parameters() {
            params.push((format!("norm2.{k}"), v));
        }
        for (k, v) in self.ffn.named_parameters() {
            params.push((format!("ffn.{k}"), v));
        }
        params
    }
}
