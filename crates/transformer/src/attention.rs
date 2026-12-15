use allstats_autograd::{rope_apply, Var};
use allstats_nn::{Linear, Module};
use allstats_tensor::{SeededRng, Tensor, TensorError};

/// Multi-Head Self-Attention with Q/K/V projections and Rotary Position Embeddings.
#[derive(Debug, Clone)]
pub struct MultiHeadAttention {
    pub wq: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub n_heads: usize,
    pub head_dim: usize,
}

impl MultiHeadAttention {
    pub fn new(d_model: usize, n_heads: usize, rng: &mut SeededRng) -> Self {
        assert!(d_model.is_multiple_of(n_heads));
        let head_dim = d_model / n_heads;
        Self {
            wq: Linear::new(d_model, d_model, false, rng),
            wk: Linear::new(d_model, d_model, false, rng),
            wv: Linear::new(d_model, d_model, false, rng),
            wo: Linear::new(d_model, d_model, false, rng),
            n_heads,
            head_dim,
        }
    }

    /// Forward pass on `x: [B, T, D]`, applying RoPE and optional additive `mask`.
    pub fn forward(
        &self,
        x: &Var,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Var>,
        start_pos: usize,
    ) -> Result<Var, TensorError> {
        let shape = x.shape();
        if shape.len() != 3 {
            return Err(TensorError::InvalidShape(format!(
                "MultiHeadAttention expects 3D [B, T, D], got {shape:?}"
            )));
        }
        let (b, t, d) = (shape[0], shape[1], shape[2]);

        let q = self
            .wq
            .forward(x)?
            .reshape(vec![b, t, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let k = self
            .wk
            .forward(x)?
            .reshape(vec![b, t, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;
        let v = self
            .wv
            .forward(x)?
            .reshape(vec![b, t, self.n_heads, self.head_dim])?
            .transpose(1, 2)?;

        let q_rope = rope_apply(&q, cos, sin, start_pos)?;
        let k_rope = rope_apply(&k, cos, sin, start_pos)?;

        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let k_t = k_rope.transpose(2, 3)?;
        let mut scores = q_rope.matmul(&k_t)?.scale(scale);
        if let Some(m) = mask {
            scores = scores.add(m)?;
        }
        let attn = scores.softmax(3)?;
        let ctx = attn.matmul(&v)?.transpose(1, 2)?.reshape(vec![b, t, d])?;
        self.wo.forward(&ctx)
    }
}

impl Module for MultiHeadAttention {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (prefix, layer) in [
            ("wq", &self.wq),
            ("wk", &self.wk),
            ("wv", &self.wv),
            ("wo", &self.wo),
        ] {
            for (k, v) in layer.named_parameters() {
                params.push((format!("{prefix}.{k}"), v));
            }
        }
        params
    }
}

/// Additive causal attention mask `[1, 1, T, T]` (`0.0` for `j <= i`, `-1e9` for `j > i`).
pub fn causal_mask(seq_len: usize) -> Var {
    let mut data = vec![0.0_f32; seq_len * seq_len];
    for i in 0..seq_len {
        for j in (i + 1)..seq_len {
            data[i * seq_len + j] = -1e9_f32;
        }
    }
    Var::constant(Tensor::new(data, vec![1, 1, seq_len, seq_len]).expect("causal_mask"))
}

/// Additive key-padding mask `[B, 1, 1, T]` (`0.0` for valid tokens, `-1e9` for padded).
pub fn padding_mask(pad_flags: &[Vec<bool>]) -> Var {
    let b = pad_flags.len();
    let t = pad_flags.first().map_or(0, Vec::len);
    let mut data = Vec::with_capacity(b * t);
    for row in pad_flags {
        assert_eq!(row.len(), t, "padding_mask requires equal row lengths");
        for &is_pad in row {
            data.push(if is_pad { -1e9_f32 } else { 0.0_f32 });
        }
    }
    Var::constant(Tensor::new(data, vec![b, 1, 1, t]).expect("padding_mask"))
}
