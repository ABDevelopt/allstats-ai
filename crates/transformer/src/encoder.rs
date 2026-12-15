use crate::attention::padding_mask;
use crate::block::TransformerBlock;
use crate::config::TransformerConfig;
use allstats_autograd::{precompute_rope_freqs, Var};
use allstats_nn::{l2_normalize, Checkpoint, Embedding, Module, RMSNorm};
use allstats_tensor::{SeededRng, Tensor, TensorError};
use std::path::Path;

/// Bidirectional Transformer Encoder for masked language modeling and dense embeddings.
#[derive(Debug, Clone)]
pub struct TransformerEncoder {
    pub config: TransformerConfig,
    pub token_emb: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: RMSNorm,
    pub cos: Tensor,
    pub sin: Tensor,
}

impl TransformerEncoder {
    pub fn new(config: TransformerConfig, rng: &mut SeededRng) -> Result<Self, String> {
        config.validate()?;
        let token_emb = Embedding::new(config.vocab_size, config.d_model, rng);
        let mut blocks = Vec::with_capacity(config.n_layers);
        for _ in 0..config.n_layers {
            blocks.push(TransformerBlock::new(
                config.d_model,
                config.n_heads,
                config.ffn_dim,
                config.rms_eps,
                rng,
            ));
        }
        let final_norm = RMSNorm::new(config.d_model, config.rms_eps);
        let (cos, sin) =
            precompute_rope_freqs(config.max_seq_len, config.head_dim(), config.rope_base);
        Ok(Self {
            config,
            token_emb,
            blocks,
            final_norm,
            cos,
            sin,
        })
    }

    /// Forward pass returning contextual hidden states `[B, T, D]`.
    pub fn forward(&self, input_ids: &[Vec<usize>], pad_id: usize) -> Result<Var, TensorError> {
        if input_ids.is_empty() {
            return Err(TensorError::EmptyInput("TransformerEncoder::forward"));
        }
        let t_len = input_ids[0].len();
        if t_len == 0 || t_len > self.config.max_seq_len {
            return Err(TensorError::InvalidShape(format!(
                "sequence length {t_len} out of range 1..={}",
                self.config.max_seq_len
            )));
        }

        let pad_flags: Vec<Vec<bool>> = input_ids
            .iter()
            .map(|row| row.iter().map(|&id| id == pad_id).collect())
            .collect();
        let mask = padding_mask(&pad_flags);

        let mut h = self.token_emb.forward_2d(input_ids)?;
        for block in &self.blocks {
            h = block.forward(&h, &self.cos, &self.sin, Some(&mask), 0)?;
        }
        self.final_norm.forward(&h)
    }

    /// Masked mean pooling over non-pad tokens followed by L2 normalization (`[B, D]`).
    pub fn encode_pooled(
        &self,
        input_ids: &[Vec<usize>],
        pad_id: usize,
    ) -> Result<Var, TensorError> {
        let hidden = self.forward(input_ids, pad_id)?;
        let batch = input_ids.len();
        let t_len = input_ids[0].len();

        let mut mask_data = Vec::with_capacity(batch * t_len);
        let mut counts = Vec::with_capacity(batch);
        for row in input_ids {
            let mut non_pad = 0.0_f32;
            for &id in row {
                if id != pad_id {
                    mask_data.push(1.0);
                    non_pad += 1.0;
                } else {
                    mask_data.push(0.0);
                }
            }
            counts.push(non_pad.max(1.0));
        }

        let mask = Var::constant(Tensor::new(mask_data, vec![batch, t_len, 1])?);
        let denom = Var::constant(Tensor::new(counts, vec![batch, 1])?);
        let pooled = hidden.mul(&mask)?.sum_axis(1, false)?.div(&denom)?;
        l2_normalize(&pooled, 1, 1e-6)
    }

    pub fn save_checkpoint<P: AsRef<Path>>(
        &self,
        path: P,
        step: usize,
        seed: u64,
    ) -> Result<(), String> {
        let ckpt = Checkpoint::from_module(self, step, seed, self.config.to_json());
        ckpt.save_to_file(path)
    }

    pub fn load_checkpoint<P: AsRef<Path>>(path: P) -> Result<(Self, Checkpoint), String> {
        let ckpt = Checkpoint::load_from_file(path)?;
        let config = TransformerConfig::from_json(&ckpt.metadata)?;
        let mut dummy_rng = SeededRng::seed_from_u64(0);
        let model = Self::new(config, &mut dummy_rng)?;
        ckpt.load_into(&model)?;
        Ok((model, ckpt))
    }
}

impl Module for TransformerEncoder {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (k, v) in self.token_emb.named_parameters() {
            params.push((format!("token_emb.{k}"), v));
        }
        for (idx, block) in self.blocks.iter().enumerate() {
            for (k, v) in block.named_parameters() {
                params.push((format!("blocks.{idx}.{k}"), v));
            }
        }
        for (k, v) in self.final_norm.named_parameters() {
            params.push((format!("final_norm.{k}"), v));
        }
        params
    }
}
