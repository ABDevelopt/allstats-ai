use crate::attention::causal_mask;
use crate::block::TransformerBlock;
use crate::config::TransformerConfig;
use allstats_autograd::{no_grad, precompute_rope_freqs, Var};
use allstats_nn::{
    cross_entropy_loss, load_safetensors, save_safetensors, Checkpoint, Embedding, Linear, Module,
    RMSNorm,
};
use allstats_tensor::{JsonValue, SeededRng, Tensor, TensorError};
use allstats_tokenizer::{BpeTokenizer, Tokenizer};
use std::collections::BTreeMap;
use std::path::Path;

/// Causal Transformer Decoder for next-token prediction and autoregressive generation.
#[derive(Debug, Clone)]
pub struct TransformerDecoder {
    pub config: TransformerConfig,
    pub token_emb: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub final_norm: RMSNorm,
    pub lm_head: Linear,
    pub cos: Tensor,
    pub sin: Tensor,
}

impl TransformerDecoder {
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
        let lm_head = Linear::new(config.d_model, config.vocab_size, false, rng);
        let (cos, sin) =
            precompute_rope_freqs(config.max_seq_len, config.head_dim(), config.rope_base);
        Ok(Self {
            config,
            token_emb,
            blocks,
            final_norm,
            lm_head,
            cos,
            sin,
        })
    }

    /// Forward pass returning next-token logits `[B, T, vocab_size]` under a causal mask.
    pub fn forward_logits(&self, input_ids: &[Vec<usize>]) -> Result<Var, TensorError> {
        if input_ids.is_empty() {
            return Err(TensorError::EmptyInput(
                "TransformerDecoder::forward_logits",
            ));
        }
        let t_len = input_ids[0].len();
        if t_len == 0 || t_len > self.config.max_seq_len {
            return Err(TensorError::InvalidShape(format!(
                "sequence length {t_len} out of range 1..={}",
                self.config.max_seq_len
            )));
        }

        let mask = causal_mask(t_len);
        let mut h = self.token_emb.forward_2d(input_ids)?;
        for block in &self.blocks {
            h = block.forward(&h, &self.cos, &self.sin, Some(&mask), 0)?;
        }
        let normed = self.final_norm.forward(&h)?;
        self.lm_head.forward(&normed)
    }

    /// Computes causal language modeling cross-entropy loss over `[B, T]` inputs and targets.
    pub fn loss(
        &self,
        input_ids: &[Vec<usize>],
        targets: &[Vec<usize>],
        ignore_index: Option<usize>,
    ) -> Result<Var, TensorError> {
        let logits = self.forward_logits(input_ids)?;
        let shape = logits.shape();
        let (b, t, v) = (shape[0], shape[1], shape[2]);
        if targets.len() != b || targets.iter().any(|r| r.len() != t) {
            return Err(TensorError::InvalidShape(format!(
                "targets shape does not match [{b}, {t}]"
            )));
        }
        let flat_logits = logits.reshape(vec![b * t, v])?;
        let mut flat_targets = Vec::with_capacity(b * t);
        for row in targets {
            flat_targets.extend_from_slice(row);
        }
        cross_entropy_loss(&flat_logits, &flat_targets, ignore_index)
    }

    /// Autoregressively generates `max_new_tokens` BPE tokens from `prompt`.
    pub fn generate(
        &self,
        tokenizer: &BpeTokenizer,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut SeededRng,
    ) -> Result<String, TensorError> {
        no_grad(|| {
            let mut ids = tokenizer.encode(prompt);
            if ids.is_empty() {
                ids.push(tokenizer.bos_id());
            }
            let max_ctx = self.config.max_seq_len;

            for _ in 0..max_new_tokens {
                let start = ids.len().saturating_sub(max_ctx);
                let window = ids[start..].to_vec();
                let t_len = window.len();
                let logits_t = self.forward_logits(&[window])?.data();
                let v = self.config.vocab_size;
                let row_off = (t_len - 1) * v;
                let mut next_logits = logits_t.data[row_off..row_off + v].to_vec();

                let next_id = if temperature <= 0.0 {
                    next_logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i)
                        .unwrap_or(tokenizer.eos_id())
                } else {
                    for val in &mut next_logits {
                        *val /= temperature;
                    }
                    if let Some(k) = top_k {
                        if k > 0 && k < next_logits.len() {
                            let mut sorted = next_logits.clone();
                            sorted.sort_by(|a, b| {
                                b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            let threshold = sorted[k - 1];
                            for val in &mut next_logits {
                                if *val < threshold {
                                    *val = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }
                    let probs = Tensor::new(next_logits, vec![1, v])?.softmax(1)?.data;
                    rng.sample_categorical(&probs)
                };

                if next_id == tokenizer.eos_id() {
                    break;
                }
                ids.push(next_id);
            }

            Ok(tokenizer.decode(&ids))
        })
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

    pub fn save_safetensors<P: AsRef<Path>>(
        &self,
        path: P,
        step: usize,
        seed: u64,
    ) -> Result<(), String> {
        let mut tensors = BTreeMap::new();
        for (name, var) in self.named_parameters() {
            tensors.insert(name, var.data());
        }
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "allstats_safetensors_v1".to_string());
        meta.insert(
            "allstats_config".to_string(),
            self.config.to_json().to_string_compact(),
        );
        meta.insert("step".to_string(), step.to_string());
        meta.insert("seed".to_string(), seed.to_string());
        save_safetensors(path, &tensors, &meta)
    }

    pub fn load_safetensors<P: AsRef<Path>>(
        path: P,
    ) -> Result<(Self, BTreeMap<String, String>), String> {
        let (tensors, meta) = load_safetensors(path)?;
        let cfg_str = meta
            .get("allstats_config")
            .ok_or_else(|| "safetensors missing '__metadata__.allstats_config'".to_string())?;
        let cfg_json = JsonValue::parse(cfg_str)?;
        let config = TransformerConfig::from_json(&cfg_json)?;
        let mut dummy_rng = SeededRng::seed_from_u64(0);
        let model = Self::new(config, &mut dummy_rng)?;
        for (name, var) in model.named_parameters() {
            let Some(saved) = tensors.get(&name) else {
                return Err(format!("safetensors missing parameter '{name}'"));
            };
            let expected = var.shape();
            if saved.shape != expected {
                return Err(format!(
                    "shape mismatch for '{name}': expected {expected:?}, got {:?}",
                    saved.shape
                ));
            }
            var.set_data(saved.clone());
        }
        Ok((model, meta))
    }
}

impl Module for TransformerDecoder {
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
        for (k, v) in self.lm_head.named_parameters() {
            params.push((format!("lm_head.{k}"), v));
        }
        params
    }
}
