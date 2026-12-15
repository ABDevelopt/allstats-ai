use allstats_autograd::{no_grad, Var};
use allstats_nn::{l2_normalize, Checkpoint, Embedding, Linear, Module};
use allstats_tensor::{JsonValue, SeededRng, Tensor, TensorError};
use allstats_tokenizer::Tokenizer;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    pub vocab_size: usize,
    pub embed_dim: usize,
    pub use_projection: bool,
}

impl EmbeddingConfig {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("vocab_size", JsonValue::Number(self.vocab_size as f64)),
            ("embed_dim", JsonValue::Number(self.embed_dim as f64)),
            ("use_projection", JsonValue::Bool(self.use_projection)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        Ok(Self {
            vocab_size: v
                .get("vocab_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "EmbeddingConfig missing vocab_size".to_string())?,
            embed_dim: v
                .get("embed_dim")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "EmbeddingConfig missing embed_dim".to_string())?,
            use_projection: v
                .get("use_projection")
                .and_then(JsonValue::as_bool)
                .ok_or_else(|| "EmbeddingConfig missing use_projection".to_string())?,
        })
    }
}

/// Bag-of-Embeddings encoder with masked mean pooling and L2 normalization.
#[derive(Debug, Clone)]
pub struct EmbeddingModel {
    pub embedding: Embedding,
    pub projection: Option<Linear>,
    pub config: EmbeddingConfig,
}

impl EmbeddingModel {
    pub fn new(config: EmbeddingConfig, rng: &mut SeededRng) -> Self {
        let embedding = Embedding::new(config.vocab_size, config.embed_dim, rng);
        let projection = if config.use_projection {
            Some(Linear::new(config.embed_dim, config.embed_dim, true, rng))
        } else {
            None
        };
        Self {
            embedding,
            projection,
            config,
        }
    }

    /// Encodes a batch of texts into L2-normalized `[B, D]` embeddings.
    pub fn encode_batch(
        &self,
        texts: &[&str],
        tokenizer: &dyn Tokenizer,
    ) -> Result<Var, TensorError> {
        if texts.is_empty() {
            return Err(TensorError::EmptyInput("EmbeddingModel::encode_batch"));
        }
        let pad_id = tokenizer.pad_id();
        let unk_id = tokenizer.unk_id();

        let mut encoded_rows: Vec<Vec<usize>> = Vec::with_capacity(texts.len());
        let mut max_len = 1usize;
        for &t in texts {
            let mut ids = tokenizer.encode(t);
            if ids.is_empty() || ids.iter().all(|&id| id == pad_id) {
                ids = vec![unk_id];
            }
            if ids.len() > max_len {
                max_len = ids.len();
            }
            encoded_rows.push(ids);
        }

        let batch = encoded_rows.len();
        let mut mask_data = Vec::with_capacity(batch * max_len);
        let mut counts = Vec::with_capacity(batch);

        for row in &mut encoded_rows {
            let mut non_pad = 0.0_f32;
            for &id in row.iter() {
                if id != pad_id {
                    mask_data.push(1.0);
                    non_pad += 1.0;
                } else {
                    mask_data.push(0.0);
                }
            }
            while row.len() < max_len {
                row.push(pad_id);
                mask_data.push(0.0);
            }
            counts.push(non_pad.max(1.0));
        }

        let emb = self.embedding.forward_2d(&encoded_rows)?;
        let feat = match &self.projection {
            Some(proj) => proj.forward(&emb)?,
            None => emb,
        };

        let mask = Var::constant(Tensor::new(mask_data, vec![batch, max_len, 1])?);
        let denom = Var::constant(Tensor::new(counts, vec![batch, 1])?);

        let masked = feat.mul(&mask)?;
        let summed = masked.sum_axis(1, false)?;
        let pooled = summed.div(&denom)?;
        l2_normalize(&pooled, 1, 1e-6)
    }

    /// Encodes a single text string into a normalized `Vec<f32>` without tracking gradients.
    pub fn encode_text(
        &self,
        text: &str,
        tokenizer: &dyn Tokenizer,
    ) -> Result<Vec<f32>, TensorError> {
        no_grad(|| {
            let v = self.encode_batch(&[text], tokenizer)?;
            Ok(v.data().data)
        })
    }

    pub fn save_checkpoint<P: AsRef<Path>>(
        &self,
        path: P,
        step: usize,
        seed: u64,
    ) -> Result<(), String> {
        let meta = self.config.to_json();
        let ckpt = Checkpoint::from_module(self, step, seed, meta);
        ckpt.save_to_file(path)
    }

    pub fn load_checkpoint<P: AsRef<Path>>(path: P) -> Result<(Self, Checkpoint), String> {
        let ckpt = Checkpoint::load_from_file(path)?;
        let config = EmbeddingConfig::from_json(&ckpt.metadata)?;
        let mut dummy_rng = SeededRng::seed_from_u64(0);
        let model = Self::new(config, &mut dummy_rng);
        ckpt.load_into(&model)?;
        Ok((model, ckpt))
    }

    pub fn save_config<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let raw = self.config.to_json().to_string_pretty();
        fs::write(path.as_ref(), raw).map_err(|e| format!("failed to write config: {e}"))
    }
}

impl Module for EmbeddingModel {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (k, v) in self.embedding.named_parameters() {
            params.push((format!("embedding.{k}"), v));
        }
        if let Some(proj) = &self.projection {
            for (k, v) in proj.named_parameters() {
                params.push((format!("projection.{k}"), v));
            }
        }
        params
    }
}
