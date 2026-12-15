use allstats_autograd::{no_grad, Var};
use allstats_nn::{Checkpoint, Embedding, Linear, Module};
use allstats_tensor::{JsonValue, SeededRng, Tensor, TensorError};
use allstats_tokenizer::{CharTokenizer, Tokenizer};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct BigramConfig {
    pub vocab_size: usize,
    pub embed_dim: usize,
}

impl BigramConfig {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("vocab_size", JsonValue::Number(self.vocab_size as f64)),
            ("embed_dim", JsonValue::Number(self.embed_dim as f64)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        Ok(Self {
            vocab_size: v
                .get("vocab_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "BigramConfig missing vocab_size".to_string())?,
            embed_dim: v
                .get("embed_dim")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "BigramConfig missing embed_dim".to_string())?,
        })
    }
}

/// Character-level bigram language model: `Embedding(V, D) -> Linear(D, V)`.
#[derive(Debug, Clone)]
pub struct BigramLM {
    pub embedding: Embedding,
    pub head: Linear,
    pub config: BigramConfig,
}

impl BigramLM {
    pub fn new(config: BigramConfig, rng: &mut SeededRng) -> Self {
        let embedding = Embedding::new(config.vocab_size, config.embed_dim, rng);
        let head = Linear::new(config.embed_dim, config.vocab_size, true, rng);
        Self {
            embedding,
            head,
            config,
        }
    }

    /// Forward pass producing `[T, vocab_size]` next-token logits.
    pub fn forward_logits(&self, input_ids: &[usize]) -> Result<Var, TensorError> {
        let emb = self.embedding.forward_1d(input_ids)?;
        self.head.forward(&emb)
    }

    /// Autoregressively generates `max_new_tokens` characters starting from `prompt`.
    pub fn generate(
        &self,
        tokenizer: &CharTokenizer,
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

            for _ in 0..max_new_tokens {
                let last_id = *ids.last().unwrap();
                let logits_var = self.forward_logits(&[last_id])?;
                let mut logits = logits_var.data().data;

                if temperature <= 0.0 {
                    let argmax = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i)
                        .unwrap_or(tokenizer.unk_id());
                    ids.push(argmax);
                    continue;
                }

                for v in &mut logits {
                    *v /= temperature;
                }
                if let Some(k) = top_k {
                    if k > 0 && k < logits.len() {
                        let mut sorted = logits.clone();
                        sorted
                            .sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                        let threshold = sorted[k - 1];
                        for v in &mut logits {
                            if *v < threshold {
                                *v = f32::NEG_INFINITY;
                            }
                        }
                    }
                }

                let probs = Tensor::new(logits, vec![1, self.config.vocab_size])?
                    .softmax(1)?
                    .data;
                let next_id = rng.sample_categorical(&probs);
                if next_id == tokenizer.eos_id() {
                    break;
                }
                ids.push(next_id);
            }

            Ok(tokenizer.decode(&ids))
        })
    }

    /// Saves model config, tokenizer vocabulary, and checkpoint weights into one JSON bundle.
    pub fn save_bundle<P: AsRef<Path>>(
        &self,
        path: P,
        tokenizer: &CharTokenizer,
        step: usize,
        seed: u64,
    ) -> Result<(), String> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create bundle dir: {e}"))?;
            }
        }
        let checkpoint = Checkpoint::from_module(self, step, seed, JsonValue::Null);
        let bundle = JsonValue::object(vec![
            ("config", self.config.to_json()),
            ("tokenizer", tokenizer.to_json()),
            ("checkpoint", checkpoint.to_json()),
        ]);
        fs::write(path_ref, bundle.to_string_pretty())
            .map_err(|e| format!("failed to write BigramBundle: {e}"))
    }

    /// Loads model, tokenizer, and checkpoint from a JSON bundle.
    pub fn load_bundle<P: AsRef<Path>>(
        path: P,
    ) -> Result<(Self, CharTokenizer, Checkpoint), String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read BigramBundle: {e}"))?;
        let root = JsonValue::parse(&raw)?;
        let config = BigramConfig::from_json(
            root.get("config")
                .ok_or_else(|| "BigramBundle missing 'config'".to_string())?,
        )?;
        let tokenizer = CharTokenizer::from_json(
            root.get("tokenizer")
                .ok_or_else(|| "BigramBundle missing 'tokenizer'".to_string())?,
        )?;
        let checkpoint = Checkpoint::from_json(
            root.get("checkpoint")
                .ok_or_else(|| "BigramBundle missing 'checkpoint'".to_string())?,
        )?;

        let mut dummy_rng = SeededRng::seed_from_u64(0);
        let model = Self::new(config, &mut dummy_rng);
        checkpoint.load_into(&model)?;
        Ok((model, tokenizer, checkpoint))
    }
}

impl Module for BigramLM {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (k, v) in self.embedding.named_parameters() {
            params.push((format!("embedding.{k}"), v));
        }
        for (k, v) in self.head.named_parameters() {
            params.push((format!("head.{k}"), v));
        }
        params
    }
}
