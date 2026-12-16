//! Thread-safe (`Send + Sync`), zero-autograd INT8 quantized decoder with incremental KV-cache.
//!
//! Designed for loading larger GPU-trained `.safetensors` checkpoints directly into
//! memory-efficient INT8 weights without allocating `Rc<RefCell<Node>>` autograd graphs.

use crate::kv_cache::{
    apply_rope_2d, causal_attention_cached, rms_norm_rows, sample_next_token, silu_mul_into,
    KvCache, LayerKvCache,
};
use crate::quant::QuantizedMatrixInt8;
use allstats_autograd::precompute_rope_freqs;
use allstats_llm::{format_chat_messages, ChatMessage};
use allstats_nn::load_safetensors;
use allstats_tensor::{JsonValue, SeededRng, Tensor, TensorError};
use allstats_tokenizer::{BpeTokenizer, Tokenizer};
use allstats_transformer::{TransformerConfig, TransformerDecoder};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct QuantizedBlock {
    pub norm1_gamma: Vec<f32>,
    pub wq: QuantizedMatrixInt8,
    pub wk: QuantizedMatrixInt8,
    pub wv: QuantizedMatrixInt8,
    pub wo: QuantizedMatrixInt8,
    pub norm2_gamma: Vec<f32>,
    pub w_gate: QuantizedMatrixInt8,
    pub w_up: QuantizedMatrixInt8,
    pub w_down: QuantizedMatrixInt8,
}

impl QuantizedBlock {
    pub fn byte_size(&self) -> usize {
        self.norm1_gamma.len() * std::mem::size_of::<f32>()
            + self.wq.byte_size()
            + self.wk.byte_size()
            + self.wv.byte_size()
            + self.wo.byte_size()
            + self.norm2_gamma.len() * std::mem::size_of::<f32>()
            + self.w_gate.byte_size()
            + self.w_up.byte_size()
            + self.w_down.byte_size()
    }
}

/// Lock-free (`Send + Sync`) INT8 quantized causal decoder for concurrent multi-thread serving.
#[derive(Debug, Clone)]
pub struct QuantizedDecoder {
    pub config: TransformerConfig,
    pub token_emb: Vec<f32>,
    pub blocks: Vec<QuantizedBlock>,
    pub final_norm_gamma: Vec<f32>,
    pub lm_head: QuantizedMatrixInt8,
    pub cos: Tensor,
    pub sin: Tensor,
}

fn take_tensor<'a>(
    tensors: &'a BTreeMap<String, Tensor>,
    name: &str,
    expected_shape: &[usize],
) -> Result<&'a Tensor, String> {
    let t = tensors
        .get(name)
        .ok_or_else(|| format!("safetensors missing parameter '{name}'"))?;
    if t.shape != expected_shape {
        return Err(format!(
            "shape mismatch for '{name}': expected {expected_shape:?}, got {:?}",
            t.shape
        ));
    }
    Ok(t)
}

impl QuantizedDecoder {
    /// Quantizes an in-memory FP32 `TransformerDecoder` into an INT8 `Send + Sync` decoder.
    pub fn from_decoder(dec: &TransformerDecoder) -> Result<Self, TensorError> {
        let mut blocks = Vec::with_capacity(dec.blocks.len());
        for b in &dec.blocks {
            blocks.push(QuantizedBlock {
                norm1_gamma: b.norm1.gamma.data().data,
                wq: QuantizedMatrixInt8::from_tensor(&b.attn.wq.weight.data())?,
                wk: QuantizedMatrixInt8::from_tensor(&b.attn.wk.weight.data())?,
                wv: QuantizedMatrixInt8::from_tensor(&b.attn.wv.weight.data())?,
                wo: QuantizedMatrixInt8::from_tensor(&b.attn.wo.weight.data())?,
                norm2_gamma: b.norm2.gamma.data().data,
                w_gate: QuantizedMatrixInt8::from_tensor(&b.ffn.w_gate.weight.data())?,
                w_up: QuantizedMatrixInt8::from_tensor(&b.ffn.w_up.weight.data())?,
                w_down: QuantizedMatrixInt8::from_tensor(&b.ffn.w_down.weight.data())?,
            });
        }
        Ok(Self {
            config: dec.config.clone(),
            token_emb: dec.token_emb.weight.data().data,
            blocks,
            final_norm_gamma: dec.final_norm.gamma.data().data,
            lm_head: QuantizedMatrixInt8::from_tensor(&dec.lm_head.weight.data())?,
            cos: dec.cos.clone(),
            sin: dec.sin.clone(),
        })
    }

    /// Loads an FP32 `.safetensors` checkpoint directly into INT8 weights without building an autograd graph.
    pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let (tensors, meta) = load_safetensors(path)?;
        let cfg_str = meta
            .get("allstats_config")
            .ok_or_else(|| "safetensors missing '__metadata__.allstats_config'".to_string())?;
        let cfg_json = JsonValue::parse(cfg_str)?;
        let cfg = TransformerConfig::from_json(&cfg_json)?;
        cfg.validate()?;

        let (v, d, ffn) = (cfg.vocab_size, cfg.d_model, cfg.ffn_dim);
        let token_emb = take_tensor(&tensors, "token_emb.weight", &[v, d])?
            .data
            .clone();

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for idx in 0..cfg.n_layers {
            let q = |suffix: &str, shape: &[usize]| -> Result<QuantizedMatrixInt8, String> {
                let key = format!("blocks.{idx}.{suffix}");
                let t = take_tensor(&tensors, &key, shape)?;
                QuantizedMatrixInt8::from_tensor(t).map_err(|e| format!("{e}"))
            };
            let norm1_gamma = take_tensor(&tensors, &format!("blocks.{idx}.norm1.gamma"), &[d])?
                .data
                .clone();
            let norm2_gamma = take_tensor(&tensors, &format!("blocks.{idx}.norm2.gamma"), &[d])?
                .data
                .clone();
            blocks.push(QuantizedBlock {
                norm1_gamma,
                wq: q("attn.wq.weight", &[d, d])?,
                wk: q("attn.wk.weight", &[d, d])?,
                wv: q("attn.wv.weight", &[d, d])?,
                wo: q("attn.wo.weight", &[d, d])?,
                norm2_gamma,
                w_gate: q("ffn.w_gate.weight", &[d, ffn])?,
                w_up: q("ffn.w_up.weight", &[d, ffn])?,
                w_down: q("ffn.w_down.weight", &[ffn, d])?,
            });
        }

        let final_norm_gamma = take_tensor(&tensors, "final_norm.gamma", &[d])?
            .data
            .clone();
        let lm_head =
            QuantizedMatrixInt8::from_tensor(take_tensor(&tensors, "lm_head.weight", &[d, v])?)
                .map_err(|e| format!("{e}"))?;
        let (cos, sin) = precompute_rope_freqs(cfg.max_seq_len, cfg.head_dim(), cfg.rope_base);

        Ok(Self {
            config: cfg,
            token_emb,
            blocks,
            final_norm_gamma,
            lm_head,
            cos,
            sin,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        let emb = self.token_emb.len() * std::mem::size_of::<f32>();
        let blocks: usize = self.blocks.iter().map(QuantizedBlock::byte_size).sum();
        let norm = self.final_norm_gamma.len() * std::mem::size_of::<f32>();
        emb + blocks + norm + self.lm_head.byte_size()
    }

    pub fn f32_equivalent_bytes(&self) -> usize {
        let emb = self.token_emb.len() * std::mem::size_of::<f32>();
        let d = self.config.d_model;
        let ffn = self.config.ffn_dim;
        let block_f32 = (4 * d * d + 3 * d * ffn + 2 * d) * std::mem::size_of::<f32>();
        let norm = self.final_norm_gamma.len() * std::mem::size_of::<f32>();
        emb + self.config.n_layers * block_f32 + norm + self.lm_head.f32_byte_size()
    }

    pub fn new_cache(&self) -> KvCache {
        let head_dim = self.config.head_dim();
        KvCache {
            layers: (0..self.config.n_layers)
                .map(|_| LayerKvCache::new(self.config.n_heads, head_dim))
                .collect(),
            max_seq_len: self.config.max_seq_len,
        }
    }

    pub fn forward_step(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
    ) -> Result<Tensor, TensorError> {
        let t_new = token_ids.len();
        if t_new == 0 {
            return Err(TensorError::EmptyInput("QuantizedDecoder::forward_step"));
        }
        let start_pos = cache.seq_len();
        if start_pos + t_new > cache.max_seq_len {
            return Err(TensorError::InvalidShape(format!(
                "KV cache overflow: {} + {} > {}",
                start_pos, t_new, cache.max_seq_len
            )));
        }

        let cfg = &self.config;
        let d_model = cfg.d_model;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let half = head_dim / 2;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let mut h = Vec::with_capacity(t_new * d_model);
        for &tok_id in token_ids {
            if tok_id >= cfg.vocab_size {
                return Err(TensorError::InvalidShape(format!(
                    "token id {tok_id} >= vocab_size {}",
                    cfg.vocab_size
                )));
            }
            let off = tok_id * d_model;
            h.extend_from_slice(&self.token_emb[off..off + d_model]);
        }

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            let normed1 = rms_norm_rows(&h, t_new, d_model, &block.norm1_gamma, cfg.rms_eps);
            let mut q = block.wq.matmul_rows(&normed1, t_new)?;
            let mut k = block.wk.matmul_rows(&normed1, t_new)?;
            let v = block.wv.matmul_rows(&normed1, t_new)?;

            apply_rope_2d(
                &mut q, t_new, n_heads, head_dim, half, &self.cos, &self.sin, start_pos,
            );
            apply_rope_2d(
                &mut k, t_new, n_heads, head_dim, half, &self.cos, &self.sin, start_pos,
            );

            let layer_cache = &mut cache.layers[layer_idx];
            layer_cache.append_step(&k, &v, t_new);

            let attn_out = causal_attention_cached(
                &q,
                layer_cache,
                t_new,
                start_pos,
                d_model,
                n_heads,
                head_dim,
                scale,
            );
            let proj = block.wo.matmul_rows(&attn_out, t_new)?;
            for (hi, pi) in h.iter_mut().zip(proj.iter()) {
                *hi += *pi;
            }

            let normed2 = rms_norm_rows(&h, t_new, d_model, &block.norm2_gamma, cfg.rms_eps);
            let mut g = block.w_gate.matmul_rows(&normed2, t_new)?;
            let u = block.w_up.matmul_rows(&normed2, t_new)?;
            silu_mul_into(&mut g, &u);
            let ffn_out = block.w_down.matmul_rows(&g, t_new)?;
            for (hi, fi) in h.iter_mut().zip(ffn_out.iter()) {
                *hi += *fi;
            }
        }

        let final_h = rms_norm_rows(&h, t_new, d_model, &self.final_norm_gamma, cfg.rms_eps);
        let logits = self.lm_head.matmul_rows(&final_h, t_new)?;
        Tensor::new(logits, vec![t_new, cfg.vocab_size])
    }

    pub fn generate_quantized(
        &self,
        tokenizer: &BpeTokenizer,
        prompt: &str,
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut SeededRng,
    ) -> Result<String, TensorError> {
        let mut ids = tokenizer.encode(prompt);
        if ids.is_empty() {
            ids.push(tokenizer.bos_id());
        }
        let max_ctx = self.config.max_seq_len;
        if ids.len() >= max_ctx {
            ids = ids[ids.len() - (max_ctx - 1)..].to_vec();
        }

        let mut cache = self.new_cache();
        let prefill_logits = self.forward_step(&ids, &mut cache)?;
        let v = self.config.vocab_size;
        let mut last_logits = prefill_logits.data[(ids.len() - 1) * v..ids.len() * v].to_vec();

        for _ in 0..max_new_tokens {
            if cache.seq_len() >= max_ctx {
                break;
            }
            let next_id = sample_next_token(
                &mut last_logits,
                temperature,
                top_k,
                rng,
                tokenizer.eos_id(),
            )?;
            if next_id == tokenizer.eos_id() {
                break;
            }
            ids.push(next_id);
            let step_logits = self.forward_step(&[next_id], &mut cache)?;
            last_logits = step_logits.data;
        }

        Ok(tokenizer.decode(&ids))
    }

    /// Formats a multi-turn `ChatMessage` history and generates an assistant reply using
    /// the INT8 KV-cache decoder, stopping on EOS or chat turn boundary tags (`<|end|>`, `<|user|>`).
    pub fn generate_chat_reply(
        &self,
        tokenizer: &BpeTokenizer,
        history: &[ChatMessage],
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut SeededRng,
    ) -> Result<String, TensorError> {
        let mut prompt = format_chat_messages(history);
        prompt.push_str("<|assistant|>\n");

        let mut ids = tokenizer.encode_with_special(&prompt, true, false);
        if ids.is_empty() {
            ids.push(tokenizer.bos_id());
        }
        let max_ctx = self.config.max_seq_len;
        if ids.len() >= max_ctx {
            ids = ids[ids.len() - (max_ctx - 1)..].to_vec();
        }

        let mut cache = self.new_cache();
        let prefill_logits = self.forward_step(&ids, &mut cache)?;
        let v = self.config.vocab_size;
        let mut last_logits = prefill_logits.data[(ids.len() - 1) * v..ids.len() * v].to_vec();

        let rep_penalty = 1.15_f32;
        let mut gen_ids = Vec::new();
        for step in 0..max_new_tokens {
            if cache.seq_len() >= max_ctx {
                break;
            }
            // Match PyTorch `generate()`: penalize tokens from the latest 128 context+generated tokens
            // to curb multi-turn verbatim copying of earlier assistant replies.
            let total_seen = ids.len() + gen_ids.len();
            let start = total_seen.saturating_sub(128);
            let mut seen_toks: Vec<usize> = ids
                .iter()
                .chain(gen_ids.iter())
                .skip(start)
                .copied()
                .collect();
            seen_toks.sort_unstable();
            seen_toks.dedup();
            for tok_id in seen_toks {
                if let Some(val) = last_logits.get_mut(tok_id) {
                    *val = if *val > 0.0 {
                        *val / rep_penalty
                    } else {
                        *val * rep_penalty
                    };
                }
            }
            let next_id = sample_next_token(
                &mut last_logits,
                temperature,
                top_k,
                rng,
                tokenizer.eos_id(),
            )?;
            if next_id == tokenizer.eos_id() {
                break;
            }
            gen_ids.push(next_id);
            let partial = tokenizer.decode(&gen_ids);
            if partial.contains("<|end|>")
                || partial.contains("<|user|>")
                || partial.contains("<|system|>")
            {
                break;
            }
            if step + 1 < max_new_tokens && cache.seq_len() < max_ctx {
                let step_logits = self.forward_step(&[next_id], &mut cache)?;
                last_logits = step_logits.data;
            }
        }

        let mut reply = tokenizer.decode(&gen_ids);
        let mut cut_at = reply.len();
        for stop_tag in ["<|end|>", "<|user|>", "<|system|>"] {
            if let Some(pos) = reply.find(stop_tag) {
                if pos < cut_at {
                    cut_at = pos;
                }
            }
        }
        reply.truncate(cut_at);
        Ok(reply.trim().to_string())
    }
}
