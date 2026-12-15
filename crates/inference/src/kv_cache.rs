use allstats_nn::{Linear, RMSNorm};
use allstats_tensor::{SeededRng, Tensor, TensorError};
use allstats_tokenizer::{BpeTokenizer, Tokenizer};
use allstats_transformer::{SwiGluFfn, TransformerDecoder};

/// Per-layer incremental K/V cache storing `[T, H, Dh]` for O(1) per-token append.
#[derive(Debug, Clone)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub seq_len: usize,
    pub n_heads: usize,
    pub head_dim: usize,
}

impl LayerKvCache {
    pub fn new(n_heads: usize, head_dim: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            seq_len: 0,
            n_heads,
            head_dim,
        }
    }

    pub fn append_step(&mut self, k_step: &[f32], v_step: &[f32], t_new: usize) {
        self.k.extend_from_slice(k_step);
        self.v.extend_from_slice(v_step);
        self.seq_len += t_new;
    }

    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
        self.seq_len = 0;
    }
}

/// Multi-layer KV-cache across all `TransformerDecoder` blocks.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<LayerKvCache>,
    pub max_seq_len: usize,
}

impl KvCache {
    pub fn for_decoder(decoder: &TransformerDecoder) -> Self {
        let cfg = &decoder.config;
        let head_dim = cfg.head_dim();
        let layers = (0..cfg.n_layers)
            .map(|_| LayerKvCache::new(cfg.n_heads, head_dim))
            .collect();
        Self {
            layers,
            max_seq_len: cfg.max_seq_len,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.seq_len)
    }

    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.clear();
        }
    }
}

/// Fast incremental inference wrapper over `TransformerDecoder` using `KvCache`.
pub struct CachedDecoder<'a> {
    pub decoder: &'a TransformerDecoder,
}

impl<'a> CachedDecoder<'a> {
    pub fn new(decoder: &'a TransformerDecoder) -> Self {
        Self { decoder }
    }

    /// Processes `token_ids` (single or batch-1 prefill) starting at `cache.seq_len()`,
    /// updating `cache` in-place and returning logits of shape `[token_ids.len(), vocab_size]`.
    pub fn forward_step(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
    ) -> Result<Tensor, TensorError> {
        let t_new = token_ids.len();
        if t_new == 0 {
            return Err(TensorError::EmptyInput("CachedDecoder::forward_step"));
        }
        let start_pos = cache.seq_len();
        if start_pos + t_new > cache.max_seq_len {
            return Err(TensorError::InvalidShape(format!(
                "KV cache overflow: {} + {} > {}",
                start_pos, t_new, cache.max_seq_len
            )));
        }

        let cfg = &self.decoder.config;
        let d_model = cfg.d_model;
        let n_heads = cfg.n_heads;
        let head_dim = cfg.head_dim();
        let half = head_dim / 2;

        // 1. Token embedding lookup [t_new, d_model]
        let emb_table = self.decoder.token_emb.weight.data();
        let mut h = Vec::with_capacity(t_new * d_model);
        for &tok_id in token_ids {
            if tok_id >= cfg.vocab_size {
                return Err(TensorError::InvalidShape(format!(
                    "token id {tok_id} >= vocab_size {}",
                    cfg.vocab_size
                )));
            }
            let off = tok_id * d_model;
            h.extend_from_slice(&emb_table.data[off..off + d_model]);
        }

        let cos = &self.decoder.cos;
        let sin = &self.decoder.sin;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        // 2. Transformer blocks with incremental KV cache
        for (layer_idx, block) in self.decoder.blocks.iter().enumerate() {
            let normed1 = rms_norm_2d(&h, t_new, &block.norm1);
            let mut q = linear_2d(&normed1, t_new, &block.attn.wq);
            let mut k = linear_2d(&normed1, t_new, &block.attn.wk);
            let v = linear_2d(&normed1, t_new, &block.attn.wv);

            // Apply RoPE in-place for positions `start_pos .. start_pos + t_new`
            apply_rope_2d(&mut q, t_new, n_heads, head_dim, half, cos, sin, start_pos);
            apply_rope_2d(&mut k, t_new, n_heads, head_dim, half, cos, sin, start_pos);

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

            let proj = linear_2d(&attn_out, t_new, &block.attn.wo);
            for (hi, pi) in h.iter_mut().zip(proj.iter()) {
                *hi += *pi;
            }

            let normed2 = rms_norm_2d(&h, t_new, &block.norm2);
            let ffn_out = swiglu_2d(&normed2, t_new, &block.ffn);
            for (hi, fi) in h.iter_mut().zip(ffn_out.iter()) {
                *hi += *fi;
            }
        }

        let final_h = rms_norm_2d(&h, t_new, &self.decoder.final_norm);
        let logits = linear_2d(&final_h, t_new, &self.decoder.lm_head);
        Tensor::new(logits, vec![t_new, cfg.vocab_size])
    }

    /// Generates `max_new_tokens` autoregressively using incremental KV-caching.
    pub fn generate_cached(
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
        let max_ctx = self.decoder.config.max_seq_len;
        if ids.len() >= max_ctx {
            ids = ids[ids.len() - (max_ctx - 1)..].to_vec();
        }

        let mut cache = KvCache::for_decoder(self.decoder);
        let prefill_logits = self.forward_step(&ids, &mut cache)?;
        let v = self.decoder.config.vocab_size;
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
}

pub(crate) fn sample_next_token(
    logits: &mut [f32],
    temperature: f32,
    top_k: Option<usize>,
    rng: &mut SeededRng,
    fallback_id: usize,
) -> Result<usize, TensorError> {
    if temperature <= 0.0 {
        return Ok(logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(fallback_id));
    }
    for v in logits.iter_mut() {
        *v /= temperature;
    }
    if let Some(k) = top_k {
        if k > 0 && k < logits.len() {
            let mut sorted = logits.to_vec();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let threshold = sorted[k - 1];
            for v in logits.iter_mut() {
                if *v < threshold {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
    }
    let probs = Tensor::new(logits.to_vec(), vec![1, logits.len()])?
        .softmax(1)?
        .data;
    Ok(rng.sample_categorical(&probs))
}

pub(crate) fn rms_norm_rows(
    x: &[f32],
    rows: usize,
    dim: usize,
    gamma: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let mut sq = 0.0_f32;
        for &v in row {
            sq += v * v;
        }
        let inv_rms = 1.0_f32 / ((sq / (dim as f32)) + eps).sqrt();
        let dst = &mut out[r * dim..(r + 1) * dim];
        for j in 0..dim {
            dst[j] = row[j] * inv_rms * gamma[j];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_attention_cached(
    q: &[f32],
    layer_cache: &LayerKvCache,
    t_new: usize,
    start_pos: usize,
    d_model: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Vec<f32> {
    let total_len = layer_cache.seq_len;
    let mut attn_out = vec![0.0_f32; t_new * d_model];
    let mut scores = vec![0.0_f32; total_len];
    for t in 0..t_new {
        let abs_pos = start_pos + t;
        for head in 0..n_heads {
            let q_off = (t * n_heads + head) * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];

            let valid_k = abs_pos + 1;
            let mut max_s = f32::NEG_INFINITY;
            for (kp, score_slot) in scores.iter_mut().take(valid_k).enumerate() {
                let k_off = (kp * n_heads + head) * head_dim;
                let k_vec = &layer_cache.k[k_off..k_off + head_dim];
                let mut dot = 0.0_f32;
                for j in 0..head_dim {
                    dot += q_vec[j] * k_vec[j];
                }
                let s = dot * scale;
                *score_slot = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0_f32;
            for slot in scores.iter_mut().take(valid_k) {
                let e = (*slot - max_s).exp();
                *slot = e;
                sum_exp += e;
            }
            let inv_sum = 1.0_f32 / sum_exp.max(1e-12);

            let out_off = t * d_model + head * head_dim;
            for (kp, &w_raw) in scores.iter().take(valid_k).enumerate() {
                let w = w_raw * inv_sum;
                let v_off = (kp * n_heads + head) * head_dim;
                let v_vec = &layer_cache.v[v_off..v_off + head_dim];
                for j in 0..head_dim {
                    attn_out[out_off + j] += w * v_vec[j];
                }
            }
        }
    }
    attn_out
}

pub(crate) fn silu_mul_into(g: &mut [f32], u: &[f32]) {
    for (gi, &ui) in g.iter_mut().zip(u.iter()) {
        let sig = if *gi >= 0.0 {
            1.0 / (1.0 + (-*gi).exp())
        } else {
            let e = gi.exp();
            e / (1.0 + e)
        };
        *gi = (*gi * sig) * ui;
    }
}

fn rms_norm_2d(x: &[f32], rows: usize, norm: &RMSNorm) -> Vec<f32> {
    let gamma = norm.gamma.data().data;
    rms_norm_rows(x, rows, norm.normalized_dim, &gamma, norm.eps)
}

fn linear_2d(x: &[f32], rows: usize, layer: &Linear) -> Vec<f32> {
    let in_f = layer.in_features;
    let out_f = layer.out_features;
    let w = layer.weight.data();
    let bias = layer.bias.as_ref().map(|b| b.data().data);

    let mut out = vec![0.0_f32; rows * out_f];
    for i in 0..rows {
        let x_row = &x[i * in_f..(i + 1) * in_f];
        let o_row = &mut out[i * out_f..(i + 1) * out_f];
        for (k, &xik) in x_row.iter().enumerate() {
            let w_row = &w.data[k * out_f..(k + 1) * out_f];
            for j in 0..out_f {
                o_row[j] += xik * w_row[j];
            }
        }
        if let Some(ref b) = bias {
            for j in 0..out_f {
                o_row[j] += b[j];
            }
        }
    }
    out
}

fn swiglu_2d(x: &[f32], rows: usize, ffn: &SwiGluFfn) -> Vec<f32> {
    let mut g = linear_2d(x, rows, &ffn.w_gate);
    let u = linear_2d(x, rows, &ffn.w_up);
    silu_mul_into(&mut g, &u);
    linear_2d(&g, rows, &ffn.w_down)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rope_2d(
    buf: &mut [f32],
    t_new: usize,
    n_heads: usize,
    head_dim: usize,
    half: usize,
    cos: &Tensor,
    sin: &Tensor,
    start_pos: usize,
) {
    for t in 0..t_new {
        let freq_off = (start_pos + t) * half;
        for h in 0..n_heads {
            let off = (t * n_heads + h) * head_dim;
            for j in 0..half {
                let c = cos.data[freq_off + j];
                let s = sin.data[freq_off + j];
                let x0 = buf[off + j];
                let x1 = buf[off + half + j];
                buf[off + j] = x0 * c - x1 * s;
                buf[off + half + j] = x0 * s + x1 * c;
            }
        }
    }
}
