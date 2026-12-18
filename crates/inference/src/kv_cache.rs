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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut k = 0usize;
    while k + 16 <= len {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(k)), _mm256_loadu_ps(pb.add(k)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(k + 8)),
            _mm256_loadu_ps(pb.add(k + 8)),
            acc1,
        );
        k += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while k + 8 <= len {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(k)), _mm256_loadu_ps(pb.add(k)), acc0);
        k += 8;
    }
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    let mut tmp = [0.0_f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), sum128);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    while k < len {
        sum += *pa.add(k) * *pb.add(k);
        k += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], alpha: f32, src: &[f32]) {
    use std::arch::x86_64::*;

    let len = dst.len();
    let pd = dst.as_mut_ptr();
    let ps = src.as_ptr();
    let va = _mm256_set1_ps(alpha);
    let mut k = 0usize;
    while k + 16 <= len {
        let d0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(ps.add(k)), _mm256_loadu_ps(pd.add(k)));
        let d1 = _mm256_fmadd_ps(
            va,
            _mm256_loadu_ps(ps.add(k + 8)),
            _mm256_loadu_ps(pd.add(k + 8)),
        );
        _mm256_storeu_ps(pd.add(k), d0);
        _mm256_storeu_ps(pd.add(k + 8), d1);
        k += 16;
    }
    while k + 8 <= len {
        let d0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(ps.add(k)), _mm256_loadu_ps(pd.add(k)));
        _mm256_storeu_ps(pd.add(k), d0);
        k += 8;
    }
    while k < len {
        *pd.add(k) += alpha * *ps.add(k);
        k += 1;
    }
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
pub(crate) fn axpy_f32(dst: &mut [f32], alpha: f32, src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { axpy_f32_avx2(dst, alpha, src) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

pub(crate) fn sample_next_token(
    logits: &mut [f32],
    temperature: f32,
    top_k: Option<usize>,
    rng: &mut SeededRng,
    fallback_id: usize,
) -> Result<usize, TensorError> {
    if logits.is_empty() {
        return Ok(fallback_id);
    }
    if temperature <= 0.0 {
        let mut best_i = fallback_id.min(logits.len() - 1);
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return Ok(best_i);
    }

    let inv_t = 1.0_f32 / temperature;
    if let Some(k) = top_k {
        if k > 0 && k < logits.len() {
            // O(V) quickselect finds top-k indices without sorting or calling exp() across the whole vocab.
            let mut top_idx: Vec<usize> = (0..logits.len()).collect();
            top_idx.select_nth_unstable_by(k - 1, |&ia, &ib| {
                logits[ib]
                    .partial_cmp(&logits[ia])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            top_idx.truncate(k);

            let mut max_v = f32::NEG_INFINITY;
            for &idx in &top_idx {
                let s = logits[idx] * inv_t;
                if s > max_v {
                    max_v = s;
                }
            }
            let mut probs = Vec::with_capacity(k);
            let mut sum_exp = 0.0_f32;
            for &idx in &top_idx {
                let e = (logits[idx] * inv_t - max_v).exp();
                sum_exp += e;
                probs.push(e);
            }
            let inv_sum = 1.0_f32 / sum_exp.max(1e-12);
            for p in &mut probs {
                *p *= inv_sum;
            }
            let local_pick = rng.sample_categorical(&probs);
            return Ok(top_idx[local_pick]);
        }
    }

    let mut max_v = f32::NEG_INFINITY;
    for v in logits.iter_mut() {
        *v *= inv_t;
        if *v > max_v {
            max_v = *v;
        }
    }
    let mut sum_exp = 0.0_f32;
    for v in logits.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum_exp += e;
    }
    let inv_sum = 1.0_f32 / sum_exp.max(1e-12);
    for v in logits.iter_mut() {
        *v *= inv_sum;
    }
    Ok(rng.sample_categorical(logits))
}

pub(crate) fn rms_norm_rows_into(
    x: &[f32],
    rows: usize,
    dim: usize,
    gamma: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(out.len(), rows * dim);
    for r in 0..rows {
        let row = &x[r * dim..(r + 1) * dim];
        let sq = dot_f32(row, row);
        let inv_rms = 1.0_f32 / ((sq / (dim as f32)) + eps).sqrt();
        let dst = &mut out[r * dim..(r + 1) * dim];
        for ((d, &xr), &g) in dst.iter_mut().zip(row.iter()).zip(gamma.iter()) {
            *d = xr * inv_rms * g;
        }
    }
}

pub(crate) fn rms_norm_rows(
    x: &[f32],
    rows: usize,
    dim: usize,
    gamma: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    rms_norm_rows_into(x, rows, dim, gamma, eps, &mut out);
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_attention_cached_into(
    q: &[f32],
    layer_cache: &LayerKvCache,
    t_new: usize,
    start_pos: usize,
    _d_model: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f32,
    attn_out: &mut [f32],
    scores_buf: &mut Vec<f32>,
) {
    let total_len = layer_cache.seq_len;
    let n_kv_heads = layer_cache.n_heads.max(1);
    let kv_group = (n_heads / n_kv_heads).max(1);
    let q_stride = n_heads * head_dim;
    attn_out.fill(0.0);
    if scores_buf.len() < total_len {
        scores_buf.resize(total_len, 0.0);
    }
    let scores = &mut scores_buf[..total_len];
    for t in 0..t_new {
        let abs_pos = start_pos + t;
        for head in 0..n_heads {
            let kv_head = head / kv_group;
            let q_off = t * q_stride + head * head_dim;
            let q_vec = &q[q_off..q_off + head_dim];

            let valid_k = abs_pos + 1;
            let mut max_s = f32::NEG_INFINITY;
            for (kp, score_slot) in scores.iter_mut().take(valid_k).enumerate() {
                let k_off = (kp * n_kv_heads + kv_head) * head_dim;
                let k_vec = &layer_cache.k[k_off..k_off + head_dim];
                let s = dot_f32(q_vec, k_vec) * scale;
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

            let out_off = t * q_stride + head * head_dim;
            let dst = &mut attn_out[out_off..out_off + head_dim];
            for (kp, &w_raw) in scores.iter().take(valid_k).enumerate() {
                let v_off = (kp * n_kv_heads + kv_head) * head_dim;
                let v_vec = &layer_cache.v[v_off..v_off + head_dim];
                axpy_f32(dst, w_raw * inv_sum, v_vec);
            }
        }
    }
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
    let mut attn_out = vec![0.0_f32; t_new * d_model];
    let mut scores = Vec::new();
    causal_attention_cached_into(
        q,
        layer_cache,
        t_new,
        start_pos,
        d_model,
        n_heads,
        head_dim,
        scale,
        &mut attn_out,
        &mut scores,
    );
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

pub(crate) fn rms_norm_rows_inplace(
    x: &mut [f32],
    rows: usize,
    dim: usize,
    gamma: &[f32],
    eps: f32,
) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let sq = dot_f32(row, row);
        let inv_rms = 1.0_f32 / ((sq / (dim as f32)) + eps).sqrt();
        for (xr, &g) in row.iter_mut().zip(gamma.iter()) {
            *xr *= inv_rms * g;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rope_mode_2d(
    buf: &mut [f32],
    t_new: usize,
    n_heads: usize,
    head_dim: usize,
    half: usize,
    cos: &Tensor,
    sin: &Tensor,
    start_pos: usize,
    neox: bool,
) {
    for t in 0..t_new {
        let freq_off = (start_pos + t) * half;
        for h in 0..n_heads {
            let off = (t * n_heads + h) * head_dim;
            if neox {
                for j in 0..half {
                    let c = cos.data[freq_off + j];
                    let s = sin.data[freq_off + j];
                    let x0 = buf[off + j];
                    let x1 = buf[off + half + j];
                    buf[off + j] = x0 * c - x1 * s;
                    buf[off + half + j] = x0 * s + x1 * c;
                }
            } else {
                for j in 0..half {
                    let c = cos.data[freq_off + j];
                    let s = sin.data[freq_off + j];
                    let i0 = off + 2 * j;
                    let x0 = buf[i0];
                    let x1 = buf[i0 + 1];
                    buf[i0] = x0 * c - x1 * s;
                    buf[i0 + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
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
    apply_rope_mode_2d(
        buf, t_new, n_heads, head_dim, half, cos, sin, start_pos, true,
    );
}
