//! Thread-safe (`Send + Sync`), zero-autograd INT8 quantized decoder with incremental KV-cache.
//!
//! Optimized for CPU execution via column-major INT8 layout, runtime AVX2+FMA SIMD kernels,
//! a persistent `CpuPool`, zero-alloc scratch reuse, and parallel direct `.safetensors` quantization.

use crate::gguf::{load_gguf_bundle, ChatPromptStyle, GgufModelInfo};
use crate::kv_cache::{
    apply_rope_mode_2d, causal_attention_cached_into, rms_norm_rows_inplace, rms_norm_rows_into,
    sample_next_token, silu_mul_into, KvCache, LayerKvCache,
};
use crate::pool::parallel_for;
use crate::quant::{matmul_multi_m1_into, QuantizedMatrixInt8};
use allstats_autograd::precompute_rope_freqs;
use allstats_llm::{format_chat_messages, ChatMessage};
use allstats_nn::{parse_safetensors_header, SafetensorsTensorView};
use allstats_tensor::{JsonValue, SeededRng, Tensor, TensorError};
use allstats_tokenizer::{BpeTokenizer, GgufTokenizer, Tokenizer};
use allstats_transformer::{TransformerConfig, TransformerDecoder};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct QuantizedBlock {
    pub norm1_gamma: Vec<f32>,
    pub wq: QuantizedMatrixInt8,
    pub wk: QuantizedMatrixInt8,
    pub wv: QuantizedMatrixInt8,
    pub wo: QuantizedMatrixInt8,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub q_norm_gamma: Option<Vec<f32>>,
    pub k_norm_gamma: Option<Vec<f32>>,
    pub norm2_gamma: Vec<f32>,
    pub w_gate: QuantizedMatrixInt8,
    pub w_up: QuantizedMatrixInt8,
    pub w_down: QuantizedMatrixInt8,
}

impl QuantizedBlock {
    pub fn byte_size(&self) -> usize {
        let opt_bytes = |o: &Option<Vec<f32>>| o.as_ref().map_or(0, |v| v.len() * 4);
        self.norm1_gamma.len() * std::mem::size_of::<f32>()
            + self.wq.byte_size()
            + self.wk.byte_size()
            + self.wv.byte_size()
            + self.wo.byte_size()
            + opt_bytes(&self.bq)
            + opt_bytes(&self.bk)
            + opt_bytes(&self.bv)
            + opt_bytes(&self.q_norm_gamma)
            + opt_bytes(&self.k_norm_gamma)
            + self.norm2_gamma.len() * std::mem::size_of::<f32>()
            + self.w_gate.byte_size()
            + self.w_up.byte_size()
            + self.w_down.byte_size()
    }
}

/// Reusable activation scratch buffers across layers and decoding steps (avoids hot-loop allocations).
#[derive(Debug, Default, Clone)]
pub struct DecodeScratch {
    pub h: Vec<f32>,
    pub normed: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub ffn_out: Vec<f32>,
    pub logits: Vec<f32>,
    pub scores: Vec<f32>,
}

/// Lock-free (`Send + Sync`) INT8 quantized causal decoder for concurrent multi-thread serving.
#[derive(Debug, Clone)]
pub struct QuantizedDecoder {
    pub config: TransformerConfig,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_neox: bool,
    pub bos_token_id: usize,
    pub eos_token_id: usize,
    pub token_emb: Vec<f32>,
    pub blocks: Vec<QuantizedBlock>,
    pub final_norm_gamma: Vec<f32>,
    pub lm_head: QuantizedMatrixInt8,
    pub cos: Tensor,
    pub sin: Tensor,
}

fn take_view<'a>(
    views: &'a BTreeMap<String, SafetensorsTensorView>,
    name: &str,
    expected_shape: &[usize],
) -> Result<&'a SafetensorsTensorView, String> {
    let v = views
        .get(name)
        .ok_or_else(|| format!("safetensors missing parameter '{name}'"))?;
    if v.shape != expected_shape {
        return Err(format!(
            "shape mismatch for '{name}': expected {expected_shape:?}, got {:?}",
            v.shape
        ));
    }
    Ok(v)
}

fn decode_f32_le(data_buf: &[u8], view: &SafetensorsTensorView) -> Vec<f32> {
    let slice = &data_buf[view.start..view.end];
    let mut out = Vec::with_capacity(slice.len() / 4);
    let (chunks, _) = slice.as_chunks::<4>();
    for &c in chunks {
        out.push(f32::from_le_bytes(c));
    }
    out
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
                bq: None,
                bk: None,
                bv: None,
                q_norm_gamma: None,
                k_norm_gamma: None,
                norm2_gamma: b.norm2.gamma.data().data,
                w_gate: QuantizedMatrixInt8::from_tensor(&b.ffn.w_gate.weight.data())?,
                w_up: QuantizedMatrixInt8::from_tensor(&b.ffn.w_up.weight.data())?,
                w_down: QuantizedMatrixInt8::from_tensor(&b.ffn.w_down.weight.data())?,
            });
        }
        Ok(Self {
            head_dim: dec.config.head_dim(),
            n_kv_heads: dec.config.n_heads,
            rope_neox: true,
            bos_token_id: BpeTokenizer::default().bos_id(),
            eos_token_id: BpeTokenizer::default().eos_id(),
            config: dec.config.clone(),
            token_emb: dec.token_emb.weight.data().data,
            blocks,
            final_norm_gamma: dec.final_norm.gamma.data().data,
            lm_head: QuantizedMatrixInt8::from_tensor(&dec.lm_head.weight.data())?,
            cos: dec.cos.clone(),
            sin: dec.sin.clone(),
        })
    }

    /// Loads an FP32 `.safetensors` checkpoint directly into INT8 weights in parallel without
    /// building an autograd graph or duplicating all weights as intermediate `Vec<f32>`.
    pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        Self::load_with_tokenizer_hash(path).map(|(decoder, _)| decoder)
    }

    pub fn load_with_tokenizer_hash<P: AsRef<Path>>(
        path: P,
    ) -> Result<(Self, Option<String>), String> {
        let bytes =
            fs::read(path.as_ref()).map_err(|e| format!("failed to read safetensors: {e}"))?;
        let (header_end, views, meta) = parse_safetensors_header(&bytes)?;
        let data_buf = &bytes[header_end..];

        let cfg_str = meta
            .get("allstats_config")
            .ok_or_else(|| "safetensors missing '__metadata__.allstats_config'".to_string())?;
        let cfg_json = JsonValue::parse(cfg_str)?;
        let cfg = TransformerConfig::from_json(&cfg_json)?;
        cfg.validate()?;

        let (v, d, ffn) = (cfg.vocab_size, cfg.d_model, cfg.ffn_dim);
        let token_emb = decode_f32_le(data_buf, take_view(&views, "token_emb.weight", &[v, d])?);
        let final_norm_gamma =
            decode_f32_le(data_buf, take_view(&views, "final_norm.gamma", &[d])?);

        let mut norm1_gammas = Vec::with_capacity(cfg.n_layers);
        let mut norm2_gammas = Vec::with_capacity(cfg.n_layers);
        // Validate & schedule all quantized matrices upfront; place largest (`lm_head`) first for LPT balance.
        let mut specs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(cfg.n_layers * 7 + 1);
        let lm_view = take_view(&views, "lm_head.weight", &[d, v])?;
        specs.push((lm_view.start, lm_view.end, d, v));

        for idx in 0..cfg.n_layers {
            norm1_gammas.push(decode_f32_le(
                data_buf,
                take_view(&views, &format!("blocks.{idx}.norm1.gamma"), &[d])?,
            ));
            norm2_gammas.push(decode_f32_le(
                data_buf,
                take_view(&views, &format!("blocks.{idx}.norm2.gamma"), &[d])?,
            ));
            for (suffix, rows, cols) in [
                ("attn.wq.weight", d, d),
                ("attn.wk.weight", d, d),
                ("attn.wv.weight", d, d),
                ("attn.wo.weight", d, d),
                ("ffn.w_gate.weight", d, ffn),
                ("ffn.w_up.weight", d, ffn),
                ("ffn.w_down.weight", ffn, d),
            ] {
                let tv = take_view(&views, &format!("blocks.{idx}.{suffix}"), &[rows, cols])?;
                specs.push((tv.start, tv.end, rows, cols));
            }
        }

        let mut results: Vec<Option<Result<QuantizedMatrixInt8, String>>> =
            (0..specs.len()).map(|_| None).collect();
        let res_addr = results.as_mut_ptr() as usize;
        parallel_for(specs.len(), 1, |start_i, end_i| {
            // Safety: `parallel_for` partitions `[0, specs.len())` into disjoint intervals.
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    (res_addr as *mut Option<Result<QuantizedMatrixInt8, String>>).add(start_i),
                    end_i - start_i,
                )
            };
            for (offset, slot) in out_slice.iter_mut().enumerate() {
                let (st, en, rows, cols) = specs[start_i + offset];
                *slot = Some(
                    QuantizedMatrixInt8::from_le_bytes(&data_buf[st..en], rows, cols)
                        .map_err(|e| format!("{e}")),
                );
            }
        });

        let mut iter = results.into_iter().map(|opt| opt.expect("quant slot"));
        let lm_head = iter.next().expect("lm_head slot")?;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for (n1, n2) in norm1_gammas.into_iter().zip(norm2_gammas) {
            blocks.push(QuantizedBlock {
                norm1_gamma: n1,
                wq: iter.next().expect("wq")?,
                wk: iter.next().expect("wk")?,
                wv: iter.next().expect("wv")?,
                wo: iter.next().expect("wo")?,
                bq: None,
                bk: None,
                bv: None,
                q_norm_gamma: None,
                k_norm_gamma: None,
                norm2_gamma: n2,
                w_gate: iter.next().expect("w_gate")?,
                w_up: iter.next().expect("w_up")?,
                w_down: iter.next().expect("w_down")?,
            });
        }

        let head_dim = cfg.head_dim();
        let (cos, sin) = precompute_rope_freqs(cfg.max_seq_len, head_dim, cfg.rope_base);
        Ok((
            Self {
                n_kv_heads: cfg.n_heads,
                head_dim,
                rope_neox: true,
                bos_token_id: BpeTokenizer::default().bos_id(),
                eos_token_id: BpeTokenizer::default().eos_id(),
                config: cfg,
                token_emb,
                blocks,
                final_norm_gamma,
                lm_head,
                cos,
                sin,
            },
            meta.get("tokenizer_sha256").cloned(),
        ))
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
        let head_dim = self.head_dim;
        let prealloc_tokens = self.config.max_seq_len.min(256);
        let prealloc_floats = prealloc_tokens * self.n_kv_heads * head_dim;
        KvCache {
            layers: (0..self.config.n_layers)
                .map(|_| LayerKvCache {
                    k: Vec::with_capacity(prealloc_floats),
                    v: Vec::with_capacity(prealloc_floats),
                    seq_len: 0,
                    n_heads: self.n_kv_heads,
                    head_dim,
                })
                .collect(),
            max_seq_len: self.config.max_seq_len,
        }
    }

    /// Runs one prefill or decode step reusing `scratch` buffers (`scratch.logits` holds `[t_new, vocab_size]`).
    pub fn forward_step_with_scratch(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
        scratch: &mut DecodeScratch,
    ) -> Result<(), TensorError> {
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
        let ffn_dim = cfg.ffn_dim;
        let n_heads = cfg.n_heads;
        let n_kv_heads = self.n_kv_heads;
        let head_dim = self.head_dim;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let half = head_dim / 2;
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        scratch.h.clear();
        scratch.h.reserve(t_new * d_model);
        for &tok_id in token_ids {
            if tok_id >= cfg.vocab_size {
                return Err(TensorError::InvalidShape(format!(
                    "token id {tok_id} >= vocab_size {}",
                    cfg.vocab_size
                )));
            }
            let off = tok_id * d_model;
            scratch
                .h
                .extend_from_slice(&self.token_emb[off..off + d_model]);
        }

        let td = t_new * d_model;
        let tf = t_new * ffn_dim;
        scratch.normed.resize(td, 0.0);
        scratch.q.resize(t_new * q_dim, 0.0);
        scratch.k.resize(t_new * kv_dim, 0.0);
        scratch.v.resize(t_new * kv_dim, 0.0);
        scratch.attn_out.resize(t_new * q_dim, 0.0);
        scratch.proj.resize(td, 0.0);
        scratch.gate.resize(tf, 0.0);
        scratch.up.resize(tf, 0.0);
        scratch.ffn_out.resize(td, 0.0);
        scratch.logits.resize(t_new * cfg.vocab_size, 0.0);

        for (layer_idx, block) in self.blocks.iter().enumerate() {
            rms_norm_rows_into(
                &scratch.h,
                t_new,
                d_model,
                &block.norm1_gamma,
                cfg.rms_eps,
                &mut scratch.normed,
            );
            if t_new == 1 {
                matmul_multi_m1_into(
                    &mut [
                        (&block.wq, &mut scratch.q),
                        (&block.wk, &mut scratch.k),
                        (&block.wv, &mut scratch.v),
                    ],
                    &scratch.normed,
                )?;
            } else {
                block
                    .wq
                    .matmul_rows_into(&scratch.normed, t_new, &mut scratch.q)?;
                block
                    .wk
                    .matmul_rows_into(&scratch.normed, t_new, &mut scratch.k)?;
                block
                    .wv
                    .matmul_rows_into(&scratch.normed, t_new, &mut scratch.v)?;
            }

            for (buf, dim, opt_bias) in [
                (&mut scratch.q, q_dim, &block.bq),
                (&mut scratch.k, kv_dim, &block.bk),
                (&mut scratch.v, kv_dim, &block.bv),
            ] {
                if let Some(bias) = opt_bias {
                    for row in buf.chunks_exact_mut(dim) {
                        for (dst, &b) in row.iter_mut().zip(bias.iter()) {
                            *dst += b;
                        }
                    }
                }
            }
            if let Some(ref qn) = block.q_norm_gamma {
                rms_norm_rows_inplace(&mut scratch.q, t_new * n_heads, head_dim, qn, cfg.rms_eps);
            }
            if let Some(ref kn) = block.k_norm_gamma {
                rms_norm_rows_inplace(
                    &mut scratch.k,
                    t_new * n_kv_heads,
                    head_dim,
                    kn,
                    cfg.rms_eps,
                );
            }

            apply_rope_mode_2d(
                &mut scratch.q,
                t_new,
                n_heads,
                head_dim,
                half,
                &self.cos,
                &self.sin,
                start_pos,
                self.rope_neox,
            );
            apply_rope_mode_2d(
                &mut scratch.k,
                t_new,
                n_kv_heads,
                head_dim,
                half,
                &self.cos,
                &self.sin,
                start_pos,
                self.rope_neox,
            );

            let layer_cache = &mut cache.layers[layer_idx];
            layer_cache.append_step(&scratch.k, &scratch.v, t_new);

            causal_attention_cached_into(
                &scratch.q,
                layer_cache,
                t_new,
                start_pos,
                q_dim,
                n_heads,
                head_dim,
                scale,
                &mut scratch.attn_out,
                &mut scratch.scores,
            );
            block
                .wo
                .matmul_rows_into(&scratch.attn_out, t_new, &mut scratch.proj)?;
            for (hi, pi) in scratch.h.iter_mut().zip(scratch.proj.iter()) {
                *hi += *pi;
            }

            rms_norm_rows_into(
                &scratch.h,
                t_new,
                d_model,
                &block.norm2_gamma,
                cfg.rms_eps,
                &mut scratch.normed,
            );
            if t_new == 1 {
                matmul_multi_m1_into(
                    &mut [
                        (&block.w_gate, &mut scratch.gate),
                        (&block.w_up, &mut scratch.up),
                    ],
                    &scratch.normed,
                )?;
            } else {
                block
                    .w_gate
                    .matmul_rows_into(&scratch.normed, t_new, &mut scratch.gate)?;
                block
                    .w_up
                    .matmul_rows_into(&scratch.normed, t_new, &mut scratch.up)?;
            }
            silu_mul_into(&mut scratch.gate, &scratch.up);
            block
                .w_down
                .matmul_rows_into(&scratch.gate, t_new, &mut scratch.ffn_out)?;
            for (hi, fi) in scratch.h.iter_mut().zip(scratch.ffn_out.iter()) {
                *hi += *fi;
            }
        }

        rms_norm_rows_into(
            &scratch.h,
            t_new,
            d_model,
            &self.final_norm_gamma,
            cfg.rms_eps,
            &mut scratch.normed,
        );
        self.lm_head
            .matmul_rows_into(&scratch.normed, t_new, &mut scratch.logits)
    }

    pub fn forward_step(
        &self,
        token_ids: &[usize],
        cache: &mut KvCache,
    ) -> Result<Tensor, TensorError> {
        let mut scratch = DecodeScratch::default();
        self.forward_step_with_scratch(token_ids, cache, &mut scratch)?;
        Tensor::new(
            scratch.logits,
            vec![token_ids.len(), self.config.vocab_size],
        )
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
        let mut scratch = DecodeScratch::default();
        self.forward_step_with_scratch(&ids, &mut cache, &mut scratch)?;
        let v = self.config.vocab_size;
        let mut last_logits = scratch.logits[(ids.len() - 1) * v..ids.len() * v].to_vec();

        for step in 0..max_new_tokens {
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
            if step + 1 < max_new_tokens && cache.seq_len() < max_ctx {
                self.forward_step_with_scratch(&[next_id], &mut cache, &mut scratch)?;
                last_logits.copy_from_slice(&scratch.logits[..v]);
            }
        }

        Ok(tokenizer.decode(&ids))
    }

    pub fn load_gguf<P: AsRef<Path>>(
        path: P,
    ) -> Result<(Self, GgufTokenizer, GgufModelInfo), TensorError> {
        load_gguf_bundle(path)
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
        let mut stop_ids = vec![tokenizer.eos_id()];
        let end_tok = tokenizer.encode_with_special("<|end|>", true, false);
        if end_tok.len() == 1 {
            stop_ids.push(end_tok[0]);
        }
        self.decode_chat_until_stop(
            ids,
            max_new_tokens,
            temperature,
            top_k,
            rng,
            1.15,
            true,
            &stop_ids,
            &["<|end|>", "<|user|>", "<|system|>"],
            |slice| tokenizer.decode(slice),
        )
    }

    /// Generates an assistant reply for a GGUF model using its detected `ChatPromptStyle` and `GgufTokenizer`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_gguf(
        &self,
        tokenizer: &GgufTokenizer,
        style: ChatPromptStyle,
        history: &[ChatMessage],
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut SeededRng,
    ) -> Result<String, TensorError> {
        let prompt = style.format_prompt(history);
        let add_bos = style.add_bos_prefix() && tokenizer.add_bos;
        let mut ids = tokenizer.encode_with_options(&prompt, add_bos, false);
        if ids.is_empty() {
            ids.push(self.bos_token_id);
        }

        let stop_tags = style.stop_strings();
        let mut stop_ids = Vec::with_capacity(stop_tags.len() + 1);
        stop_ids.push(self.eos_token_id);
        for &tag in stop_tags {
            if let Some(tid) = tokenizer.token_id(tag) {
                if !stop_ids.contains(&tid) {
                    stop_ids.push(tid);
                }
            }
        }

        self.decode_chat_until_stop(
            ids,
            max_new_tokens,
            temperature,
            top_k,
            rng,
            1.08,
            false,
            &stop_ids,
            stop_tags,
            |slice| tokenizer.decode_with_options(slice, false),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_chat_until_stop<F>(
        &self,
        mut ids: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut SeededRng,
        rep_penalty: f32,
        include_prompt_in_rep: bool,
        stop_ids: &[usize],
        stop_tags: &[&str],
        decode_fn: F,
    ) -> Result<String, TensorError>
    where
        F: Fn(&[usize]) -> String,
    {
        let max_ctx = self.config.max_seq_len;
        if ids.len() >= max_ctx {
            ids = ids[ids.len() - (max_ctx - 1)..].to_vec();
        }

        let mut cache = self.new_cache();
        let mut scratch = DecodeScratch::default();
        self.forward_step_with_scratch(&ids, &mut cache, &mut scratch)?;
        let v = self.config.vocab_size;
        let mut last_logits = scratch.logits[(ids.len() - 1) * v..ids.len() * v].to_vec();

        let primary_eos = stop_ids.first().copied().unwrap_or(self.eos_token_id);
        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let mut seen_toks = Vec::with_capacity(128);

        for step in 0..max_new_tokens {
            if cache.seq_len() >= max_ctx {
                break;
            }
            if rep_penalty > 1.0 {
                seen_toks.clear();
                if include_prompt_in_rep {
                    let start = (ids.len() + gen_ids.len()).saturating_sub(128);
                    seen_toks.extend(ids.iter().chain(gen_ids.iter()).skip(start).copied());
                } else {
                    let start = gen_ids.len().saturating_sub(64);
                    seen_toks.extend(gen_ids.iter().skip(start).copied());
                }
                seen_toks.sort_unstable();
                seen_toks.dedup();
                for &tok_id in &seen_toks {
                    if stop_ids.contains(&tok_id) {
                        continue;
                    }
                    if let Some(val) = last_logits.get_mut(tok_id) {
                        *val = if *val > 0.0 {
                            *val / rep_penalty
                        } else {
                            *val * rep_penalty
                        };
                    }
                }
            }
            let next_id =
                sample_next_token(&mut last_logits, temperature, top_k, rng, primary_eos)?;
            if stop_ids.contains(&next_id) {
                break;
            }
            gen_ids.push(next_id);
            let tail_start = gen_ids.len().saturating_sub(10);
            let tail = decode_fn(&gen_ids[tail_start..]);
            if stop_tags.iter().any(|tag| tail.contains(tag)) {
                break;
            }
            if step + 1 < max_new_tokens && cache.seq_len() < max_ctx {
                self.forward_step_with_scratch(&[next_id], &mut cache, &mut scratch)?;
                last_logits.copy_from_slice(&scratch.logits[..v]);
            }
        }

        let mut reply = decode_fn(&gen_ids);
        let mut cut_at = reply.len();
        for &stop_tag in stop_tags {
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
