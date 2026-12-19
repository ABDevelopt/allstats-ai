//! Phase IX GPU Scaling Bridge & INT8 Inference Parity Verifier.
//!
//! Loads a PyTorch-exported `.safetensors` checkpoint into both:
//!   1. FP32 `TransformerDecoder` (verifying `max_abs_diff < 1e-4` against PyTorch logits), and
//!   2. Lock-free (`Send + Sync`) INT8 `QuantizedDecoder` with incremental KV-cache.
//!
//! Usage:
//!   cargo run --release -j 1 --example verify_scaling_bridge -- checkpoints/gpu_bridge_micro.safetensors checkpoints/gpu_bridge_parity.json [checkpoints/bpe_v0.1.json]

use allstats_ai::autograd::no_grad;
use allstats_ai::inference::{quantization_error, CachedDecoder, KvCache, QuantizedDecoder};
use allstats_ai::llm::{estimate_decoder_params, LlmFamily};
use allstats_ai::tensor::{JsonValue, SeededRng, Tensor};
use allstats_ai::tokenizer::{BpeTokenizer, Tokenizer};
use allstats_ai::transformer::TransformerDecoder;
use std::fs;
use std::path::Path;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let st_path = args
        .first()
        .map(String::as_str)
        .unwrap_or("checkpoints/gpu_bridge_micro.safetensors");
    let parity_path = args
        .get(1)
        .map(String::as_str)
        .unwrap_or("checkpoints/gpu_bridge_parity.json");
    let bpe_path = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("checkpoints/bpe_v0.1.json");

    if !Path::new(st_path).exists() {
        return Err(format!("Safetensors file tidak ditemukan: {st_path}").into());
    }

    println!("=== Allstats AI Phase IX Scaling Bridge Verification ===");
    let t_load = Instant::now();
    let (dec, meta) = TransformerDecoder::load_safetensors(st_path)?;
    let fp_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let t_qload = Instant::now();
    let qdec = QuantizedDecoder::load_safetensors(st_path)?;
    let q_load_ms = t_qload.elapsed().as_secs_f64() * 1000.0;

    let st_bytes = fs::metadata(st_path)?.len();
    let json_bytes = Path::new("checkpoints/mini_gpt_dpo.json")
        .exists()
        .then(|| fs::metadata("checkpoints/mini_gpt_dpo.json").ok())
        .flatten()
        .map(|m| m.len());

    println!(
        "Loaded safetensors '{st_path}' ({st_bytes} bytes, trainer={}, step={})",
        meta.get("trainer").map(String::as_str).unwrap_or("rust"),
        meta.get("step").map(String::as_str).unwrap_or("0")
    );
    if let Some(jb) = json_bytes {
        println!(
            "Checkpoint footprint: .safetensors={} B vs JSON={} B ({:.2}x smaller on disk)",
            st_bytes,
            jb,
            (jb as f64) / (st_bytes.max(1) as f64)
        );
    }
    println!(
        "Load times: FP32 TransformerDecoder={fp_load_ms:.2} ms | INT8 QuantizedDecoder={q_load_ms:.2} ms"
    );
    println!(
        "INT8 RAM footprint: {} B vs FP32 equivalent {} B ({:.2}x compression)",
        qdec.memory_bytes(),
        qdec.f32_equivalent_bytes(),
        (qdec.f32_equivalent_bytes() as f64) / (qdec.memory_bytes().max(1) as f64)
    );

    {
        let sha = allstats_ai::datasets::sha256_file(st_path)?;
        let tok_sha = allstats_ai::datasets::sha256_file(bpe_path)?;
        if meta.get("tokenizer_sha256") != Some(&tok_sha) {
            return Err("BPE SHA-256 mismatch or missing checkpoint metadata".into());
        }
        let raw = fs::read_to_string(parity_path)?;
        let parsed = JsonValue::parse(&raw)?;
        if parsed.get("checkpoint_sha256").and_then(JsonValue::as_str) != Some(sha.as_str())
            || parsed.get("tokenizer_sha256").and_then(JsonValue::as_str) != Some(tok_sha.as_str())
            || parsed
                .get("step")
                .and_then(JsonValue::as_usize)
                .ok_or("missing parity step")?
                != meta
                    .get("step")
                    .ok_or("missing checkpoint step")?
                    .parse::<usize>()?
        {
            return Err("Parity fixture does not match checkpoint, step or tokenizer".into());
        }
        let ids: Vec<usize> = parsed
            .get("input_ids")
            .and_then(JsonValue::as_array)
            .ok_or("parity JSON missing input_ids")?
            .iter()
            .map(JsonValue::as_usize)
            .collect::<Option<_>>()
            .ok_or("invalid input id")?;
        let py_logits: Vec<f32> = parsed
            .get("last_token_logits")
            .and_then(JsonValue::as_array)
            .ok_or("parity JSON missing last_token_logits")?
            .iter()
            .map(JsonValue::as_f32)
            .collect::<Option<_>>()
            .ok_or("invalid logits")?;

        let vocab = dec.config.vocab_size;
        if ids.is_empty()
            || ids.len() > dec.config.max_seq_len
            || ids.iter().any(|&x| x >= vocab)
            || py_logits.len() != vocab
            || py_logits.iter().any(|x| !x.is_finite())
        {
            return Err("Invalid parity dimensions, IDs or logits".into());
        }
        let rust_logits_all = no_grad(|| dec.forward_logits(std::slice::from_ref(&ids)))?.data();
        let offset = (ids.len() - 1) * vocab;
        let rust_last = &rust_logits_all.data[offset..offset + vocab];

        let mut max_abs_diff = 0.0_f32;
        for (&r, &p) in rust_last.iter().zip(py_logits.iter()) {
            let d = (r - p).abs();
            if !d.is_finite() {
                return Err("Non-finite logit".into());
            }
            if d > max_abs_diff {
                max_abs_diff = d;
            }
        }
        println!(
            "PyTorch <-> Rust FP32 logit parity (T={}, V={vocab}): max_abs_diff={max_abs_diff:.3e}",
            ids.len()
        );
        if max_abs_diff >= 1e-4 {
            return Err(format!("Parity check FAILED: max_abs_diff={max_abs_diff} >= 1e-4").into());
        }

        let mut cache_fp = KvCache::for_decoder(&dec);
        let fp_cached = CachedDecoder::new(&dec).forward_step(&ids, &mut cache_fp)?;
        let mut cache_q = qdec.new_cache();
        let q_cached = qdec.forward_step(&ids, &mut cache_q)?;
        let (mse, q_max_abs, cos) = quantization_error(
            &Tensor::new(
                fp_cached.data[offset..offset + vocab].to_vec(),
                vec![1, vocab],
            )?,
            &Tensor::new(
                q_cached.data[offset..offset + vocab].to_vec(),
                vec![1, vocab],
            )?,
        );
        println!(
            "Rust FP32 CachedDecoder <-> INT8 QuantizedDecoder (Send+Sync): MSE={mse:.3e} | max_abs={q_max_abs:.3e} | cos_sim={cos:.6}"
        );
        if !cos.is_finite() || cos <= 0.995 {
            return Err(format!("INT8 decoder cosine similarity too low: {cos}").into());
        }
    }

    {
        let tok = BpeTokenizer::load_from_file(bpe_path)?;
        if tok.vocab_size() != dec.config.vocab_size {
            return Err("Tokenizer vocabulary mismatch".into());
        }
        println!(
            "Loaded BpeTokenizer '{bpe_path}' (vocab_size={})",
            tok.vocab_size()
        );
        let prompt = "Tingkat pengangguran ";
        let t_fp = Instant::now();
        let fp_text = CachedDecoder::new(&dec).generate_cached(
            &tok,
            prompt,
            20,
            0.0,
            None,
            &mut SeededRng::seed_from_u64(7),
        )?;
        let fp_ms = t_fp.elapsed().as_secs_f64() * 1000.0;

        let t_q = Instant::now();
        let q_text = qdec.generate_quantized(
            &tok,
            prompt,
            20,
            0.0,
            None,
            &mut SeededRng::seed_from_u64(7),
        )?;
        let q_ms = t_q.elapsed().as_secs_f64() * 1000.0;

        println!(
            "20-token KV-cache generation: FP32={fp_ms:.2} ms | INT8(Send+Sync)={q_ms:.2} ms | same_greedy_output={}",
            fp_text == q_text
        );
    }

    println!("\n--- Projected Memory Footprint Across Allstats LLM Families (vocab=24k/32k) ---");
    for fam in [
        LlmFamily::Micro,
        LlmFamily::Tiny,
        LlmFamily::Small,
        LlmFamily::Base,
    ] {
        let cfg = fam.config(None);
        let params = estimate_decoder_params(&cfg);
        let fp32_mb = (params * 4) as f64 / (1024.0 * 1024.0);
        // token_emb stays FP32 (~emb), linear blocks + lm_head compress ~3.8x
        let emb_mb = (cfg.vocab_size * cfg.d_model * 4) as f64 / (1024.0 * 1024.0);
        let int8_mb = emb_mb + ((fp32_mb - emb_mb) / 3.8);
        println!(
            "  {:<6} | params={:>10} | FP32={:>7.1} MB | QuantizedDecoder INT8~={:>6.1} MB",
            fam.name(),
            params,
            fp32_mb,
            int8_mb
        );
    }

    Ok(())
}
