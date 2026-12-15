//! Phase VII & VIII Evaluation, Quantization, and KV-Cache Benchmark Runner.
//!
//! Runs AllstatsBench across the 10 capability categories against the local
//! corpus + checkpoints, then benchmarks INT8 post-training quantization and
//! incremental KV-cache decoding speedups.

use allstats_ai::autograd::{no_grad, Var};
use allstats_ai::datasets::{load_jsonl, OntologyRecord};
use allstats_ai::embedding::Bm25Index;
use allstats_ai::eval::run_allstats_bench;
use allstats_ai::inference::{quantization_error, CachedDecoder, KvCache, QuantizedLinear};
use allstats_ai::tensor::{SeededRng, Tensor};
use allstats_ai::tokenizer::{BpeTokenizer, Tokenizer};
use allstats_ai::transformer::{TransformerDecoder, TransformerEncoder};
use std::fs;
use std::path::Path;
use std::time::Instant;

fn load_split(path: &str, out: &mut Vec<OntologyRecord>) -> Vec<OntologyRecord> {
    if !Path::new(path).exists() {
        return Vec::new();
    }
    match load_jsonl(path) {
        Ok(recs) => {
            out.extend(recs.iter().cloned());
            recs
        }
        Err(e) => {
            eprintln!("Warning: gagal memuat {path}: {e}");
            Vec::new()
        }
    }
}

fn first_existing<'a>(candidates: &[&'a str]) -> Option<&'a str> {
    candidates.iter().copied().find(|p| Path::new(p).exists())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Allstats AI Phase VII-VIII Benchmark Suite ===");

    let t_load = Instant::now();
    let mut all_records = Vec::new();
    let train_recs = load_split("data/processed/allstats_v0.1/train.jsonl", &mut all_records);
    let val_recs = load_split(
        "data/processed/allstats_v0.1/validation.jsonl",
        &mut all_records,
    );
    let test_recs = load_split("data/processed/allstats_v0.1/test.jsonl", &mut all_records);

    if all_records.is_empty() {
        return Err("Corpus data/processed/allstats_v0.1/*.jsonl tidak ditemukan.".into());
    }

    println!(
        "Corpus loaded in {:.1} ms | train={} val={} test={} total={}",
        t_load.elapsed().as_secs_f64() * 1000.0,
        train_recs.len(),
        val_recs.len(),
        test_recs.len(),
        all_records.len()
    );

    let t_bm25 = Instant::now();
    let bm25 = Bm25Index::build(all_records);
    println!(
        "BM25 index built in {:.1} ms ({} docs)",
        t_bm25.elapsed().as_secs_f64() * 1000.0,
        bm25.len()
    );

    let tokenizer = if Path::new("checkpoints/bpe_v0.1.json").exists() {
        Some(BpeTokenizer::load_from_file("checkpoints/bpe_v0.1.json")?)
    } else {
        None
    };

    let encoder_path = first_existing(&[
        "checkpoints/allstats_embed_micro.json",
        "checkpoints/encoder_mlm.json",
    ]);
    let encoder = if let Some(path) = encoder_path {
        let (enc, _) = TransformerEncoder::load_checkpoint(path)?;
        println!("Loaded dense encoder from {path}");
        Some(enc)
    } else {
        None
    };

    let decoder_path = first_existing(&[
        "checkpoints/mini_gpt_dpo.json",
        "checkpoints/mini_gpt_sft.json",
        "checkpoints/mini_gpt.json",
    ]);
    let decoder = if let Some(path) = decoder_path {
        let (dec, _) = TransformerDecoder::load_checkpoint(path)?;
        println!("Loaded causal decoder from {path}");
        Some(dec)
    } else {
        None
    };

    let dense_ref = match (&encoder, &tokenizer) {
        (Some(enc), Some(tok)) => Some((enc, tok)),
        _ => None,
    };

    println!("\n--- Running AllstatsBench (10 Categories) ---");
    let report = run_allstats_bench(&bm25, dense_ref, &test_recs);
    println!("{}", report.to_markdown());

    fs::create_dir_all("checkpoints")?;
    let report_path = "checkpoints/allstats_bench_report.json";
    fs::write(report_path, report.to_json().to_string_pretty())?;
    println!("Saved AllstatsBench JSON report to {report_path}");

    if let Some(dec) = &decoder {
        println!("\n--- Phase VIII: INT8 Quantization Benchmark ---");
        no_grad(|| -> Result<(), Box<dyn std::error::Error>> {
            let mut linear_layers = Vec::new();
            for block in &dec.blocks {
                linear_layers.push(&block.attn.wq);
                linear_layers.push(&block.attn.wk);
                linear_layers.push(&block.attn.wv);
                linear_layers.push(&block.attn.wo);
                linear_layers.push(&block.ffn.w_gate);
                linear_layers.push(&block.ffn.w_up);
                linear_layers.push(&block.ffn.w_down);
            }
            linear_layers.push(&dec.lm_head);

            let mut total_f32_bytes = 0usize;
            let mut total_int8_bytes = 0usize;
            for layer in &linear_layers {
                let ql = QuantizedLinear::from_linear(layer)?;
                total_f32_bytes += ql.weight.f32_byte_size();
                total_int8_bytes += ql.weight.byte_size();
            }
            let ratio = total_f32_bytes as f64 / total_int8_bytes.max(1) as f64;

            let q_lm = QuantizedLinear::from_linear(&dec.lm_head)?;
            let mut rng = SeededRng::seed_from_u64(123);
            let hidden = Tensor::randn(vec![4, dec.config.d_model], 0.0, 0.5, &mut rng);
            let orig_out = dec.lm_head.forward(&Var::constant(hidden.clone()))?.data();
            let quant_out = q_lm.forward_2d(&hidden)?;
            let (mse, max_abs, cos_sim) = quantization_error(&orig_out, &quant_out);

            println!(
                "Linear layers quantized: {} | FP32={} B | INT8={} B | compression={:.2}x",
                linear_layers.len(),
                total_f32_bytes,
                total_int8_bytes,
                ratio
            );
            println!(
                "LM head INT8 error vs FP32: MSE={mse:.6e} | max_abs={max_abs:.6e} | cos_sim={cos_sim:.6}"
            );
            Ok(())
        })?;

        if let Some(tok) = &tokenizer {
            println!("\n--- Phase VIII: KV-Cache vs Full-Recompute Benchmark ---");
            no_grad(|| -> Result<(), Box<dyn std::error::Error>> {
                let prompt = "Tingkat pengangguran ";
                let prompt_ids = tok.encode(prompt);
                let cached = CachedDecoder::new(dec);

                // Parity check on exact last-token logits
                let full_logits = dec
                    .forward_logits(std::slice::from_ref(&prompt_ids))?
                    .data();
                let mut cache = KvCache::for_decoder(dec);
                let step_logits = cached.forward_step(&prompt_ids, &mut cache)?;
                let vocab = dec.config.vocab_size;
                let last_offset = (prompt_ids.len() - 1) * vocab;
                let full_slice = &full_logits.data.as_slice()[last_offset..last_offset + vocab];
                let step_slice = &step_logits.data.as_slice()[last_offset..last_offset + vocab];
                let mut parity_max_diff = 0.0f32;
                for (a, b) in full_slice.iter().zip(step_slice.iter()) {
                    let diff = (a - b).abs();
                    if diff > parity_max_diff {
                        parity_max_diff = diff;
                    }
                }

                let gen_tokens = 20usize;
                let t0 = Instant::now();
                let naive_out = dec.generate(
                    tok,
                    prompt,
                    gen_tokens,
                    0.0,
                    None,
                    &mut SeededRng::seed_from_u64(7),
                )?;
                let naive_ms = t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                let cached_out = cached.generate_cached(
                    tok,
                    prompt,
                    gen_tokens,
                    0.0,
                    None,
                    &mut SeededRng::seed_from_u64(7),
                )?;
                let cached_ms = t1.elapsed().as_secs_f64() * 1000.0;
                let speedup = naive_ms / cached_ms.max(0.001);

                println!(
                    "KV-cache logit parity max_diff={parity_max_diff:.3e} | exact_text_match={}",
                    naive_out == cached_out
                );
                println!(
                    "Generation ({gen_tokens} tokens): naive={naive_ms:.2} ms | kv_cache={cached_ms:.2} ms | speedup={speedup:.2}x"
                );
                Ok(())
            })?;
        }
    }

    Ok(())
}
