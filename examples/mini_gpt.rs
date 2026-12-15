use allstats_ai::autograd::no_grad;
use allstats_ai::datasets::load_jsonl;
use allstats_ai::nn::Module;
use allstats_ai::optim::{clip_grad_norm, AdamW, Optimizer, WarmupCosineScheduler};
use allstats_ai::tensor::SeededRng;
use allstats_ai::tokenizer::{BpeTokenizer, Tokenizer};
use allstats_ai::transformer::{TransformerConfig, TransformerDecoder};
use std::path::Path;
use std::time::Instant;

fn make_token_stream(texts: &[&str], tokenizer: &BpeTokenizer) -> Vec<usize> {
    let mut stream = Vec::new();
    for &t in texts {
        let mut ids = tokenizer.encode_with_special(t, false, true);
        stream.append(&mut ids);
    }
    stream
}

fn sample_batch(
    stream: &[usize],
    batch_size: usize,
    seq_len: usize,
    rng: &mut SeededRng,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let max_start = stream.len() - seq_len - 1;
    let mut inputs = Vec::with_capacity(batch_size);
    let mut targets = Vec::with_capacity(batch_size);
    for _ in 0..batch_size {
        let s = rng.gen_range(max_start);
        inputs.push(stream[s..s + seq_len].to_vec());
        targets.push(stream[s + 1..s + 1 + seq_len].to_vec());
    }
    (inputs, targets)
}

fn eval_stream_loss(
    model: &TransformerDecoder,
    stream: &[usize],
    seq_len: usize,
    eval_batches: usize,
) -> f32 {
    no_grad(|| {
        let mut total = 0.0_f32;
        let stride = (stream.len() - seq_len - 1) / eval_batches.max(1);
        for i in 0..eval_batches {
            let s = (i * stride).min(stream.len() - seq_len - 1);
            let inp = vec![stream[s..s + seq_len].to_vec()];
            let tgt = vec![stream[s + 1..s + 1 + seq_len].to_vec()];
            total += model.loss(&inp, &tgt, None).unwrap().data().item().unwrap();
        }
        total / (eval_batches as f32)
    })
}

fn main() {
    let t0 = Instant::now();
    let seed = 42u64;
    let mut rng = SeededRng::seed_from_u64(seed);

    let train_path = Path::new("data/processed/allstats_v0.1/train.jsonl");
    let val_path = Path::new("data/processed/allstats_v0.1/validation.jsonl");
    let test_path = Path::new("data/processed/allstats_v0.1/test.jsonl");

    let (train_strings, val_strings, test_strings): (Vec<String>, Vec<String>, Vec<String>) =
        if train_path.exists() && val_path.exists() && test_path.exists() {
            let tr = load_jsonl(train_path)
                .unwrap()
                .into_iter()
                .map(|r| r.text)
                .collect();
            let va = load_jsonl(val_path)
                .unwrap()
                .into_iter()
                .map(|r| r.text)
                .collect();
            let te = load_jsonl(test_path)
                .unwrap()
                .into_iter()
                .map(|r| r.text)
                .collect();
            (tr, va, te)
        } else {
            let fallback = vec![
                "Tingkat pengangguran terbuka mengukur persentase angkatan kerja yang tidak bekerja.".to_string(),
                "Indeks harga konsumen mengukur perubahan harga barang dan jasa rumah tangga.".to_string(),
            ];
            (fallback.clone(), fallback.clone(), fallback)
        };

    let train_refs: Vec<&str> = train_strings.iter().map(String::as_str).collect();
    let val_refs: Vec<&str> = val_strings.iter().map(String::as_str).collect();
    let test_refs: Vec<&str> = test_strings.iter().map(String::as_str).collect();

    println!("=== Step 1: Training Statistical-Aware Byte-Level BPE ===");
    let bpe_t0 = Instant::now();
    let tokenizer = BpeTokenizer::train(&train_refs, 1024, 2);
    tokenizer.save_to_file("checkpoints/bpe_v0.1.json").unwrap();
    let test_stats = tokenizer.evaluate(&test_refs);
    println!(
        "BPE vocab={} (merges={}) trained in {:.2} ms",
        tokenizer.vocab_size(),
        tokenizer.num_merges(),
        bpe_t0.elapsed().as_secs_f64() * 1000.0
    );
    println!(
        "Test split BPE stats: bytes={}, tokens={}, unk={}, fertility={:.3}, compression={:.3}x",
        test_stats.total_bytes,
        test_stats.total_tokens,
        test_stats.unk_count,
        test_stats.fertility,
        test_stats.compression_ratio
    );
    assert_eq!(test_stats.unk_count, 0);

    let probe_sentence =
        "Tingkat Pengangguran Terbuka (TPT) 2025-08 sebesar 4,85% — Kalimantan Timur.";
    assert_eq!(
        tokenizer.decode(&tokenizer.encode(probe_sentence)),
        probe_sentence
    );

    // Prepare token streams (cap train stream slice to keep CPU throughput crisp while spanning all themes)
    let train_stream = make_token_stream(&train_refs[..train_refs.len().min(2000)], &tokenizer);
    let val_stream = make_token_stream(&val_refs[..val_refs.len().min(300)], &tokenizer);

    let cfg = TransformerConfig {
        vocab_size: tokenizer.vocab_size(),
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        ffn_dim: 128,
        max_seq_len: 64,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
    };
    let model = TransformerDecoder::new(cfg, &mut rng).unwrap();
    let param_count: usize = model.parameters().iter().map(|p| p.numel()).sum();
    let expected_init = (tokenizer.vocab_size() as f32).ln();
    println!(
        "\n=== Step 2: Tiny TransformerDecoder (params={}, ln(V)={expected_init:.4}) ===",
        param_count
    );

    let seq_len = 48usize;
    let batch_size = 4usize;
    let total_steps = 100usize;
    let save_step = 80usize;

    let init_train_loss = eval_stream_loss(&model, &train_stream, seq_len, 6);
    let init_val_loss = eval_stream_loss(&model, &val_stream, seq_len, 6);
    println!("Initial loss: train={init_train_loss:.4}, val={init_val_loss:.4}");

    let scheduler = WarmupCosineScheduler::new(0.015, 0.002, 12, total_steps);
    let params = model.parameters();
    let mut opt = AdamW::new(params.clone(), scheduler.lr_at(0), 0.01);

    let train_t0 = Instant::now();
    let mut total_tokens = 0usize;

    for step in 0..save_step {
        opt.set_lr(scheduler.lr_at(step));
        opt.zero_grad();
        let (inp, tgt) = sample_batch(&train_stream, batch_size, seq_len, &mut rng);
        total_tokens += batch_size * seq_len;
        let loss = model.loss(&inp, &tgt, None).unwrap();
        let step_loss = loss.data().item().unwrap();
        loss.backward();
        clip_grad_norm(&params, 1.0);
        opt.step();

        if step % 20 == 0 || step == save_step - 1 {
            println!(
                "  step {step:3}: lr={:.4} batch_loss={step_loss:.4}",
                opt.lr()
            );
        }
    }

    let ckpt_path = "checkpoints/mini_gpt.json";
    model.save_checkpoint(ckpt_path, save_step, seed).unwrap();
    let (resumed, ckpt) = TransformerDecoder::load_checkpoint(ckpt_path).unwrap();
    assert_eq!(ckpt.step, save_step);

    // Verify exact logit parity on a validation slice before resuming
    let probe_inp = vec![val_stream[..seq_len].to_vec()];
    let orig_logits = no_grad(|| model.forward_logits(&probe_inp).unwrap().data());
    let res_logits = no_grad(|| resumed.forward_logits(&probe_inp).unwrap().data());
    let reload_diff = orig_logits
        .data
        .iter()
        .zip(res_logits.data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("Checkpoint reload at step {save_step}: max logit diff = {reload_diff:.2e}");
    assert!(reload_diff < 1e-6);

    // Resume training from step 80 -> 100
    let res_params = resumed.parameters();
    let mut opt_res = AdamW::new(res_params.clone(), scheduler.lr_at(save_step), 0.01);
    for step in save_step..total_steps {
        opt_res.set_lr(scheduler.lr_at(step));
        opt_res.zero_grad();
        let (inp, tgt) = sample_batch(&train_stream, batch_size, seq_len, &mut rng);
        total_tokens += batch_size * seq_len;
        let loss = resumed.loss(&inp, &tgt, None).unwrap();
        let step_loss = loss.data().item().unwrap();
        loss.backward();
        clip_grad_norm(&res_params, 1.0);
        opt_res.step();

        if step == total_steps - 1 {
            println!(
                "  step {step:3} (resumed): lr={:.4} batch_loss={step_loss:.4}",
                opt_res.lr()
            );
        }
    }

    let train_secs = train_t0.elapsed().as_secs_f64();
    let final_train_loss = eval_stream_loss(&resumed, &train_stream, seq_len, 6);
    let final_val_loss = eval_stream_loss(&resumed, &val_stream, seq_len, 6);
    println!("Final loss: train={final_train_loss:.4}, val={final_val_loss:.4}");
    assert!(final_train_loss < init_train_loss * 0.85);
    assert!(final_val_loss < init_val_loss * 0.85);

    let mut gen_rng = SeededRng::seed_from_u64(2026);
    println!("\n=== Step 3: Autoregressive Generation ===");
    for prompt in ["Tingkat pengangguran ", "KBLI 2025 ", "Inflasi "] {
        let out = resumed
            .generate(&tokenizer, prompt, 24, 0.8, Some(16), &mut gen_rng)
            .unwrap();
        println!("Prompt \"{prompt}\" -> {out}");
    }

    let steps_per_sec = (total_steps as f64) / train_secs;
    let tokens_per_sec = (total_tokens as f64) / train_secs;
    println!(
        "\nBenchmark: {total_steps} steps, {total_tokens} tokens in {:.2} ms ({steps_per_sec:.2} steps/s, {tokens_per_sec:.0} tokens/s)",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
