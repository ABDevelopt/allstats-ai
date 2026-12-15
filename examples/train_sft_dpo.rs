use allstats_ai::autograd::no_grad;
use allstats_ai::datasets::load_jsonl;
use allstats_ai::llm::{
    build_sft_examples, default_statistical_preferences, dpo_loss, encode_sft_example,
    estimate_compute_budget, format_chat_messages, sequence_log_prob, ChatMessage, ChatRole,
    LlmFamily,
};
use allstats_ai::nn::Module;
use allstats_ai::optim::{clip_grad_norm, AdamW, Optimizer};
use allstats_ai::tensor::SeededRng;
use allstats_ai::tokenizer::{BpeTokenizer, Tokenizer};
use allstats_ai::transformer::TransformerDecoder;
use std::path::Path;
use std::time::Instant;

struct EncodedPrefPair {
    chosen_in: Vec<usize>,
    chosen_tg: Vec<usize>,
    rejected_in: Vec<usize>,
    rejected_tg: Vec<usize>,
}

fn encode_pref_pair(
    prompt: &str,
    chosen: &str,
    rejected: &str,
    tok: &BpeTokenizer,
    max_seq_len: usize,
) -> EncodedPrefPair {
    let c_msgs = vec![
        ChatMessage::new(ChatRole::User, prompt),
        ChatMessage::new(ChatRole::Assistant, chosen),
    ];
    let r_msgs = vec![
        ChatMessage::new(ChatRole::User, prompt),
        ChatMessage::new(ChatRole::Assistant, rejected),
    ];
    let (chosen_in, chosen_tg) =
        encode_sft_example(&c_msgs, tok, max_seq_len).expect("valid chosen preference");
    let (rejected_in, rejected_tg) =
        encode_sft_example(&r_msgs, tok, max_seq_len).expect("valid rejected preference");
    EncodedPrefPair {
        chosen_in,
        chosen_tg,
        rejected_in,
        rejected_tg,
    }
}

fn eval_sft_mean(
    model: &TransformerDecoder,
    encoded: &[(Vec<usize>, Vec<usize>)],
    pad_id: usize,
) -> f32 {
    no_grad(|| {
        let mut total = 0.0_f32;
        for (inp, tgt) in encoded {
            let loss = model
                .loss(
                    std::slice::from_ref(inp),
                    std::slice::from_ref(tgt),
                    Some(pad_id),
                )
                .unwrap()
                .data()
                .item()
                .unwrap();
            total += loss;
        }
        total / (encoded.len().max(1) as f32)
    })
}

fn main() {
    let t0 = Instant::now();
    let seed = 42u64;
    let mut rng = SeededRng::seed_from_u64(seed);

    println!("=== Phase V: LLM Family Scaling & Compute Budget (20:1 tokens/param) ===");
    println!("| Family | Actual Params | Tokens (20:1) | Ref 5k tok/s (h) | Local 5.5k tok/s (h) | Ref Cost (Rp5k/h) |");
    println!("|--------|---------------|---------------|------------------|----------------------|-------------------|");
    for fam in [
        LlmFamily::Micro,
        LlmFamily::Tiny,
        LlmFamily::Small,
        LlmFamily::Base,
        LlmFamily::Large,
    ] {
        let ref_est = estimate_compute_budget(fam, None, 20.0, 5_000.0, 5_000.0);
        let loc_est = estimate_compute_budget(fam, None, 20.0, 5_535.0, 5_000.0);
        println!(
            "| {:<6} | {:>13} | {:>11.2} M | {:>16.2} | {:>20.2} | Rp {:>14.0} |",
            ref_est.family_name,
            ref_est.params,
            ref_est.training_tokens / 1e6,
            ref_est.gpu_hours,
            loc_est.gpu_hours,
            ref_est.cost_idr
        );
    }

    let bpe_path = Path::new("checkpoints/bpe_v0.1.json");
    let train_recs =
        load_jsonl("data/processed/allstats_v0.1/train.jsonl").expect("run build_corpus first");
    let tokenizer = if bpe_path.exists() {
        BpeTokenizer::load_from_file(bpe_path).unwrap()
    } else {
        let refs: Vec<&str> = train_recs.iter().map(|r| r.text.as_str()).collect();
        let tok = BpeTokenizer::train(&refs, 1024, 2);
        tok.save_to_file(bpe_path).unwrap();
        tok
    };
    let pad_id = tokenizer.pad_id();

    let mini_gpt_path = Path::new("checkpoints/mini_gpt.json");
    let sft_model = if mini_gpt_path.exists() {
        let (m, ckpt) = TransformerDecoder::load_checkpoint(mini_gpt_path).unwrap();
        println!(
            "\nLoaded base pre-trained checkpoint {} (step {})",
            mini_gpt_path.display(),
            ckpt.step
        );
        m
    } else {
        let cfg = LlmFamily::Micro.config(Some(tokenizer.vocab_size()));
        TransformerDecoder::new(cfg, &mut rng).unwrap()
    };

    let max_seq = sft_model.config.max_seq_len;
    let convs = build_sft_examples(&train_recs, 80);
    let encoded_sft: Vec<(Vec<usize>, Vec<usize>)> = convs
        .iter()
        .filter_map(|c| encode_sft_example(c, &tokenizer, max_seq))
        .collect();
    let sample_format_preview = format_chat_messages(&convs[0]);
    assert!(sample_format_preview.contains("<|assistant|>"));

    let init_sft_loss = eval_sft_mean(&sft_model, &encoded_sft[..8.min(encoded_sft.len())], pad_id);
    println!(
        "\n=== Phase VI-A: Supervised Fine-Tuning (examples={}, assistant-only masking) ===",
        encoded_sft.len()
    );
    println!("  Initial SFT eval loss: {init_sft_loss:.4}");

    let sft_params = sft_model.parameters();
    let mut sft_opt = AdamW::new(sft_params.clone(), 0.015, 0.01);
    let sft_steps = 30usize;
    for step in 0..sft_steps {
        sft_opt.zero_grad();
        let (inp, tgt) = &encoded_sft[rng.gen_range(encoded_sft.len())];
        let loss = sft_model
            .loss(
                std::slice::from_ref(inp),
                std::slice::from_ref(tgt),
                Some(pad_id),
            )
            .unwrap();
        let val = loss.data().item().unwrap();
        loss.backward();
        clip_grad_norm(&sft_params, 1.0);
        sft_opt.step();
        if step == 0 || step == sft_steps - 1 {
            println!("  SFT step {step:2}: batch_loss={val:.4}");
        }
    }

    let final_sft_loss =
        eval_sft_mean(&sft_model, &encoded_sft[..8.min(encoded_sft.len())], pad_id);
    println!("  Final   SFT eval loss: {final_sft_loss:.4}");
    assert!(
        final_sft_loss < init_sft_loss,
        "SFT eval loss failed to drop: {init_sft_loss} -> {final_sft_loss}"
    );

    let sft_ckpt_path = "checkpoints/mini_gpt_sft.json";
    sft_model
        .save_checkpoint(sft_ckpt_path, sft_steps, seed)
        .unwrap();

    // Phase VI-B: DPO Preference Training starting from frozen SFT reference
    let prefs = default_statistical_preferences();
    let encoded_prefs: Vec<EncodedPrefPair> = prefs
        .iter()
        .map(|p| encode_pref_pair(&p.prompt, &p.chosen, &p.rejected, &tokenizer, max_seq))
        .collect();

    let (dpo_policy, _) = TransformerDecoder::load_checkpoint(sft_ckpt_path).unwrap();
    let ref_logps: Vec<(f32, f32)> = no_grad(|| {
        encoded_prefs
            .iter()
            .map(|ep| {
                let lc = sft_model
                    .forward_logits(std::slice::from_ref(&ep.chosen_in))
                    .unwrap()
                    .reshape(vec![ep.chosen_in.len(), sft_model.config.vocab_size])
                    .unwrap();
                let lr = sft_model
                    .forward_logits(std::slice::from_ref(&ep.rejected_in))
                    .unwrap()
                    .reshape(vec![ep.rejected_in.len(), sft_model.config.vocab_size])
                    .unwrap();
                let lp_c = sequence_log_prob(&lc, &ep.chosen_tg, pad_id)
                    .unwrap()
                    .data()
                    .item()
                    .unwrap();
                let lp_r = sequence_log_prob(&lr, &ep.rejected_tg, pad_id)
                    .unwrap()
                    .data()
                    .item()
                    .unwrap();
                (lp_c, lp_r)
            })
            .collect()
    });

    println!(
        "\n=== Phase VI-B: DPO Preference Training (pairs={}, beta=0.15) ===",
        encoded_prefs.len()
    );
    let dpo_params = dpo_policy.parameters();
    let mut dpo_opt = AdamW::new(dpo_params.clone(), 0.008, 0.0);
    let dpo_steps = 24usize;
    let beta = 0.15_f32;

    let mut first_dpo_loss = 0.0_f32;
    let mut last_dpo_loss = 0.0_f32;
    let mut last_margin = 0.0_f32;

    for step in 0..dpo_steps {
        let idx = step % encoded_prefs.len();
        let ep = &encoded_prefs[idx];
        let (ref_c, ref_r) = ref_logps[idx];

        dpo_opt.zero_grad();
        let v = dpo_policy.config.vocab_size;
        let lc = dpo_policy
            .forward_logits(std::slice::from_ref(&ep.chosen_in))
            .unwrap()
            .reshape(vec![ep.chosen_in.len(), v])
            .unwrap();
        let lr = dpo_policy
            .forward_logits(std::slice::from_ref(&ep.rejected_in))
            .unwrap()
            .reshape(vec![ep.rejected_in.len(), v])
            .unwrap();
        let lp_c = sequence_log_prob(&lc, &ep.chosen_tg, pad_id).unwrap();
        let lp_r = sequence_log_prob(&lr, &ep.rejected_tg, pad_id).unwrap();
        let (loss, margin) = dpo_loss(&lp_c, &lp_r, ref_c, ref_r, beta).unwrap();
        let l_val = loss.data().item().unwrap();
        if step < encoded_prefs.len() {
            first_dpo_loss += l_val / (encoded_prefs.len() as f32);
        }
        if step >= dpo_steps - encoded_prefs.len() {
            last_dpo_loss += l_val / (encoded_prefs.len() as f32);
            last_margin += margin / (encoded_prefs.len() as f32);
        }
        loss.backward();
        clip_grad_norm(&dpo_params, 1.0);
        dpo_opt.step();
    }

    println!(
        "  DPO mean loss: {first_dpo_loss:.4} -> {last_dpo_loss:.4} | final mean reward margin: {last_margin:+.4}"
    );
    assert!(last_dpo_loss < first_dpo_loss);
    assert!(last_margin > 0.0);

    let dpo_ckpt_path = "checkpoints/mini_gpt_dpo.json";
    dpo_policy
        .save_checkpoint(dpo_ckpt_path, sft_steps + dpo_steps, seed)
        .unwrap();
    println!(
        "Saved SFT -> {sft_ckpt_path} | DPO -> {dpo_ckpt_path} in {:.2} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
