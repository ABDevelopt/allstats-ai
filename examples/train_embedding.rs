use allstats_ai::autograd::no_grad;
use allstats_ai::datasets::{load_jsonl, OntologyRecord};
use allstats_ai::embedding::{
    encode_texts_with_encoder, estimate_encoder_params, evaluate_retrieval, infonce_filtered_loss,
    mask_batch, rrf_fuse, scacl_graded_loss, scacl_non_graded_loss, tokenize_padded, Bm25Index,
    ContextReranker, DenseRetriever, EmbeddingFamily, MlmModel, RetrievalMetrics,
};
use allstats_ai::nn::Module;
use allstats_ai::optim::{clip_grad_norm, AdamW, Optimizer};
use allstats_ai::tensor::SeededRng;
use allstats_ai::tokenizer::{BpeTokenizer, Tokenizer};
use allstats_ai::transformer::TransformerEncoder;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

struct ContrastiveTuple<'a> {
    query: String,
    pos: &'a str,
    grade2: &'a str,
    grade1: &'a str,
    grade0: &'a str,
    family_id: &'a str,
}

fn extract_query_phrase(rec: &OntologyRecord) -> String {
    if let Some(ref ind) = rec.indicator {
        if let Some(ref code) = rec.code {
            return format!("{ind} {code}");
        }
        return ind.clone();
    }
    if let Some(colon_pos) = rec.text.find(':') {
        let head = rec.text[..colon_pos].trim();
        let tail_words: Vec<&str> = rec.text[colon_pos + 1..]
            .split_whitespace()
            .take(5)
            .collect();
        if !head.is_empty() && !tail_words.is_empty() {
            return format!(
                "{} {}",
                tail_words.join(" "),
                rec.code.as_deref().unwrap_or("")
            );
        }
    }
    let words: Vec<&str> = rec.text.split_whitespace().take(6).collect();
    words.join(" ")
}

fn build_contrastive_tuples<'a>(
    records: &'a [OntologyRecord],
    limit: usize,
    rng: &mut SeededRng,
) -> Vec<ContrastiveTuple<'a>> {
    let mut by_scheme_topic: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
    let mut by_scheme: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, r) in records.iter().enumerate() {
        by_scheme_topic
            .entry((r.scheme.as_str(), r.topic.as_str()))
            .or_default()
            .push(i);
        by_scheme.entry(r.scheme.as_str()).or_default().push(i);
    }

    let mut tuples = Vec::new();
    let n = records.len();
    let step = (n / limit.max(1)).max(1);
    for (idx, rec) in records.iter().enumerate().step_by(step).take(limit) {
        let q = extract_query_phrase(rec);
        if q.split_whitespace().count() < 2 {
            continue;
        }
        let st_list = &by_scheme_topic[&(rec.scheme.as_str(), rec.topic.as_str())];
        let g2_idx = (0..6)
            .map(|_| st_list[rng.gen_range(st_list.len())])
            .find(|&j| j != idx && records[j].family_id != rec.family_id)
            .unwrap_or((idx + 1) % n);

        let s_list = &by_scheme[rec.scheme.as_str()];
        let g1_idx = (0..8)
            .map(|_| s_list[rng.gen_range(s_list.len())])
            .find(|&j| {
                j != idx && records[j].topic != rec.topic && records[j].family_id != rec.family_id
            })
            .unwrap_or((idx + 2) % n);

        let g0_idx = (0..10)
            .map(|_| rng.gen_range(n))
            .find(|&j| records[j].scheme != rec.scheme && records[j].family_id != rec.family_id)
            .unwrap_or((idx + 3) % n);

        tuples.push(ContrastiveTuple {
            query: q,
            pos: rec.text.as_str(),
            grade2: records[g2_idx].text.as_str(),
            grade1: records[g1_idx].text.as_str(),
            grade0: records[g0_idx].text.as_str(),
            family_id: rec.family_id.as_str(),
        });
    }
    tuples
}

fn eval_mlm_split(
    mlm: &MlmModel,
    seqs: &[Vec<usize>],
    vocab_size: usize,
    mask_id: usize,
    pad_id: usize,
    seed: u64,
) -> (f32, f32) {
    let mut eval_rng = SeededRng::seed_from_u64(seed);
    no_grad(|| {
        let (masked, targets) = mask_batch(seqs, vocab_size, mask_id, pad_id, 0.15, &mut eval_rng);
        let (loss, acc) = mlm.mlm_loss_and_acc(&masked, &targets, pad_id).unwrap();
        (loss.data().item().unwrap(), acc)
    })
}

fn train_contrastive_variant(
    mlm_ckpt_path: &str,
    variant: &str,
    tuples: &[ContrastiveTuple<'_>],
    tokenizer: &BpeTokenizer,
    steps: usize,
    batch_size: usize,
    seed: u64,
) -> TransformerEncoder {
    let (encoder, _) = TransformerEncoder::load_checkpoint(mlm_ckpt_path).unwrap();
    let params = encoder.parameters();
    let mut opt = AdamW::new(params.clone(), 0.012, 0.01);
    let mut rng = SeededRng::seed_from_u64(seed);
    let temp = 0.15_f32;

    let mut first_loss = 0.0_f32;
    let mut last_loss = 0.0_f32;

    for step in 0..steps {
        opt.zero_grad();
        let mut qs = Vec::with_capacity(batch_size);
        let mut ps = Vec::with_capacity(batch_size);
        let mut g2s = Vec::with_capacity(batch_size);
        let mut g1s = Vec::with_capacity(batch_size);
        let mut g0s = Vec::with_capacity(batch_size);
        let mut fams = Vec::with_capacity(batch_size);

        for _ in 0..batch_size {
            let t = &tuples[rng.gen_range(tuples.len())];
            qs.push(t.query.as_str());
            ps.push(t.pos);
            g2s.push(t.grade2);
            g1s.push(t.grade1);
            g0s.push(t.grade0);
            fams.push(t.family_id);
        }

        let q_emb = encode_texts_with_encoder(&encoder, tokenizer, &qs).unwrap();
        let p_emb = encode_texts_with_encoder(&encoder, tokenizer, &ps).unwrap();

        let loss = match variant {
            "v1_infonce" => infonce_filtered_loss(&q_emb, &p_emb, &fams, temp).unwrap(),
            "v2_scacl_non_graded" => {
                let h_emb = encode_texts_with_encoder(&encoder, tokenizer, &g2s).unwrap();
                scacl_non_graded_loss(&q_emb, &p_emb, &h_emb, &fams, temp).unwrap()
            }
            _ => {
                let d2_emb = encode_texts_with_encoder(&encoder, tokenizer, &g2s).unwrap();
                let d1_emb = encode_texts_with_encoder(&encoder, tokenizer, &g1s).unwrap();
                let d0_emb = encode_texts_with_encoder(&encoder, tokenizer, &g0s).unwrap();
                scacl_graded_loss(&q_emb, &p_emb, &d2_emb, &d1_emb, &d0_emb, &fams, temp, 0.35)
                    .unwrap()
            }
        };

        let val = loss.data().item().unwrap();
        if step == 0 {
            first_loss = val;
        }
        last_loss = val;
        loss.backward();
        clip_grad_norm(&params, 1.0);
        opt.step();
    }

    println!("  [{variant:19}] loss: {first_loss:.4} -> {last_loss:.4} (over {steps} steps)");
    encoder
}

fn print_metrics_row(name: &str, m: &RetrievalMetrics) {
    println!(
        "| {name:<26} | {:>7.2}% | {:>7.2}% | {:>8.2}% | {:>7.4} | {:>7.4} | {:>7.2} |",
        m.recall_at_1 * 100.0,
        m.recall_at_5 * 100.0,
        m.recall_at_10 * 100.0,
        m.mrr_at_10,
        m.ndcg_at_10,
        m.mean_latency_ms
    );
}

fn main() {
    let t0 = Instant::now();
    let seed = 42u64;
    let mut rng = SeededRng::seed_from_u64(seed);

    let train_recs =
        load_jsonl("data/processed/allstats_v0.1/train.jsonl").expect("run build_corpus first");
    let val_recs =
        load_jsonl("data/processed/allstats_v0.1/validation.jsonl").expect("load validation.jsonl");
    let test_recs = load_jsonl("data/processed/allstats_v0.1/test.jsonl").expect("load test.jsonl");

    let bpe_path = Path::new("checkpoints/bpe_v0.1.json");
    let tokenizer = if bpe_path.exists() {
        BpeTokenizer::load_from_file(bpe_path).unwrap()
    } else {
        let train_refs: Vec<&str> = train_recs.iter().map(|r| r.text.as_str()).collect();
        let tok = BpeTokenizer::train(&train_refs, 1024, 2);
        tok.save_to_file(bpe_path).unwrap();
        tok
    };

    let mut cfg = EmbeddingFamily::Micro.config(Some(tokenizer.vocab_size()));
    cfg.max_seq_len = 32; // compact context length for crisp Phase IV CPU training/eval
    let params_est = estimate_encoder_params(&cfg);
    println!(
        "=== Phase IV: Embedding Training & SCACL Evaluation (Micro params={params_est}, vocab={}) ===",
        cfg.vocab_size
    );

    // Part A: MLM Pre-training
    let mlm = MlmModel::new(cfg.clone(), &mut rng).unwrap();
    let mlm_train_texts: Vec<&str> = train_recs
        .iter()
        .step_by((train_recs.len() / 240).max(1))
        .take(240)
        .map(|r| r.text.as_str())
        .collect();
    let mlm_val_texts: Vec<&str> = val_recs.iter().take(24).map(|r| r.text.as_str()).collect();
    let mlm_train_seqs = tokenize_padded(&mlm_train_texts, &tokenizer, cfg.max_seq_len);
    let mlm_val_seqs = tokenize_padded(&mlm_val_texts, &tokenizer, cfg.max_seq_len);

    let pad_id = tokenizer.pad_id();
    let mask_id = tokenizer.unk_id();
    let (init_mlm_loss, init_mlm_acc) =
        eval_mlm_split(&mlm, &mlm_val_seqs, cfg.vocab_size, mask_id, pad_id, 101);
    println!(
        "\nPart A (MLM Pre-training): initial val_loss={init_mlm_loss:.4}, masked_acc={:.2}%",
        init_mlm_acc * 100.0
    );

    let mlm_params = mlm.parameters();
    let mut mlm_opt = AdamW::new(mlm_params.clone(), 0.02, 0.01);
    let mlm_steps = 40usize;
    let mlm_batch = 8usize;
    for _step in 0..mlm_steps {
        mlm_opt.zero_grad();
        let mut batch = Vec::with_capacity(mlm_batch);
        for _ in 0..mlm_batch {
            batch.push(mlm_train_seqs[rng.gen_range(mlm_train_seqs.len())].clone());
        }
        let (masked, targets) = mask_batch(&batch, cfg.vocab_size, mask_id, pad_id, 0.15, &mut rng);
        let (loss, _) = mlm.mlm_loss_and_acc(&masked, &targets, pad_id).unwrap();
        loss.backward();
        clip_grad_norm(&mlm_params, 1.0);
        mlm_opt.step();
    }
    let (final_mlm_loss, final_mlm_acc) =
        eval_mlm_split(&mlm, &mlm_val_seqs, cfg.vocab_size, mask_id, pad_id, 101);
    println!(
        "Part A (MLM Pre-training): final   val_loss={final_mlm_loss:.4}, masked_acc={:.2}%",
        final_mlm_acc * 100.0
    );
    assert!(final_mlm_loss < init_mlm_loss);

    let mlm_ckpt_path = "checkpoints/encoder_mlm.json";
    mlm.encoder
        .save_checkpoint(mlm_ckpt_path, mlm_steps, seed)
        .unwrap();

    // Part B: Contrastive & SCACL Ablation (v1 vs v2 vs v3)
    println!("\nPart B (Contrastive / SCACL Ablation from MLM checkpoint):");
    let tuples = build_contrastive_tuples(&train_recs, 500, &mut rng);
    let enc_v1 = train_contrastive_variant(
        mlm_ckpt_path,
        "v1_infonce",
        &tuples,
        &tokenizer,
        35,
        6,
        seed + 1,
    );
    let enc_v2 = train_contrastive_variant(
        mlm_ckpt_path,
        "v2_scacl_non_graded",
        &tuples,
        &tokenizer,
        35,
        6,
        seed + 2,
    );
    let enc_v3 = train_contrastive_variant(
        mlm_ckpt_path,
        "v3_scacl_graded",
        &tuples,
        &tokenizer,
        35,
        6,
        seed + 3,
    );

    let best_ckpt_path = "checkpoints/allstats_embed_micro.json";
    enc_v3
        .save_checkpoint(best_ckpt_path, 35, seed + 3)
        .unwrap();

    // Part C: Independent Held-Out Benchmark on test.jsonl
    let gallery_stride = (test_recs.len() / 160).max(1);
    let gallery: Vec<OntologyRecord> = test_recs
        .iter()
        .step_by(gallery_stride)
        .take(160)
        .cloned()
        .collect();
    let bm25 = Bm25Index::build(gallery.clone());
    let dense_v1 = DenseRetriever::build(&gallery, &enc_v1, &tokenizer, 16).unwrap();
    let dense_v2 = DenseRetriever::build(&gallery, &enc_v2, &tokenizer, 16).unwrap();
    let dense_v3 = DenseRetriever::build(&gallery, &enc_v3, &tokenizer, 16).unwrap();

    let mut eval_queries = Vec::new();
    for (idx, rec) in gallery.iter().enumerate().step_by(3).take(50) {
        let q = extract_query_phrase(rec);
        let mut grades = HashMap::new();
        for (j, cand) in gallery.iter().enumerate() {
            if j == idx {
                grades.insert(j, 3);
            } else if cand.scheme == rec.scheme && cand.topic == rec.topic {
                grades.insert(j, 2);
            } else if cand.scheme == rec.scheme {
                grades.insert(j, 1);
            }
        }
        eval_queries.push((q, idx, grades));
    }

    let m_bm25 = evaluate_retrieval(&eval_queries, |q| bm25.search(q, None, 10));
    let eval_dense = |dr: &DenseRetriever, enc: &TransformerEncoder| {
        evaluate_retrieval(&eval_queries, |q| {
            let qv = no_grad(|| {
                encode_texts_with_encoder(enc, &tokenizer, &[q])
                    .unwrap()
                    .data()
                    .data
            });
            dr.search_vec(&qv, &gallery, None, 10)
        })
    };
    let m_v1 = eval_dense(&dense_v1, &enc_v1);
    let m_v2 = eval_dense(&dense_v2, &enc_v2);
    let m_v3 = eval_dense(&dense_v3, &enc_v3);

    let m_hybrid = evaluate_retrieval(&eval_queries, |q| {
        let sparse = bm25.search(q, None, 25);
        let qv = no_grad(|| {
            encode_texts_with_encoder(&enc_v3, &tokenizer, &[q])
                .unwrap()
                .data()
                .data
        });
        let dense = dense_v3.search_vec(&qv, &gallery, None, 25);
        rrf_fuse(&[(&sparse, 1.0), (&dense, 0.7)], 60.0, 10)
    });

    let reranker = ContextReranker;
    let m_rerank = evaluate_retrieval(&eval_queries, |q| {
        let sparse = bm25.search(q, None, 25);
        let qv = no_grad(|| {
            encode_texts_with_encoder(&enc_v3, &tokenizer, &[q])
                .unwrap()
                .data()
                .data
        });
        let dense = dense_v3.search_vec(&qv, &gallery, None, 25);
        let fused = rrf_fuse(&[(&sparse, 1.0), (&dense, 0.7)], 60.0, 20);
        reranker
            .rerank(q, &fused, &gallery, 10)
            .into_iter()
            .map(|h| allstats_ai::embedding::RankedHit {
                doc_idx: h.doc_idx,
                score: h.score,
            })
            .collect()
    });

    println!(
        "\nPart C (Independent Held-Out Benchmark: {} queries over {} test.jsonl docs):",
        eval_queries.len(),
        gallery.len()
    );
    println!("| Method                     | Recall@1 | Recall@5 | Recall@10 |  MRR@10 | nDCG@10 |   ms/q  |");
    println!("|----------------------------|----------|----------|-----------|---------|---------|---------|");
    print_metrics_row("BM25", &m_bm25);
    print_metrics_row("Dense v1 (InfoNCE)", &m_v1);
    print_metrics_row("Dense v2 (SCACL non-grad)", &m_v2);
    print_metrics_row("Dense v3 (SCACL graded)", &m_v3);
    print_metrics_row("Hybrid RRF (BM25+Dense v3)", &m_hybrid);
    print_metrics_row("Hybrid + ContextReranker", &m_rerank);

    println!(
        "\nFootprint: BM25={} KB, DenseVec={} KB | Saved best encoder -> {best_ckpt_path}",
        bm25.memory_bytes() / 1024,
        dense_v3.memory_bytes() / 1024
    );
    println!(
        "Completed train_embedding in {:.2} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
