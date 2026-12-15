use allstats_ai::datasets::{load_jsonl, OntologyRecord};
use allstats_ai::embedding::{
    rrf_fuse, Bm25Index, ContextReranker, DenseRetriever, MetadataFilter,
};
use allstats_ai::tokenizer::BpeTokenizer;
use allstats_ai::transformer::TransformerEncoder;
use std::path::Path;
use std::time::Instant;

fn load_full_corpus() -> Vec<OntologyRecord> {
    let mut all = Vec::new();
    for path in [
        "data/processed/allstats_v0.1/train.jsonl",
        "data/processed/allstats_v0.1/validation.jsonl",
        "data/processed/allstats_v0.1/test.jsonl",
    ] {
        let p = Path::new(path);
        if p.exists() {
            all.extend(load_jsonl(p).expect("valid processed jsonl"));
        }
    }
    if all.is_empty() {
        eprintln!("Error: no processed corpus found under data/processed/allstats_v0.1/. Run build_corpus first.");
        std::process::exit(1);
    }
    all
}

fn run_query(
    query: &str,
    filter: Option<&MetadataFilter>,
    top_k: usize,
    bm25: &Bm25Index,
    dense_model: Option<(&TransformerEncoder, &BpeTokenizer)>,
) {
    let t0 = Instant::now();
    let sparse_hits = bm25.search(query, filter, 32);

    let candidates = if let Some((enc, tok)) = dense_model {
        let cand_ids: Vec<usize> = sparse_hits.iter().map(|h| h.doc_idx).collect();
        let dense_hits =
            DenseRetriever::score_candidates(enc, tok, query, &cand_ids, bm25.records())
                .unwrap_or_default();
        rrf_fuse(&[(&sparse_hits, 1.0), (&dense_hits, 0.7)], 60.0, 20)
    } else {
        sparse_hits
    };

    let reranked = ContextReranker.rerank(query, &candidates, bm25.records(), top_k);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("\nQuery: \"{query}\" (top-{top_k}, {elapsed_ms:.2} ms)");
    if reranked.is_empty() {
        println!("  (no matching documents)");
        return;
    }
    for (rank, hit) in reranked.iter().enumerate() {
        let code_str = hit.code.as_deref().unwrap_or("-");
        let unit_str = hit.unit.as_deref().unwrap_or("-");
        println!(
            "  #{}: [{}] score={:.4} | scheme={} | code={} | topic={} | unit={} | src={}",
            rank + 1,
            hit.document_id,
            hit.score,
            hit.scheme,
            code_str,
            hit.topic,
            unit_str,
            hit.source
        );
        println!("      {}", hit.text_preview);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut filter = MetadataFilter::default();
    let mut has_filter = false;
    let mut top_k = 5usize;
    let mut query_parts = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--scheme" if i + 1 < args.len() => {
                filter.scheme = Some(args[i + 1].clone());
                has_filter = true;
                i += 2;
            }
            "--topic" if i + 1 < args.len() => {
                filter.topic = Some(args[i + 1].clone());
                has_filter = true;
                i += 2;
            }
            "--code-prefix" if i + 1 < args.len() => {
                filter.code_prefix = Some(args[i + 1].clone());
                has_filter = true;
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().unwrap_or(5);
                i += 2;
            }
            other => {
                query_parts.push(other.to_string());
                i += 1;
            }
        }
    }

    let load_t0 = Instant::now();
    let records = load_full_corpus();
    let bm25 = Bm25Index::build(records);

    let enc_path = Path::new("checkpoints/allstats_embed_micro.json");
    let bpe_path = Path::new("checkpoints/bpe_v0.1.json");
    let dense_bundle = if enc_path.exists() && bpe_path.exists() {
        let (enc, _) = TransformerEncoder::load_checkpoint(enc_path).unwrap();
        let tok = BpeTokenizer::load_from_file(bpe_path).unwrap();
        Some((enc, tok))
    } else {
        None
    };

    let mode = if dense_bundle.is_some() {
        "Two-Stage Hybrid (BM25 + Dense Transformer + RRF + ContextReranker)"
    } else {
        "BM25 + ContextReranker (run train_embedding to enable dense reranking)"
    };
    println!(
        "Indexed {} official records (BM25 footprint={:.2} MB) in {:.2} ms | mode: {mode}",
        bm25.len(),
        (bm25.memory_bytes() as f64) / (1024.0 * 1024.0),
        load_t0.elapsed().as_secs_f64() * 1000.0
    );

    let dense_ref = dense_bundle.as_ref().map(|(e, t)| (e, t));
    let filter_opt = if has_filter { Some(&filter) } else { None };

    if !query_parts.is_empty() {
        let q = query_parts.join(" ");
        run_query(&q, filter_opt, top_k, &bm25, dense_ref);
    } else {
        for q in [
            "apa definisi tingkat pengangguran terbuka TPT",
            "klasifikasi pertanian jagung KBLI",
            "indeks harga konsumen inflasi rumah tangga",
            "angka kematian spesifik ASDR penduduk",
            "indeks pembangunan manusia IPM",
        ] {
            run_query(q, filter_opt, top_k, &bm25, dense_ref);
        }
    }
}
