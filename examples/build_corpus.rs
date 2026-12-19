use allstats_ai::datasets::{load_jsonl, run_pipeline, PipelineConfig};
use allstats_ai::tokenizer::{Tokenizer, WordTokenizer, WORD_UNK_ID};
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let t0 = Instant::now();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_dir = PathBuf::from("data/processed/allstats_v0.1");
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--out" && i + 1 < args.len() {
            out_dir = PathBuf::from(&args[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }

    let candidate_dirs = [
        PathBuf::from("data/raw/bps_ontology"),
        PathBuf::from("data/raw/bps_webapi"),
        PathBuf::from("data/raw/bps_dynamic_verbalized"),
        PathBuf::from("data/raw/bps_synthetic_reasoning"),
        PathBuf::from("data/raw/wikipedia_id"),
        PathBuf::from("data/raw/scientific_papers_bps"),
        PathBuf::from("data/raw/simpus_stis"),
        PathBuf::from("data/raw/puebi_eyd_id"),
        PathBuf::from("data/raw/tutorial_books"),
    ];
    let mut raw_dirs = Vec::new();
    for dir in candidate_dirs {
        if dir.join("source_manifest.json").exists() && dir.join("records.jsonl").exists() {
            raw_dirs.push(dir);
        } else {
            eprintln!(
                "Warning: raw source {} not found (run acquisition scripts first).",
                dir.display()
            );
        }
    }
    if raw_dirs.is_empty() {
        eprintln!("Error: no acquired raw sources found under data/raw/.");
        std::process::exit(1);
    }

    let config = PipelineConfig::default();
    let report = run_pipeline(&raw_dirs, &out_dir, &config).expect("pipeline failed");

    println!("=== Phase II Corpus Pipeline Summary ===");
    println!(
        "Raw records       : {} -> Kept unique: {}",
        report.raw_records, report.kept_records
    );
    println!(
        "Rejected          : pii={}, quality={}, lang={}, license={}",
        report.rejected_pii,
        report.rejected_quality,
        report.rejected_language,
        report.rejected_license
    );
    println!(
        "Deduplicated      : exact={}, near_minhash={}",
        report.exact_dups_removed, report.near_dups_removed
    );
    println!(
        "Splits (families) : train={} ({}), val={} ({}), test={} ({})",
        report.train_records,
        report.train_families,
        report.val_records,
        report.val_families,
        report.test_records,
        report.test_families
    );
    println!(
        "Word counts       : total={}, unique={}",
        report.total_words, report.unique_words
    );
    println!("By scheme         : {:?}", report.by_scheme);
    println!("By license        : {:?}", report.by_license);

    // Fit WordTokenizer strictly on train.jsonl (zero test leakage)
    let train_recs = load_jsonl(out_dir.join("train.jsonl")).expect("load train.jsonl");
    let val_recs = load_jsonl(out_dir.join("validation.jsonl")).expect("load validation.jsonl");
    let test_recs = load_jsonl(out_dir.join("test.jsonl")).expect("load test.jsonl");

    let train_texts: Vec<&str> = train_recs.iter().map(|r| r.text.as_str()).collect();
    let mut tok = WordTokenizer::new();
    tok.fit(&train_texts);

    let count_tokens = |recs: &[allstats_ai::datasets::OntologyRecord]| -> (usize, usize) {
        let mut total = 0usize;
        let mut unk = 0usize;
        for r in recs {
            let ids = tok.encode(&r.text);
            total += ids.len();
            unk += ids.iter().filter(|&&id| id == WORD_UNK_ID).count();
        }
        (total, unk)
    };

    let (train_toks, _) = count_tokens(&train_recs);
    let (val_toks, val_unk) = count_tokens(&val_recs);
    let (test_toks, test_unk) = count_tokens(&test_recs);

    let val_oov = (val_unk as f64) * 100.0 / (val_toks.max(1) as f64);
    let test_oov = (test_unk as f64) * 100.0 / (test_toks.max(1) as f64);

    println!("\n=== Tokenization Stats (fit strictly on train split) ===");
    println!("Train WordTokenizer vocab : {}", tok.vocab_size());
    println!(
        "Tokens                    : train={}, val={} (OOV {:.2}%), test={} (OOV {:.2}%)",
        train_toks, val_toks, val_oov, test_toks, test_oov
    );
    println!(
        "Total tokens across corpus: {}",
        train_toks + val_toks + test_toks
    );
    println!("Outputs written to        : {}", out_dir.display());
    println!(
        "Completed build_corpus in {:.2} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
