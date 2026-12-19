//! Allstats AI — Core Pure Rust Engine (Sprint 01).

pub use allstats_autograd as autograd;
pub use allstats_datasets as datasets;
pub use allstats_embedding as embedding;
pub use allstats_eval as eval;
pub use allstats_inference as inference;
pub use allstats_llm as llm;
pub use allstats_nn as nn;
pub use allstats_optim as optim;
pub use allstats_tensor as tensor;
pub use allstats_tokenizer as tokenizer;
pub use allstats_transformer as transformer;

/// The same corpus selection applies to search, chat, HTTP and benchmarks.
pub struct Corpus {
    pub directory: std::path::PathBuf,
    pub records: Vec<datasets::OntologyRecord>,
    pub test: Vec<datasets::OntologyRecord>,
}

impl Corpus {
    pub fn load() -> Result<Self, String> {
        use std::path::PathBuf;
        let mut args = std::env::args().skip(1);
        let explicit = if args.any(|s| s == "--corpus-dir") {
            Some(PathBuf::from(
                args.next().ok_or("Missing --corpus-dir value")?,
            ))
        } else {
            std::env::var_os("ALLSTATS_CORPUS_DIR").map(PathBuf::from)
        };
        let directory = explicit
            .or_else(|| {
                (1..=4)
                    .rev()
                    .map(|v| PathBuf::from(format!("data/processed/allstats_v0.{v}")))
                    .find(|p| p.join("train.jsonl").is_file())
            })
            .ok_or("No corpus found. Supply --corpus-dir DIR.")?;
        let mut records = datasets::load_jsonl(directory.join("train.jsonl"))?;
        records.extend(datasets::load_jsonl(directory.join("validation.jsonl"))?);
        let test_path = directory.join("test.jsonl");
        let test = if test_path.is_file() {
            datasets::load_jsonl(test_path)?
        } else {
            Vec::new()
        };
        records.extend_from_slice(&test);
        if records.is_empty() {
            return Err("Empty corpus".into());
        }
        eprintln!(
            "Corpus {} ({} docs, {} test)",
            directory.display(),
            records.len(),
            test.len()
        );
        Ok(Self {
            directory,
            records,
            test,
        })
    }
}
