use crate::clean::{clean_text, normalize_for_hash};
use crate::dedup::{DedupOutcome, Deduplicator};
use crate::filter::{filter_record, FilterConfig, FilterRejection};
use crate::hash::{fnv1a_64, sha256_bytes, sha256_file};
use crate::schema::{OntologyRecord, RawRecord, SourceManifest};
use allstats_tensor::JsonValue;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct PipelineConfig {
    pub filter: FilterConfig,
    pub near_dup_threshold: f32,
    pub train_ratio: f32,
    pub val_ratio: f32,
    pub split_seed: u64,
    pub verify_raw_sha256: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            filter: FilterConfig::default(),
            near_dup_threshold: 0.85,
            train_ratio: 0.85,
            val_ratio: 0.075,
            split_seed: 42,
            verify_raw_sha256: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CorpusReport {
    pub raw_records: usize,
    pub kept_records: usize,
    pub rejected_pii: usize,
    pub rejected_quality: usize,
    pub rejected_language: usize,
    pub rejected_license: usize,
    pub exact_dups_removed: usize,
    pub near_dups_removed: usize,
    pub train_records: usize,
    pub val_records: usize,
    pub test_records: usize,
    pub train_families: usize,
    pub val_families: usize,
    pub test_families: usize,
    pub total_words: usize,
    pub unique_words: usize,
    pub by_source: BTreeMap<String, usize>,
    pub by_scheme: BTreeMap<String, usize>,
    pub by_topic: BTreeMap<String, usize>,
    pub by_license: BTreeMap<String, usize>,
    pub output_shard_sha256: BTreeMap<String, String>,
}

impl CorpusReport {
    pub fn to_json(&self) -> JsonValue {
        let map_to_json = |m: &BTreeMap<String, usize>| -> JsonValue {
            let mut obj = BTreeMap::new();
            for (k, &v) in m {
                obj.insert(k.clone(), JsonValue::Number(v as f64));
            }
            JsonValue::Object(obj)
        };
        let mut shard_obj = BTreeMap::new();
        for (k, v) in &self.output_shard_sha256 {
            shard_obj.insert(k.clone(), JsonValue::Str(v.clone()));
        }

        JsonValue::object(vec![
            ("raw_records", JsonValue::Number(self.raw_records as f64)),
            ("kept_records", JsonValue::Number(self.kept_records as f64)),
            ("rejected_pii", JsonValue::Number(self.rejected_pii as f64)),
            (
                "rejected_quality",
                JsonValue::Number(self.rejected_quality as f64),
            ),
            (
                "rejected_language",
                JsonValue::Number(self.rejected_language as f64),
            ),
            (
                "rejected_license",
                JsonValue::Number(self.rejected_license as f64),
            ),
            (
                "exact_dups_removed",
                JsonValue::Number(self.exact_dups_removed as f64),
            ),
            (
                "near_dups_removed",
                JsonValue::Number(self.near_dups_removed as f64),
            ),
            (
                "train_records",
                JsonValue::Number(self.train_records as f64),
            ),
            ("val_records", JsonValue::Number(self.val_records as f64)),
            ("test_records", JsonValue::Number(self.test_records as f64)),
            (
                "train_families",
                JsonValue::Number(self.train_families as f64),
            ),
            ("val_families", JsonValue::Number(self.val_families as f64)),
            (
                "test_families",
                JsonValue::Number(self.test_families as f64),
            ),
            ("total_words", JsonValue::Number(self.total_words as f64)),
            ("unique_words", JsonValue::Number(self.unique_words as f64)),
            ("by_source", map_to_json(&self.by_source)),
            ("by_scheme", map_to_json(&self.by_scheme)),
            ("by_topic", map_to_json(&self.by_topic)),
            ("by_license", map_to_json(&self.by_license)),
            ("output_shard_sha256", JsonValue::Object(shard_obj)),
        ])
    }
}

/// Runs Stages 2–7: verify raw manifests -> parse & clean -> annotate -> filter ->
/// deduplicate -> family-grouped train/val/test split -> leakage verification -> package shards.
pub fn run_pipeline(
    raw_source_dirs: &[PathBuf],
    output_dir: &Path,
    config: &PipelineConfig,
) -> Result<CorpusReport, String> {
    if raw_source_dirs.is_empty() {
        return Err("run_pipeline requires at least one raw source directory".to_string());
    }
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create output dir {}: {e}", output_dir.display()))?;

    let mut raw_records = 0usize;
    let mut rejected_pii = 0usize;
    let mut rejected_quality = 0usize;
    let mut rejected_language = 0usize;
    let mut rejected_license = 0usize;
    let mut exact_dups_removed = 0usize;
    let mut near_dups_removed = 0usize;

    let mut dedup = Deduplicator::new(config.near_dup_threshold);
    let mut kept: Vec<OntologyRecord> = Vec::new();
    let mut source_manifests: Vec<JsonValue> = Vec::new();

    for dir in raw_source_dirs {
        let manifest_path = dir.join("source_manifest.json");
        let records_path = dir.join("records.jsonl");
        let manifest = SourceManifest::load_from_file(&manifest_path)?;
        if config.verify_raw_sha256 {
            let actual_sha = sha256_file(&records_path)?;
            if actual_sha != manifest.sha256 {
                return Err(format!(
                    "SHA-256 mismatch for {}: actual={actual_sha}, manifest={}",
                    records_path.display(),
                    manifest.sha256
                ));
            }
        }
        source_manifests.push(manifest.to_json());

        let file = File::open(&records_path)
            .map_err(|e| format!("failed to open {}: {e}", records_path.display()))?;
        let reader = BufReader::new(file);

        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| format!("read error line {}: {e}", line_no + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            raw_records += 1;

            let json = JsonValue::parse(trimmed).map_err(|e| {
                format!(
                    "JSON parse error in {} line {}: {e}",
                    records_path.display(),
                    line_no + 1
                )
            })?;
            let raw = RawRecord::from_json(&json)?;
            let record = annotate_record(raw);

            match filter_record(&record, &config.filter) {
                Ok(()) => {}
                Err(FilterRejection::SensitivePii(_)) => {
                    rejected_pii += 1;
                    continue;
                }
                Err(FilterRejection::WrongLanguage) => {
                    rejected_language += 1;
                    continue;
                }
                Err(FilterRejection::DisallowedLicense) => {
                    rejected_license += 1;
                    continue;
                }
                Err(_) => {
                    rejected_quality += 1;
                    continue;
                }
            }

            match dedup.check_and_insert(&record.text) {
                DedupOutcome::Unique => kept.push(record),
                DedupOutcome::ExactDuplicate => exact_dups_removed += 1,
                DedupOutcome::NearDuplicate => near_dups_removed += 1,
            }
        }
    }

    // Aggregate statistics before splitting
    let mut by_source = BTreeMap::new();
    let mut by_scheme = BTreeMap::new();
    let mut by_topic = BTreeMap::new();
    let mut by_license = BTreeMap::new();
    let mut total_words = 0usize;
    let mut vocab: HashSet<String> = HashSet::new();

    for rec in &kept {
        *by_source.entry(rec.source.clone()).or_insert(0) += 1;
        *by_scheme.entry(rec.scheme.clone()).or_insert(0) += 1;
        *by_topic.entry(rec.topic.clone()).or_insert(0) += 1;
        *by_license.entry(rec.license_status.clone()).or_insert(0) += 1;
        for w in rec.text.split_whitespace() {
            total_words += 1;
            vocab.insert(w.to_lowercase());
        }
    }

    // Stage 7: Deterministic family-grouped split before any augmentation/synthesis
    let (train, val, test) = split_by_family(&kept, config);
    verify_no_leakage(&train, &val, &test)?;

    let train_families = count_families(&train);
    let val_families = count_families(&val);
    let test_families = count_families(&test);

    let train_path = output_dir.join("train.jsonl");
    let val_path = output_dir.join("validation.jsonl");
    let test_path = output_dir.join("test.jsonl");
    write_jsonl(&train_path, &train)?;
    write_jsonl(&val_path, &val)?;
    write_jsonl(&test_path, &test)?;

    let mut output_shard_sha256 = BTreeMap::new();
    output_shard_sha256.insert("train.jsonl".to_string(), sha256_file(&train_path)?);
    output_shard_sha256.insert("validation.jsonl".to_string(), sha256_file(&val_path)?);
    output_shard_sha256.insert("test.jsonl".to_string(), sha256_file(&test_path)?);

    let report = CorpusReport {
        raw_records,
        kept_records: kept.len(),
        rejected_pii,
        rejected_quality,
        rejected_language,
        rejected_license,
        exact_dups_removed,
        near_dups_removed,
        train_records: train.len(),
        val_records: val.len(),
        test_records: test.len(),
        train_families,
        val_families,
        test_families,
        total_words,
        unique_words: vocab.len(),
        by_source,
        by_scheme,
        by_topic,
        by_license,
        output_shard_sha256,
    };

    let stats_path = output_dir.join("corpus_stats.json");
    fs::write(&stats_path, report.to_json().to_string_pretty())
        .map_err(|e| format!("failed to write corpus_stats.json: {e}"))?;

    let proc_manifest = JsonValue::object(vec![
        ("pipeline_version", JsonValue::Str("0.2.0".to_string())),
        ("split_seed", JsonValue::Number(config.split_seed as f64)),
        ("sources", JsonValue::Array(source_manifests)),
        ("stats", report.to_json()),
    ]);
    fs::write(
        output_dir.join("processed_manifest.json"),
        proc_manifest.to_string_pretty(),
    )
    .map_err(|e| format!("failed to write processed_manifest.json: {e}"))?;

    write_audit_sample(&output_dir.join("audit_sample.md"), &kept)?;

    Ok(report)
}

fn annotate_record(raw: RawRecord) -> OntologyRecord {
    let cleaned = clean_text(&raw.text);
    let reference_period = raw
        .reference_period
        .or_else(|| extract_reference_year(&cleaned));
    let topic = if raw.topic.trim().is_empty() {
        raw.scheme.clone()
    } else {
        raw.topic.trim().to_lowercase()
    };

    OntologyRecord {
        document_id: raw.document_id,
        family_id: raw.family_id,
        text: cleaned,
        language: raw.language.to_lowercase(),
        topic,
        indicator: raw.indicator,
        region_code: raw.region_code,
        region_name: raw.region_name,
        reference_period,
        unit: raw.unit,
        population: raw.population,
        source: raw.source,
        source_url: raw.source_url,
        license_status: raw.license_status,
        scheme: raw.scheme,
        code: raw.code,
    }
}

fn extract_reference_year(text: &str) -> Option<String> {
    for tok in text.split(|c: char| !c.is_ascii_digit()) {
        if tok.len() == 4 && (tok.starts_with("20") || tok.starts_with("19")) {
            return Some(tok.to_string());
        }
    }
    None
}

fn split_by_family(
    records: &[OntologyRecord],
    config: &PipelineConfig,
) -> (
    Vec<OntologyRecord>,
    Vec<OntologyRecord>,
    Vec<OntologyRecord>,
) {
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut test = Vec::new();

    let train_cutoff = (config.train_ratio.clamp(0.1, 0.98) * 10_000.0) as u64;
    let val_cutoff = ((config.train_ratio + config.val_ratio).clamp(0.1, 0.99) * 10_000.0) as u64;

    for rec in records {
        let mut h = fnv1a_64(rec.family_id.as_bytes()) ^ config.split_seed;
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 30;
        let bucket = h % 10_000;
        if bucket < train_cutoff {
            train.push(rec.clone());
        } else if bucket < val_cutoff {
            val.push(rec.clone());
        } else {
            test.push(rec.clone());
        }
    }
    (train, val, test)
}

/// Ensures zero overlap of both `family_id` and normalized text hash across train/val/test.
pub fn verify_no_leakage(
    train: &[OntologyRecord],
    val: &[OntologyRecord],
    test: &[OntologyRecord],
) -> Result<(), String> {
    let train_fam: HashSet<&str> = train.iter().map(|r| r.family_id.as_str()).collect();
    let val_fam: HashSet<&str> = val.iter().map(|r| r.family_id.as_str()).collect();
    let test_fam: HashSet<&str> = test.iter().map(|r| r.family_id.as_str()).collect();

    if let Some(dup) = train_fam.intersection(&val_fam).next() {
        return Err(format!("family_id leakage between train and val: {dup}"));
    }
    if let Some(dup) = train_fam.intersection(&test_fam).next() {
        return Err(format!("family_id leakage between train and test: {dup}"));
    }
    if let Some(dup) = val_fam.intersection(&test_fam).next() {
        return Err(format!("family_id leakage between val and test: {dup}"));
    }

    let hash_set = |slice: &[OntologyRecord]| -> HashSet<[u8; 32]> {
        slice
            .iter()
            .map(|r| sha256_bytes(normalize_for_hash(&r.text).as_bytes()))
            .collect()
    };
    let train_h = hash_set(train);
    let val_h = hash_set(val);
    let test_h = hash_set(test);

    if train_h.intersection(&val_h).next().is_some()
        || train_h.intersection(&test_h).next().is_some()
        || val_h.intersection(&test_h).next().is_some()
    {
        return Err("exact normalized text leakage detected across splits".to_string());
    }
    Ok(())
}

fn count_families(slice: &[OntologyRecord]) -> usize {
    slice
        .iter()
        .map(|r| r.family_id.as_str())
        .collect::<HashSet<_>>()
        .len()
}

fn write_jsonl(path: &Path, records: &[OntologyRecord]) -> Result<(), String> {
    let file =
        File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    let mut writer = BufWriter::new(file);
    for rec in records {
        writeln!(writer, "{}", rec.to_json().to_string_compact())
            .map_err(|e| format!("failed writing {}: {e}", path.display()))?;
    }
    writer
        .flush()
        .map_err(|e| format!("failed flushing {}: {e}", path.display()))
}

fn write_audit_sample(path: &Path, kept: &[OntologyRecord]) -> Result<(), String> {
    let mut by_scheme: BTreeMap<&str, Vec<&OntologyRecord>> = BTreeMap::new();
    for rec in kept {
        by_scheme.entry(rec.scheme.as_str()).or_default().push(rec);
    }

    let mut md = String::from("# Phase II Corpus Audit Sample\n\n");
    for (scheme, list) in by_scheme {
        md.push_str(&format!("## Scheme: `{scheme}` (total={})\n\n", list.len()));
        for rec in list.iter().take(2) {
            let preview: String = rec.text.chars().take(240).collect();
            md.push_str(&format!(
                "- **{}** | family=`{}` | topic=`{}` | license=`{}`\n  > {}\n",
                rec.document_id, rec.family_id, rec.topic, rec.license_status, preview
            ));
        }
        md.push('\n');
    }
    fs::write(path, md).map_err(|e| format!("failed to write audit_sample.md: {e}"))
}

/// Reads a processed JSONL shard into `Vec<OntologyRecord>`.
pub fn load_jsonl<P: AsRef<Path>>(path: P) -> Result<Vec<OntologyRecord>, String> {
    let file = File::open(path.as_ref())
        .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
    let reader = BufReader::new(file);
    let mut records = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("read error line {}: {e}", idx + 1))?;
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let v = JsonValue::parse(t)?;
        records.push(OntologyRecord::from_json(&v)?);
    }
    Ok(records)
}
