use allstats_autograd::{no_grad, Var};
use allstats_datasets::OntologyRecord;
use allstats_tensor::TensorError;
use allstats_tokenizer::{BpeTokenizer, Tokenizer, WordTokenizer};
use allstats_transformer::TransformerEncoder;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

/// Metadata filter applied during candidate generation and evaluation.
#[derive(Debug, Clone, Default)]
pub struct MetadataFilter {
    pub scheme: Option<String>,
    pub topic: Option<String>,
    pub license_status: Option<String>,
    pub code_prefix: Option<String>,
}

impl MetadataFilter {
    pub fn matches(&self, rec: &OntologyRecord) -> bool {
        if let Some(ref s) = self.scheme {
            if !rec.scheme.eq_ignore_ascii_case(s) {
                return false;
            }
        }
        if let Some(ref t) = self.topic {
            if !rec.topic.eq_ignore_ascii_case(t) {
                return false;
            }
        }
        if let Some(ref l) = self.license_status {
            if !rec.license_status.eq_ignore_ascii_case(l) {
                return false;
            }
        }
        if let Some(ref p) = self.code_prefix {
            match &rec.code {
                Some(code) if code.starts_with(p.as_str()) => {}
                _ => return false,
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
pub struct RankedHit {
    pub doc_idx: usize,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct RerankedHit {
    pub doc_idx: usize,
    pub document_id: String,
    pub score: f32,
    pub scheme: String,
    pub code: Option<String>,
    pub topic: String,
    pub source: String,
    pub unit: Option<String>,
    pub reference_period: Option<String>,
    pub license_status: String,
    pub text_preview: String,
}

/// Inverted-index BM25 retriever (`k1 = 1.5`, `b = 0.75`) over `OntologyRecord`s.
#[derive(Debug, Clone)]
pub struct Bm25Index {
    records: Vec<OntologyRecord>,
    postings: HashMap<String, Vec<(usize, u32)>>,
    doc_lens: Vec<usize>,
    avg_dl: f32,
    idf: HashMap<String, f32>,
    k1: f32,
    b: f32,
}

impl Bm25Index {
    pub fn build(records: Vec<OntologyRecord>) -> Self {
        let n = records.len();
        let mut postings: HashMap<String, Vec<(usize, u32)>> = HashMap::new();
        let mut doc_lens = Vec::with_capacity(n);
        let mut total_len = 0usize;

        for (doc_idx, rec) in records.iter().enumerate() {
            let mut toks = WordTokenizer::tokenize(&rec.text);
            if let Some(ref ind) = rec.indicator {
                toks.extend(WordTokenizer::tokenize(ind));
            }
            if let Some(ref code) = rec.code {
                toks.extend(WordTokenizer::tokenize(code));
            }
            if !rec.scheme.is_empty() {
                toks.extend(WordTokenizer::tokenize(&rec.scheme));
            }
            doc_lens.push(toks.len());
            total_len += toks.len();

            let mut tf: HashMap<String, u32> = HashMap::new();
            for tok in toks {
                *tf.entry(tok).or_insert(0) += 1;
            }
            for (term, freq) in tf {
                postings.entry(term).or_default().push((doc_idx, freq));
            }
        }

        let avg_dl = if n == 0 {
            1.0
        } else {
            (total_len as f32) / (n as f32)
        };
        let n_f = n as f32;
        let mut idf = HashMap::with_capacity(postings.len());
        for (term, list) in &postings {
            let df = list.len() as f32;
            let val = ((n_f - df + 0.5) / (df + 0.5) + 1.0).ln();
            idf.insert(term.clone(), val.max(0.0));
        }

        Self {
            records,
            postings,
            doc_lens,
            avg_dl,
            idf,
            k1: 1.5,
            b: 0.75,
        }
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn records(&self) -> &[OntologyRecord] {
        &self.records
    }

    pub fn get(&self, idx: usize) -> &OntologyRecord {
        &self.records[idx]
    }

    /// Rough heap footprint estimate in bytes for the inverted index and stored records.
    pub fn memory_bytes(&self) -> usize {
        let rec_bytes: usize = self
            .records
            .iter()
            .map(|r| r.text.len() + r.document_id.len() + r.source.len() + 128)
            .sum();
        let post_bytes: usize = self
            .postings
            .iter()
            .map(|(k, v)| k.len() + v.len() * std::mem::size_of::<(usize, u32)>() + 32)
            .sum();
        rec_bytes + post_bytes + self.doc_lens.len() * std::mem::size_of::<usize>()
    }

    pub fn search(
        &self,
        query: &str,
        filter: Option<&MetadataFilter>,
        top_k: usize,
    ) -> Vec<RankedHit> {
        let q_terms: HashSet<String> = WordTokenizer::tokenize(query).into_iter().collect();
        let mut scores: HashMap<usize, f32> = HashMap::new();

        for term in q_terms {
            let Some(list) = self.postings.get(&term) else {
                continue;
            };
            let idf_val = self.idf.get(&term).copied().unwrap_or(0.0);
            for &(doc_idx, tf) in list {
                if let Some(f) = filter {
                    if !f.matches(&self.records[doc_idx]) {
                        continue;
                    }
                }
                let dl = self.doc_lens[doc_idx] as f32;
                let tf_f = tf as f32;
                let denom = tf_f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl));
                let term_score = idf_val * ((tf_f * (self.k1 + 1.0)) / denom);
                *scores.entry(doc_idx).or_insert(0.0) += term_score;
            }
        }

        let mut hits: Vec<RankedHit> = scores
            .into_iter()
            .map(|(doc_idx, score)| RankedHit { doc_idx, score })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.doc_idx.cmp(&b.doc_idx))
        });
        hits.truncate(top_k);
        hits
    }
}

/// Encodes a batch of raw texts into padded BPE token IDs capped at `max_len`.
pub fn tokenize_padded(
    texts: &[&str],
    tokenizer: &BpeTokenizer,
    max_len: usize,
) -> Vec<Vec<usize>> {
    let pad_id = tokenizer.pad_id();
    let unk_id = tokenizer.unk_id();
    let mut rows = Vec::with_capacity(texts.len());
    let mut batch_max = 1usize;

    for &t in texts {
        let mut ids = tokenizer.encode(t);
        if ids.is_empty() {
            ids.push(unk_id);
        }
        if ids.len() > max_len {
            ids.truncate(max_len);
        }
        if ids.len() > batch_max {
            batch_max = ids.len();
        }
        rows.push(ids);
    }

    for row in &mut rows {
        while row.len() < batch_max {
            row.push(pad_id);
        }
    }
    rows
}

/// Differentiable helper encoding a batch of texts into L2-normalized `[B, D]` vectors.
pub fn encode_texts_with_encoder(
    encoder: &TransformerEncoder,
    tokenizer: &BpeTokenizer,
    texts: &[&str],
) -> Result<Var, TensorError> {
    let padded = tokenize_padded(texts, tokenizer, encoder.config.max_seq_len);
    encoder.encode_pooled(&padded, tokenizer.pad_id())
}

/// Dense vector index backed by `TransformerEncoder` L2-normalized embeddings.
#[derive(Debug, Clone)]
pub struct DenseRetriever {
    vectors: Vec<Vec<f32>>,
}

impl DenseRetriever {
    pub fn build(
        records: &[OntologyRecord],
        encoder: &TransformerEncoder,
        tokenizer: &BpeTokenizer,
        batch_size: usize,
    ) -> Result<Self, TensorError> {
        let mut vectors = Vec::with_capacity(records.len());
        no_grad(|| {
            for chunk in records.chunks(batch_size.max(1)) {
                let texts: Vec<&str> = chunk.iter().map(|r| r.text.as_str()).collect();
                let emb = encode_texts_with_encoder(encoder, tokenizer, &texts)?.data();
                let d = encoder.config.d_model;
                for row in 0..chunk.len() {
                    vectors.push(emb.data[row * d..(row + 1) * d].to_vec());
                }
            }
            Ok::<(), TensorError>(())
        })?;
        Ok(Self { vectors })
    }

    pub fn memory_bytes(&self) -> usize {
        self.vectors
            .iter()
            .map(|v| v.len() * std::mem::size_of::<f32>() + std::mem::size_of::<Vec<f32>>())
            .sum()
    }

    pub fn search_vec(
        &self,
        query_vec: &[f32],
        records: &[OntologyRecord],
        filter: Option<&MetadataFilter>,
        top_k: usize,
    ) -> Vec<RankedHit> {
        let mut hits = Vec::new();
        for (doc_idx, vec) in self.vectors.iter().enumerate() {
            if let Some(f) = filter {
                if !f.matches(&records[doc_idx]) {
                    continue;
                }
            }
            let score: f32 = query_vec.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
            hits.push(RankedHit { doc_idx, score });
        }
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.doc_idx.cmp(&b.doc_idx))
        });
        hits.truncate(top_k);
        hits
    }

    /// Re-scores a specific candidate slice (two-stage retrieval) on the fly with `encoder`.
    pub fn score_candidates(
        encoder: &TransformerEncoder,
        tokenizer: &BpeTokenizer,
        query: &str,
        candidate_indices: &[usize],
        records: &[OntologyRecord],
    ) -> Result<Vec<RankedHit>, TensorError> {
        if candidate_indices.is_empty() {
            return Ok(Vec::new());
        }
        no_grad(|| {
            let q_vec = encode_texts_with_encoder(encoder, tokenizer, &[query])?.data();
            let texts: Vec<&str> = candidate_indices
                .iter()
                .map(|&idx| records[idx].text.as_str())
                .collect();
            let d_emb = encode_texts_with_encoder(encoder, tokenizer, &texts)?.data();
            let dim = encoder.config.d_model;

            let mut hits = Vec::with_capacity(candidate_indices.len());
            for (pos, &doc_idx) in candidate_indices.iter().enumerate() {
                let d_slice = &d_emb.data[pos * dim..(pos + 1) * dim];
                let score: f32 = q_vec
                    .data
                    .iter()
                    .zip(d_slice.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                hits.push(RankedHit { doc_idx, score });
            }
            hits.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.doc_idx.cmp(&b.doc_idx))
            });
            Ok(hits)
        })
    }
}

/// Reciprocal Rank Fusion: `score(d) = sum_l weight_l / (rrf_k + rank_l(d) + 1)`.
pub fn rrf_fuse(lists: &[(&[RankedHit], f32)], rrf_k: f32, top_k: usize) -> Vec<RankedHit> {
    let mut fused: HashMap<usize, f32> = HashMap::new();
    for &(hits, weight) in lists {
        for (rank, hit) in hits.iter().enumerate() {
            let contrib = weight / (rrf_k + (rank as f32) + 1.0);
            *fused.entry(hit.doc_idx).or_insert(0.0) += contrib;
        }
    }
    let mut out: Vec<RankedHit> = fused
        .into_iter()
        .map(|(doc_idx, score)| RankedHit { doc_idx, score })
        .collect();
    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_idx.cmp(&b.doc_idx))
    });
    out.truncate(top_k);
    out
}

/// Min-max normalized weighted fusion of sparse + dense candidate lists.
pub fn weighted_fuse(
    sparse: &[RankedHit],
    dense: &[RankedHit],
    alpha_dense: f32,
    top_k: usize,
) -> Vec<RankedHit> {
    let norm_map = |hits: &[RankedHit]| -> HashMap<usize, f32> {
        if hits.is_empty() {
            return HashMap::new();
        }
        let max_s = hits
            .iter()
            .map(|h| h.score)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_s = hits.iter().map(|h| h.score).fold(f32::INFINITY, f32::min);
        let span = (max_s - min_s).max(1e-6);
        hits.iter()
            .map(|h| (h.doc_idx, (h.score - min_s) / span))
            .collect()
    };
    let s_map = norm_map(sparse);
    let d_map = norm_map(dense);
    let mut keys: HashSet<usize> = s_map.keys().copied().collect();
    keys.extend(d_map.keys().copied());

    let mut out: Vec<RankedHit> = keys
        .into_iter()
        .map(|doc_idx| {
            let sv = s_map.get(&doc_idx).copied().unwrap_or(0.0);
            let dv = d_map.get(&doc_idx).copied().unwrap_or(0.0);
            RankedHit {
                doc_idx,
                score: (1.0 - alpha_dense) * sv + alpha_dense * dv,
            }
        })
        .collect();
    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_idx.cmp(&b.doc_idx))
    });
    out.truncate(top_k);
    out
}

/// Statistical context reranker matching exact code, indicator/title overlap, unit/period/scheme.
#[derive(Debug, Clone, Default)]
pub struct ContextReranker;

impl ContextReranker {
    pub fn rerank(
        &self,
        query: &str,
        candidates: &[RankedHit],
        records: &[OntologyRecord],
        top_k: usize,
    ) -> Vec<RerankedHit> {
        if candidates.is_empty() {
            return Vec::new();
        }
        let q_tokens: Vec<String> = WordTokenizer::tokenize(query);
        let q_set: HashSet<&str> = q_tokens.iter().map(String::as_str).collect();
        let max_base = candidates
            .iter()
            .map(|c| c.score)
            .fold(0.0_f32, f32::max)
            .max(1e-6);

        let mut reranked: Vec<RerankedHit> = candidates
            .iter()
            .map(|c| {
                let rec = &records[c.doc_idx];
                let mut score = c.score / max_base;

                // 1. Exact classification/indicator code match
                if let Some(ref code) = rec.code {
                    let code_low = code.to_lowercase();
                    if q_set.contains(code_low.as_str()) {
                        score += 0.45;
                    }
                }

                // 2. Indicator / leading title phrase overlap
                let title_str = rec
                    .indicator
                    .as_deref()
                    .unwrap_or_else(|| rec.text.split('.').next().unwrap_or(&rec.text));
                let title_toks: HashSet<String> = WordTokenizer::tokenize(title_str)
                    .into_iter()
                    .filter(|t| t.len() > 2)
                    .collect();
                if !title_toks.is_empty() {
                    let overlap = q_set.iter().filter(|&&qt| title_toks.contains(qt)).count();
                    score += 0.30 * ((overlap as f32) / (q_set.len().max(1) as f32));
                }

                // 3. Statistical context (unit, period, scheme) alignment
                if q_set.contains(rec.scheme.to_lowercase().as_str()) {
                    score += 0.15;
                }
                if let Some(ref unit) = rec.unit {
                    let u_low = unit.to_lowercase();
                    if q_set.contains(u_low.as_str()) {
                        score += 0.10;
                    }
                }
                if let Some(ref period) = rec.reference_period {
                    if q_set.contains(period.as_str()) {
                        score += 0.10;
                    }
                }

                let preview: String = rec.text.chars().take(180).collect();
                RerankedHit {
                    doc_idx: c.doc_idx,
                    document_id: rec.document_id.clone(),
                    score,
                    scheme: rec.scheme.clone(),
                    code: rec.code.clone(),
                    topic: rec.topic.clone(),
                    source: rec.source.clone(),
                    unit: rec.unit.clone(),
                    reference_period: rec.reference_period.clone(),
                    license_status: rec.license_status.clone(),
                    text_preview: preview,
                }
            })
            .collect();

        reranked.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.doc_idx.cmp(&b.doc_idx))
        });
        reranked.truncate(top_k);
        reranked
    }
}

#[derive(Debug, Clone)]
pub struct RetrievalMetrics {
    pub recall_at_1: f32,
    pub recall_at_5: f32,
    pub recall_at_10: f32,
    pub mrr_at_10: f32,
    pub ndcg_at_10: f32,
    pub mean_latency_ms: f32,
}

/// Evaluates `search_fn(query) -> Vec<RankedHit>` against graded relevance labels (`0..=3`,
/// where `grade == 3` marks the exact target document for Recall/MRR).
pub fn evaluate_retrieval<F>(
    eval_queries: &[(String, usize, HashMap<usize, u8>)],
    mut search_fn: F,
) -> RetrievalMetrics
where
    F: FnMut(&str) -> Vec<RankedHit>,
{
    let n = eval_queries.len().max(1) as f32;
    let mut r1 = 0.0_f32;
    let mut r5 = 0.0_f32;
    let mut r10 = 0.0_f32;
    let mut mrr10 = 0.0_f32;
    let mut ndcg10 = 0.0_f32;
    let mut total_ms = 0.0_f64;

    for (query, exact_idx, grades) in eval_queries {
        let t0 = Instant::now();
        let hits = search_fn(query);
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;

        if hits.first().map(|h| h.doc_idx) == Some(*exact_idx) {
            r1 += 1.0;
        }
        if hits.iter().take(5).any(|h| h.doc_idx == *exact_idx) {
            r5 += 1.0;
        }
        if let Some(pos) = hits.iter().take(10).position(|h| h.doc_idx == *exact_idx) {
            r10 += 1.0;
            mrr10 += 1.0 / ((pos + 1) as f32);
        }

        let dcg: f32 = hits
            .iter()
            .take(10)
            .enumerate()
            .map(|(rank, h)| {
                let rel = grades.get(&h.doc_idx).copied().unwrap_or(0) as f32;
                if rel <= 0.0 {
                    0.0
                } else {
                    (2.0_f32.powf(rel) - 1.0) / ((rank + 2) as f32).log2()
                }
            })
            .sum();

        let mut ideal_rels: Vec<u8> = grades.values().copied().filter(|&g| g > 0).collect();
        ideal_rels.sort_by(|a, b| b.cmp(a));
        let idcg: f32 = ideal_rels
            .into_iter()
            .take(10)
            .enumerate()
            .map(|(rank, rel)| (2.0_f32.powf(rel as f32) - 1.0) / ((rank + 2) as f32).log2())
            .sum();

        if idcg > 0.0 {
            ndcg10 += dcg / idcg;
        }
    }

    RetrievalMetrics {
        recall_at_1: r1 / n,
        recall_at_5: r5 / n,
        recall_at_10: r10 / n,
        mrr_at_10: mrr10 / n,
        ndcg_at_10: ndcg10 / n,
        mean_latency_ms: (total_ms as f32) / n,
    }
}
