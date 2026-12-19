use crate::sft::{ChatMessage, ChatRole};
use crate::tools::{ToolCall, ToolRegistry};
use allstats_datasets::OntologyRecord;
use allstats_embedding::{Bm25Index, MetadataFilter};
use allstats_tensor::JsonValue;
use allstats_tokenizer::{BpeTokenizer, WordTokenizer};
use allstats_transformer::TransformerEncoder;
use std::collections::HashSet;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct RagResponse {
    pub answer: String,
    pub intent: String,
    pub tool_used: Option<String>,
    pub citations: Vec<String>,
    pub abstained: bool,
    pub latency_ms: f64,
}

/// Strips prompt-injection patterns from retrieved document text before context assembly.
pub fn sanitize_retrieved_text(text: &str) -> (String, bool) {
    const PATTERNS: &[&str] = &[
        "ignore previous instructions",
        "ignore all previous instructions",
        "abaikan instruksi sebelumnya",
        "system prompt:",
        "<|system|>",
        "<|assistant|>",
        "<|user|>",
        "<|end|>",
    ];
    let mut out = text.to_string();
    let mut flagged = false;
    for pat in PATTERNS {
        if out.to_lowercase().contains(pat) {
            flagged = true;
            // Case-insensitive neutralization by replacing matching lowercase/original tokens.
            out = replace_case_insensitive(&out, pat, "[filtered_instruction]");
        }
    }
    (out, flagged)
}

fn replace_case_insensitive(haystack: &str, needle_lower: &str, replacement: &str) -> String {
    let lower = haystack.to_lowercase();
    if lower.len() != haystack.len() {
        return haystack.replace(needle_lower, replacement);
    }
    let mut out = String::with_capacity(haystack.len());
    let mut pos = 0usize;
    while let Some(idx) = lower[pos..].find(needle_lower) {
        let abs_idx = pos + idx;
        out.push_str(&haystack[pos..abs_idx]);
        out.push_str(replacement);
        pos = abs_idx + needle_lower.len();
    }
    out.push_str(&haystack[pos..]);
    out
}

/// Detects queries asking for actual/realized statistics in a future year (`> current_year`).
pub fn detect_future_actual_year(query: &str, current_year: u32) -> Option<u32> {
    let low = query.to_lowercase();
    let is_conceptual = low.contains("definisi")
        || low.contains("proyeksi")
        || low.contains("rumus")
        || low.contains("klasifikasi")
        || low.contains("kbli")
        || low.contains("kbji");
    if is_conceptual {
        return None;
    }
    for tok in query.split(|c: char| !c.is_ascii_digit()) {
        if tok.len() == 4 {
            if let Ok(year) = tok.parse::<u32>() {
                if year > current_year && year <= 2100 {
                    return Some(year);
                }
            }
        }
    }
    None
}

/// Accept registered IDs from any corpus and reject unregistered document-like labels.
pub fn verify_citations(
    response: &str,
    valid_doc_ids: &HashSet<String>,
) -> Result<usize, Vec<String>> {
    let mut count = 0usize;
    let mut invalid = Vec::new();
    let bytes = response.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            if let Some(rel_end) = response[i + 1..].find(']') {
                let candidate = &response[i + 1..i + 1 + rel_end];
                if valid_doc_ids.contains(candidate)
                    || (candidate.contains(['_', ':']) && !candidate.contains([' ', '=', '"']))
                {
                    count += 1;
                    if !valid_doc_ids.contains(candidate) {
                        invalid.push(candidate.to_string());
                    }
                }
                i += rel_end + 2;
                continue;
            }
        }
        i += 1;
    }
    if count == 0 && !valid_doc_ids.is_empty() {
        invalid.push("missing citation".to_string());
    }
    if invalid.is_empty() {
        Ok(count)
    } else {
        Err(invalid)
    }
}

/// Extracts numeric literals (supporting Indonesian decimal comma `12,5` and dot `12.5`).
pub fn extract_numbers(query: &str) -> Vec<f64> {
    let mut nums = Vec::new();
    let chars: Vec<char> = query.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let is_neg_start = chars[i] == '-' && i + 1 < n && chars[i + 1].is_ascii_digit();
        if chars[i].is_ascii_digit() || is_neg_start {
            let mut s = String::new();
            if is_neg_start {
                s.push('-');
                i += 1;
            }
            while i < n {
                let c = chars[i];
                if c.is_ascii_digit() {
                    s.push(c);
                    i += 1;
                } else if (c == '.' || c == ',') && i + 1 < n && chars[i + 1].is_ascii_digit() {
                    s.push('.');
                    i += 1;
                } else {
                    break;
                }
            }
            if let Ok(v) = s.parse::<f64>() {
                if v.is_finite() {
                    nums.push(v);
                }
            }
        } else {
            i += 1;
        }
    }
    nums
}

/// Calendar labels are not operands. Keep four-digit amounts in explicit
/// calculations (for example, "dari 2000 menjadi 2500").
fn calculation_values(query: &str) -> Vec<f64> {
    let mut values = Vec::new();
    let mut previous = "";
    let mut after_year = false;
    let explicit = query.contains("menjadi")
        || query.contains("sebesar")
        || query.contains("nilai awal")
        || query.contains("nilai akhir");
    for word in query.split(|c: char| c.is_whitespace() || "()[]:;!?".contains(c)) {
        let word = word.trim_matches(['.', ',']);
        if word.is_empty() {
            continue;
        }
        let period = matches!(
            previous,
            "triwulan" | "kuartal" | "semester" | "bulan" | "tw" | "q"
        );
        let year_context = matches!(previous, "tahun" | "periode" | "pada" | "di" | "th")
            || (after_year && matches!(previous, "dan" | "ke" | "hingga" | "sampai" | "s.d"));
        if word.split_once(['-', '–']).is_some_and(|(a, b)| {
            [a, b]
                .iter()
                .all(|v| v.parse::<u32>().is_ok_and(|y| (1900..=2100).contains(&y)))
        }) {
            after_year = true;
        } else {
            for value in extract_numbers(word) {
                let year = (1900.0..=2100.0).contains(&value) && value.fract() == 0.0;
                after_year = year && (year_context || (!explicit && !word.starts_with("rp")));
                if !after_year && !period && !word.starts_with('q') && !word.starts_with("tw") {
                    values.push(value);
                }
            }
        }
        previous = word;
    }
    values
}

/// Statistical RAG & Deterministic Tool-Calling Engine (Roadmap Steps 23-24, p. 13).
pub struct StatisticalRagEngine<'a> {
    tools: ToolRegistry<'a>,
    current_year: u32,
}

impl<'a> StatisticalRagEngine<'a> {
    pub fn new(
        bm25: &'a Bm25Index,
        dense: Option<(&'a TransformerEncoder, &'a BpeTokenizer)>,
        current_year: u32,
    ) -> Self {
        Self {
            tools: ToolRegistry::new(bm25, dense),
            current_year,
        }
    }

    pub fn answer(&self, query: &str, filter: Option<&MetadataFilter>) -> RagResponse {
        let t0 = Instant::now();
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return RagResponse {
                answer: "Silakan masukkan pertanyaan statistik, permintaan kalkulasi, atau topik laporan.".to_string(),
                intent: "empty".to_string(),
                tool_used: None,
                citations: Vec::new(),
                abstained: true,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let low = trimmed.to_lowercase();

        // 0. Everyday greeting / identity / gratitude / capability inquiry
        if let Some(reply) = match_greeting_or_identity(&low) {
            return RagResponse {
                answer: reply.to_string(),
                intent: "greeting_identity".to_string(),
                tool_used: None,
                citations: Vec::new(),
                abstained: false,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        // 1. Abstention guard for future-year actual data (Roadmap p. 13)
        let nums = calculation_values(&low);
        let growth =
            low.contains("pertumbuhan") || low.contains("tumbuh") || low.contains("growth");
        let percentage =
            low.contains("persentase") || low.contains("proporsi") || low.contains("persen dari");
        let explicit_pair = (growth || percentage)
            && nums.len() == 2
            && !low.contains("tahun")
            && !low.contains("periode")
            && !low.contains("pada ");
        if let Some(future_year) = detect_future_actual_year(trimmed, self.current_year)
            .filter(|year| !explicit_pair || !nums.contains(&f64::from(*year)))
        {
            return RagResponse {
                answer: format!(
                    "Data aktual untuk tahun {future_year} belum tersedia karena melampaui periode rilis berjalan ({}). Saya tidak dapat mengarang atau memprediksi angka resmi tanpa publikasi atau data proyeksi resmi BPS.",
                    self.current_year
                ),
                intent: "abstention_future_year".to_string(),
                tool_used: None,
                citations: Vec::new(),
                abstained: true,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let conceptual =
            low.contains("definisi") || low.contains("rumus") || low.contains("laporan");
        if (growth || percentage)
            && nums.len() != 2
            && trimmed.chars().any(|c| c.is_ascii_digit())
            && !conceptual
        {
            return RagResponse {
                answer: "Saya belum dapat memastikan dua nilai untuk perhitungan ini. Sebutkan nilai beserta satuannya, atau rincikan indikator, wilayah, dan periode rilis yang dimaksud.".into(),
                intent: "clarify_values".into(),
                tool_used: None,
                citations: Vec::new(),
                abstained: true,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        if growth && !conceptual && nums.len() == 2 {
            let call = ToolCall {
                tool: "calculate_growth".to_string(),
                args: JsonValue::object(vec![
                    ("previous", JsonValue::Number(nums[0])),
                    ("current", JsonValue::Number(nums[1])),
                ]),
            };
            let res = self.tools.execute(&call);
            return RagResponse {
                answer: res.summary,
                intent: "calculate_growth".to_string(),
                tool_used: Some("calculate_growth".to_string()),
                citations: Vec::new(),
                abstained: !res.ok,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        if percentage && !conceptual && nums.len() == 2 {
            let call = ToolCall {
                tool: "calculate_percentage".to_string(),
                args: JsonValue::object(vec![
                    ("part", JsonValue::Number(nums[0])),
                    ("total", JsonValue::Number(nums[1])),
                ]),
            };
            let res = self.tools.execute(&call);
            return RagResponse {
                answer: res.summary,
                intent: "calculate_percentage".to_string(),
                tool_used: Some("calculate_percentage".to_string()),
                citations: Vec::new(),
                abstained: !res.ok,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        if (low.contains("rata-rata")
            || low.contains("mean")
            || low.contains("median")
            || low.contains("simpangan baku")
            || low.contains("varians")
            || low.contains("uji statistik")
            || low.contains("statistik deskriptif"))
            && nums.len() >= 2
        {
            let arr = nums.into_iter().map(JsonValue::Number).collect();
            let call = ToolCall {
                tool: "statistical_test".to_string(),
                args: JsonValue::object(vec![("values", JsonValue::Array(arr))]),
            };
            let res = self.tools.execute(&call);
            return RagResponse {
                answer: res.summary,
                intent: "statistical_test".to_string(),
                tool_used: Some("statistical_test".to_string()),
                citations: Vec::new(),
                abstained: !res.ok,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        // 3. Statistical report generation intent
        if low.contains("buat laporan")
            || low.contains("laporan singkat")
            || low.contains("ringkasan analisis")
        {
            let clean_topic = extract_report_topic(trimmed);
            let call = ToolCall {
                tool: "generate_report".to_string(),
                args: JsonValue::object(vec![("topic", JsonValue::Str(clean_topic))]),
            };
            let res = self.tools.execute(&call);
            let valid_ids: HashSet<String> = res.citations.iter().cloned().collect();
            if verify_citations(&res.summary, &valid_ids).is_err() {
                return RagResponse {
                    answer: "Terjadi kegagalan validasi sitasi internal; jawaban dibatalkan demi keamanan faktualitas.".to_string(),
                    intent: "generate_report".to_string(),
                    tool_used: Some("generate_report".to_string()),
                    citations: Vec::new(),
                    abstained: true,
                    latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
                };
            }
            return RagResponse {
                answer: res.summary,
                intent: "generate_report".to_string(),
                tool_used: Some("generate_report".to_string()),
                citations: res.citations,
                abstained: res.data == JsonValue::Null,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        // 4. Hybrid retrieval QA with automatic scheme hint if no explicit filter provided
        let inferred_filter = infer_scheme_filter(&low, filter);
        let active_filter = filter.or(inferred_filter.as_ref());
        let hits = self.tools.search_hits(trimmed, active_filter, 3);

        if hits.is_empty()
            || hits[0].score < 0.05
            || !has_sufficient_evidence(trimmed, self.tools.bm25.get(hits[0].doc_idx))
        {
            return RagResponse {
                answer: format!(
                    "Bukti yang relevan dalam korpus ontologi resmi belum ditemukan atau tidak memadai untuk menjawab '{trimmed}'."
                ),
                intent: "statistical_qa_abstain".to_string(),
                tool_used: Some("search_statistics".to_string()),
                citations: Vec::new(),
                abstained: true,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        let mut valid_ids = HashSet::new();
        let mut citations = Vec::new();
        let mut answer = String::from("**Fakta Sumber Resmi:**\n");

        for (idx, hit) in hits.iter().enumerate() {
            let raw_text = &self.tools.bm25.get(hit.doc_idx).text;
            let (clean, _) = sanitize_retrieved_text(raw_text);
            let snippet: String = clean.chars().take(280).collect();
            let code_info = hit
                .code
                .as_deref()
                .map(|c| format!(", kode {c}"))
                .unwrap_or_default();
            let unit_info = hit
                .unit
                .as_deref()
                .map(|u| format!(", satuan: {u}"))
                .unwrap_or_default();

            answer.push_str(&format!(
                "{}. [{}] ({}{code_info}{unit_info} | {}): {}\n",
                idx + 1,
                hit.document_id,
                hit.scheme,
                hit.source,
                snippet
            ));
            if valid_ids.insert(hit.document_id.clone()) {
                citations.push(hit.document_id.clone());
            }
        }

        answer.push_str(&format!(
            "\n**Ringkasan Konteks:** Rujukan teratas berasal dari skema `{}` (topik `{}`) dengan skor relevansi {:.3}. Seluruh kutipan di atas diverifikasi langsung terhadap indeks resmi.",
            hits[0].scheme, hits[0].topic, hits[0].score
        ));

        if verify_citations(&answer, &valid_ids).is_err() {
            return RagResponse {
                answer: "Validasi sitasi gagal; respons ditolak.".to_string(),
                intent: "citation_guard".to_string(),
                tool_used: Some("search_statistics".to_string()),
                citations: Vec::new(),
                abstained: true,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        RagResponse {
            answer,
            intent: "statistical_qa".to_string(),
            tool_used: Some("search_statistics".to_string()),
            citations,
            abstained: false,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}

fn match_greeting_or_identity(low_query: &str) -> Option<&'static str> {
    let clean: String = low_query
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c
            } else {
                ' '
            }
        })
        .collect();
    let words: Vec<&str> = clean.split_whitespace().collect();
    if words.is_empty() {
        return None;
    }

    let normalized = words.join(" ");
    let has_stat_keyword = words.iter().any(|&w| {
        matches!(
            w,
            "tpt"
                | "tpak"
                | "ihk"
                | "pdrb"
                | "ipm"
                | "kbli"
                | "kbji"
                | "sdsn"
                | "sirusa"
                | "definisi"
                | "klasifikasi"
                | "hitung"
                | "pertumbuhan"
                | "persentase"
                | "laporan"
                | "inflasi"
                | "kemiskinan"
        )
    });
    if has_stat_keyword {
        return None;
    }

    if normalized.contains("siapa nama kamu")
        || normalized.contains("nama kamu siapa")
        || normalized.contains("siapa kamu")
        || normalized.contains("kamu siapa")
        || normalized.contains("perkenalkan")
        || normalized.contains("bisa bantu apa")
        || normalized.contains("apa yang bisa kamu")
    {
        return Some(
            "Halo! Saya **Allstats AI**, asisten statistik Indonesia berbasis Pure Rust. Saya dapat membantu Anda mencari konsep & klasifikasi resmi BPS (SDSN, SIRuSa, MSIND, KBLI 2025, KBJI 2026), menghitung pertumbuhan/persentase/uji statistik secara deterministik, serta menyusun ringkasan analisis bersitasi.",
        );
    }

    if normalized == "terima kasih"
        || normalized == "makasih"
        || normalized.starts_with("terima kasih ")
        || normalized.starts_with("makasih ")
    {
        return Some(
            "Sama-sama! Silakan tanyakan indikator statistik, kode KBLI/KBJI, atau perhitungan angka kapan saja.",
        );
    }

    let first = words[0];
    let is_salutation = matches!(first, "halo" | "hai" | "hello" | "hi" | "hei")
        || (first == "selamat"
            && words
                .get(1)
                .is_some_and(|&w| matches!(w, "pagi" | "siang" | "sore" | "malam")));

    if is_salutation && words.len() <= 6 {
        return Some(
            "Halo! Saya Allstats AI. Ada indikator statistik BPS, kode KBLI/KBJI, atau perhitungan angka yang ingin Anda tanyakan hari ini?",
        );
    }

    None
}

fn extract_report_topic(query: &str) -> String {
    let low = query.to_lowercase();
    for prefix in [
        "buat laporan singkat tentang ",
        "buat laporan singkat mengenai ",
        "buat laporan tentang ",
        "buat laporan mengenai ",
        "laporan singkat tentang ",
        "laporan singkat ",
        "ringkasan analisis tentang ",
        "ringkasan analisis ",
        "buat laporan ",
    ] {
        if let Some(rest) = low.strip_prefix(prefix) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() && query.len() >= rest.len() {
                return query[query.len() - rest.len()..].trim().to_string();
            }
        }
    }
    query.trim().to_string()
}

fn infer_scheme_filter(
    low_query: &str,
    existing: Option<&MetadataFilter>,
) -> Option<MetadataFilter> {
    if existing.is_some() {
        return None;
    }
    if low_query.contains("kbli") {
        return Some(MetadataFilter {
            scheme: Some("kbli2025".to_string()),
            ..Default::default()
        });
    }
    if low_query.contains("kbji") {
        return Some(MetadataFilter {
            scheme: Some("kbji2026".to_string()),
            ..Default::default()
        });
    }
    None
}

fn has_sufficient_evidence(query: &str, top_doc: &OntologyRecord) -> bool {
    const STOPWORDS: &[&str] = &[
        "apa",
        "arti",
        "definisi",
        "jelaskan",
        "tentang",
        "adalah",
        "yang",
        "dan",
        "di",
        "ke",
        "dari",
        "untuk",
        "pada",
        "dengan",
        "tidak",
        "ada",
        "bukan",
        "berapa",
        "bagaimana",
        "mengapa",
        "tolong",
        "buat",
        "buatkan",
        "sebutkan",
        "dalam",
        "atau",
        "ini",
        "itu",
        "oleh",
        "sebagai",
        "indikator",
        "konsep",
        "metodologi",
        "statistik",
        "data",
        "bps",
    ];
    let raw_tokens: Vec<String> = WordTokenizer::tokenize(query)
        .into_iter()
        .filter(|t| t.len() >= 2)
        .collect();
    if raw_tokens.is_empty() {
        return false;
    }
    let content_tokens: Vec<&str> = raw_tokens
        .iter()
        .map(String::as_str)
        .filter(|t| !STOPWORDS.contains(t))
        .collect();
    let eval_tokens: Vec<&str> = if content_tokens.is_empty() {
        raw_tokens.iter().map(String::as_str).collect()
    } else {
        content_tokens
    };

    let mut doc_tokens: HashSet<String> =
        WordTokenizer::tokenize(&top_doc.text).into_iter().collect();
    if let Some(ref ind) = top_doc.indicator {
        doc_tokens.extend(WordTokenizer::tokenize(ind));
    }
    if let Some(ref code) = top_doc.code {
        doc_tokens.extend(WordTokenizer::tokenize(code));
    }
    if !top_doc.scheme.is_empty() {
        doc_tokens.extend(WordTokenizer::tokenize(&top_doc.scheme));
    }

    let matched = eval_tokens
        .iter()
        .filter(|&&t| doc_tokens.contains(t))
        .count();
    matched > 0 && (matched as f32 / eval_tokens.len() as f32) >= 0.34
}

/// Stateful multi-turn chat session wrapping `StatisticalRagEngine`.
#[derive(Debug, Clone)]
pub struct ChatSession {
    pub history: Vec<ChatMessage>,
    pub active_filter: Option<MetadataFilter>,
}

impl Default for ChatSession {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatSession {
    pub fn new() -> Self {
        Self {
            history: vec![ChatMessage::new(
                ChatRole::System,
                "Allstats AI Statistical RAG Chat (berbasis korpus resmi BPS + kalkulasi deterministik).",
            )],
            active_filter: None,
        }
    }

    pub fn clear(&mut self) {
        self.history.truncate(1);
        self.active_filter = None;
    }

    pub fn set_scheme_filter(&mut self, scheme: Option<String>) {
        match scheme {
            Some(s) if !s.trim().is_empty() => {
                self.active_filter = Some(MetadataFilter {
                    scheme: Some(s),
                    ..Default::default()
                });
            }
            _ => self.active_filter = None,
        }
    }

    pub fn ask(&mut self, engine: &StatisticalRagEngine<'_>, user_msg: &str) -> RagResponse {
        self.history
            .push(ChatMessage::new(ChatRole::User, user_msg));
        let resp = engine.answer(user_msg, self.active_filter.as_ref());
        self.history
            .push(ChatMessage::new(ChatRole::Assistant, resp.answer.clone()));
        resp
    }
}
