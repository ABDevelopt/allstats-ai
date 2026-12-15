use allstats_embedding::{
    rrf_fuse, Bm25Index, ContextReranker, DenseRetriever, MetadataFilter, RerankedHit,
};
use allstats_tensor::JsonValue;
use allstats_tokenizer::BpeTokenizer;
use allstats_transformer::TransformerEncoder;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct ToolCall {
    pub tool: String,
    pub args: JsonValue,
}

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub tool: String,
    pub ok: bool,
    pub summary: String,
    pub data: JsonValue,
    pub citations: Vec<String>,
}

/// Allowlisted, schema-validated statistical tool executor (zero jitter, deterministic `f64`).
pub struct ToolRegistry<'a> {
    pub bm25: &'a Bm25Index,
    pub dense: Option<(&'a TransformerEncoder, &'a BpeTokenizer)>,
}

impl<'a> ToolRegistry<'a> {
    pub fn new(
        bm25: &'a Bm25Index,
        dense: Option<(&'a TransformerEncoder, &'a BpeTokenizer)>,
    ) -> Self {
        Self { bm25, dense }
    }

    pub fn allowed_tools() -> &'static [&'static str] {
        &[
            "search_statistics",
            "get_indicator",
            "get_classification",
            "calculate_growth",
            "calculate_percentage",
            "statistical_test",
            "generate_report",
        ]
    }

    pub fn execute(&self, call: &ToolCall) -> ToolResult {
        match call.tool.as_str() {
            "search_statistics" | "get_indicator" => self.exec_search(&call.tool, &call.args, None),
            "get_classification" => {
                let scheme_hint = call
                    .args
                    .get("scheme")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("kbli2025");
                self.exec_search("get_classification", &call.args, Some(scheme_hint))
            }
            "calculate_growth" => exec_calculate_growth(&call.args),
            "calculate_percentage" => exec_calculate_percentage(&call.args),
            "statistical_test" => exec_statistical_test(&call.args),
            "generate_report" => self.exec_generate_report(&call.args),
            other => ToolResult {
                tool: other.to_string(),
                ok: false,
                summary: format!(
                    "Tool '{other}' tidak diizinkan. Gunakan salah satu dari: {:?}",
                    Self::allowed_tools()
                ),
                data: JsonValue::Null,
                citations: Vec::new(),
            },
        }
    }

    pub fn search_hits(
        &self,
        query: &str,
        filter: Option<&MetadataFilter>,
        top_k: usize,
    ) -> Vec<RerankedHit> {
        let sparse = self.bm25.search(query, filter, 40);
        let candidates = if let Some((enc, tok)) = self.dense {
            let cand_ids: Vec<usize> = sparse.iter().map(|h| h.doc_idx).collect();
            let dense_hits =
                DenseRetriever::score_candidates(enc, tok, query, &cand_ids, self.bm25.records())
                    .unwrap_or_default();
            rrf_fuse(&[(&sparse, 1.0), (&dense_hits, 0.35)], 60.0, 25)
        } else {
            sparse
        };
        ContextReranker.rerank(query, &candidates, self.bm25.records(), top_k)
    }

    fn exec_search(
        &self,
        tool_name: &str,
        args: &JsonValue,
        forced_scheme: Option<&str>,
    ) -> ToolResult {
        let Some(query) = args.get("query").and_then(JsonValue::as_str) else {
            return err_result(tool_name, "Argumen wajib 'query' (string) tidak ditemukan.");
        };
        if query.trim().is_empty() {
            return err_result(tool_name, "Argumen 'query' tidak boleh kosong.");
        }
        let top_k = args
            .get("top_k")
            .and_then(JsonValue::as_usize)
            .unwrap_or(5)
            .clamp(1, 10);

        let filter = MetadataFilter {
            scheme: forced_scheme.map(str::to_string).or_else(|| {
                args.get("scheme")
                    .and_then(JsonValue::as_str)
                    .map(str::to_string)
            }),
            topic: args
                .get("topic")
                .and_then(JsonValue::as_str)
                .map(str::to_string),
            code_prefix: args
                .get("code_prefix")
                .and_then(JsonValue::as_str)
                .map(str::to_string),
            license_status: None,
        };
        let has_filter =
            filter.scheme.is_some() || filter.topic.is_some() || filter.code_prefix.is_some();

        let hits = self.search_hits(query, if has_filter { Some(&filter) } else { None }, top_k);
        let mut citations = Vec::with_capacity(hits.len());
        let mut hit_json = Vec::with_capacity(hits.len());
        for h in &hits {
            citations.push(h.document_id.clone());
            hit_json.push(JsonValue::object(vec![
                ("document_id", JsonValue::Str(h.document_id.clone())),
                ("score", JsonValue::Number(h.score as f64)),
                ("scheme", JsonValue::Str(h.scheme.clone())),
                (
                    "code",
                    h.code
                        .as_ref()
                        .map(|c| JsonValue::Str(c.clone()))
                        .unwrap_or(JsonValue::Null),
                ),
                ("source", JsonValue::Str(h.source.clone())),
                ("text_preview", JsonValue::Str(h.text_preview.clone())),
            ]));
        }

        let summary = if hits.is_empty() {
            format!("Tidak ditemukan bukti resmi untuk '{query}'.")
        } else {
            format!(
                "Ditemukan {} rujukan resmi untuk '{query}' (teratas: [{}]).",
                hits.len(),
                hits[0].document_id
            )
        };

        ToolResult {
            tool: tool_name.to_string(),
            ok: true,
            summary,
            data: JsonValue::object(vec![("hits", JsonValue::Array(hit_json))]),
            citations,
        }
    }

    fn exec_generate_report(&self, args: &JsonValue) -> ToolResult {
        let Some(topic) = args.get("topic").and_then(JsonValue::as_str) else {
            return err_result(
                "generate_report",
                "Argumen wajib 'topic' (string) tidak ditemukan.",
            );
        };
        let hits = self.search_hits(topic, None, 3);
        if hits.is_empty() {
            return ToolResult {
                tool: "generate_report".to_string(),
                ok: true,
                summary: format!(
                    "Bukti resmi untuk topik '{topic}' tidak mencukupi untuk menyusun laporan."
                ),
                data: JsonValue::Null,
                citations: Vec::new(),
            };
        }

        let mut citations = Vec::new();
        let mut unique_cites = HashSet::new();
        let mut report =
            format!("### Ringkasan Statistik: {topic}\n\n**Fakta Sumber Resmi (Tersitasi):**\n");
        for h in &hits {
            let full_text = &self.bm25.get(h.doc_idx).text;
            let snippet: String = full_text.chars().take(240).collect();
            let code_info = h
                .code
                .as_deref()
                .map(|c| format!(", kode {c}"))
                .unwrap_or_default();
            report.push_str(&format!(
                "- [{}] ({}{code_info}, sumber: {}): {}\n",
                h.document_id, h.scheme, h.source, snippet
            ));
            if unique_cites.insert(h.document_id.clone()) {
                citations.push(h.document_id.clone());
            }
        }
        report.push_str("\n**Catatan Analisis:**\n");
        report.push_str(
            "Ringkasan di atas merujuk langsung pada metadata & definisi resmi BPS tanpa menambahkan angka lapangan yang tidak tersedia pada sumber.",
        );

        ToolResult {
            tool: "generate_report".to_string(),
            ok: true,
            summary: report.clone(),
            data: JsonValue::object(vec![("markdown", JsonValue::Str(report))]),
            citations,
        }
    }
}

fn exec_calculate_growth(args: &JsonValue) -> ToolResult {
    let Some(prev) = args.get("previous").and_then(JsonValue::as_f64) else {
        return err_result(
            "calculate_growth",
            "Argumen 'previous' (number) wajib diisi.",
        );
    };
    let Some(curr) = args.get("current").and_then(JsonValue::as_f64) else {
        return err_result(
            "calculate_growth",
            "Argumen 'current' (number) wajib diisi.",
        );
    };
    if !prev.is_finite() || !curr.is_finite() || prev == 0.0 {
        return err_result(
            "calculate_growth",
            "Nilai 'previous' harus finite dan tidak boleh 0 untuk menghitung pertumbuhan relatif.",
        );
    }

    let abs_change = curr - prev;
    let pct_growth = (abs_change / prev) * 100.0;
    let unit = args
        .get("unit")
        .and_then(JsonValue::as_str)
        .unwrap_or("satuan");

    let mut entries = vec![
        ("previous", JsonValue::Number(prev)),
        ("current", JsonValue::Number(curr)),
        ("abs_change", JsonValue::Number(abs_change)),
        ("pct_growth", JsonValue::Number(pct_growth)),
        ("unit", JsonValue::Str(unit.to_string())),
    ];

    let cagr_note = if let Some(periods) = args.get("periods").and_then(JsonValue::as_f64) {
        if periods.is_finite() && periods > 0.0 && prev > 0.0 && curr > 0.0 {
            let cagr = ((curr / prev).powf(1.0 / periods) - 1.0) * 100.0;
            entries.push(("cagr_pct", JsonValue::Number(cagr)));
            format!(" | CAGR ({periods} periode): {cagr:.4}%/periode")
        } else {
            String::new()
        }
    } else {
        String::new()
    };

    let sign = if abs_change >= 0.0 { "+" } else { "" };
    let summary = format!(
        "Kalkulasi deterministik pertumbuhan ({prev} -> {curr} {unit}): perubahan absolut {sign}{abs_change:.4} {unit}, laju pertumbuhan {sign}{pct_growth:.4}%{cagr_note}."
    );

    ToolResult {
        tool: "calculate_growth".to_string(),
        ok: true,
        summary,
        data: JsonValue::object(entries),
        citations: Vec::new(),
    }
}

fn exec_calculate_percentage(args: &JsonValue) -> ToolResult {
    let Some(part) = args.get("part").and_then(JsonValue::as_f64) else {
        return err_result(
            "calculate_percentage",
            "Argumen 'part' (number) wajib diisi.",
        );
    };
    let Some(total) = args.get("total").and_then(JsonValue::as_f64) else {
        return err_result(
            "calculate_percentage",
            "Argumen 'total' (number) wajib diisi.",
        );
    };
    if !part.is_finite() || !total.is_finite() || total == 0.0 {
        return err_result(
            "calculate_percentage",
            "Nilai 'total' harus finite dan tidak boleh 0.",
        );
    }

    let ratio = part / total;
    let pct = ratio * 100.0;
    let label = args
        .get("label")
        .and_then(JsonValue::as_str)
        .unwrap_or("proporsi");
    let summary = format!(
        "Kalkulasi deterministik {label} ({part} / {total}): rasio = {ratio:.6}, persentase = {pct:.4}%."
    );

    ToolResult {
        tool: "calculate_percentage".to_string(),
        ok: true,
        summary,
        data: JsonValue::object(vec![
            ("part", JsonValue::Number(part)),
            ("total", JsonValue::Number(total)),
            ("ratio", JsonValue::Number(ratio)),
            ("percentage", JsonValue::Number(pct)),
        ]),
        citations: Vec::new(),
    }
}

fn exec_statistical_test(args: &JsonValue) -> ToolResult {
    let Some(arr_a) = args.get("values").and_then(JsonValue::as_array) else {
        return err_result(
            "statistical_test",
            "Argumen 'values' (array of numbers) wajib diisi.",
        );
    };
    let mut vals_a = Vec::with_capacity(arr_a.len());
    for item in arr_a {
        let Some(v) = item.as_f64().filter(|x| x.is_finite()) else {
            return err_result(
                "statistical_test",
                "Semua elemen 'values' harus angka finite.",
            );
        };
        vals_a.push(v);
    }
    if vals_a.len() < 2 {
        return err_result(
            "statistical_test",
            "Minimal 2 pengamatan diperlukan untuk varians dan uji statistik.",
        );
    }

    let desc_a = descriptive(&vals_a);
    let mut entries = vec![
        ("n", JsonValue::Number(desc_a.n as f64)),
        ("mean", JsonValue::Number(desc_a.mean)),
        ("median", JsonValue::Number(desc_a.median)),
        ("sample_var", JsonValue::Number(desc_a.var)),
        ("sample_std", JsonValue::Number(desc_a.std)),
        ("min", JsonValue::Number(desc_a.min)),
        ("max", JsonValue::Number(desc_a.max)),
    ];

    let mut summary = format!(
        "Statistik deskriptif (n={}): mean = {:.4}, median = {:.4}, std sampel = {:.4} (min = {:.4}, max = {:.4}).",
        desc_a.n, desc_a.mean, desc_a.median, desc_a.std, desc_a.min, desc_a.max
    );

    if let Some(arr_b) = args.get("values_b").and_then(JsonValue::as_array) {
        let mut vals_b = Vec::with_capacity(arr_b.len());
        for item in arr_b {
            let Some(v) = item.as_f64().filter(|x| x.is_finite()) else {
                return err_result(
                    "statistical_test",
                    "Semua elemen 'values_b' harus angka finite.",
                );
            };
            vals_b.push(v);
        }
        if vals_b.len() < 2 {
            return err_result(
                "statistical_test",
                "Kelompok 'values_b' minimal memiliki 2 pengamatan.",
            );
        }
        let desc_b = descriptive(&vals_b);
        let se_sq = (desc_a.var / (desc_a.n as f64)) + (desc_b.var / (desc_b.n as f64));
        if se_sq <= 0.0 {
            return err_result(
                "statistical_test",
                "Asumsi varians tidak terpenuhi: kedua kelompok memiliki varians 0 (konstan).",
            );
        }
        let t_stat = (desc_a.mean - desc_b.mean) / se_sq.sqrt();
        let num = se_sq * se_sq;
        let den = ((desc_a.var / (desc_a.n as f64)).powi(2) / ((desc_a.n - 1) as f64))
            + ((desc_b.var / (desc_b.n as f64)).powi(2) / ((desc_b.n - 1) as f64));
        let df = num / den;
        entries.push(("welch_t", JsonValue::Number(t_stat)));
        entries.push(("welch_df", JsonValue::Number(df)));
        summary.push_str(&format!(
            " Uji-t Welch dua sampel (mean_b={:.4}, n_b={}): t = {:.4}, df = {:.2}.",
            desc_b.mean, desc_b.n, t_stat, df
        ));

        if vals_a.len() == vals_b.len() && desc_a.std > 0.0 && desc_b.std > 0.0 {
            let cov: f64 = vals_a
                .iter()
                .zip(vals_b.iter())
                .map(|(a, b)| (a - desc_a.mean) * (b - desc_b.mean))
                .sum::<f64>()
                / ((vals_a.len() - 1) as f64);
            let r = cov / (desc_a.std * desc_b.std);
            entries.push(("pearson_r", JsonValue::Number(r)));
            summary.push_str(&format!(" Korelasi Pearson r = {r:.4}."));
        }
    }

    ToolResult {
        tool: "statistical_test".to_string(),
        ok: true,
        summary,
        data: JsonValue::object(entries),
        citations: Vec::new(),
    }
}

struct DescStats {
    n: usize,
    mean: f64,
    median: f64,
    var: f64,
    std: f64,
    min: f64,
    max: f64,
}

fn descriptive(vals: &[f64]) -> DescStats {
    let n = vals.len();
    let mean = vals.iter().sum::<f64>() / (n as f64);
    let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / ((n - 1) as f64);
    let std = var.sqrt();
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = if n.is_multiple_of(2) {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    } else {
        sorted[n / 2]
    };
    DescStats {
        n,
        mean,
        median,
        var,
        std,
        min: sorted[0],
        max: sorted[n - 1],
    }
}

fn err_result(tool: &str, msg: &str) -> ToolResult {
    ToolResult {
        tool: tool.to_string(),
        ok: false,
        summary: msg.to_string(),
        data: JsonValue::Null,
        citations: Vec::new(),
    }
}
