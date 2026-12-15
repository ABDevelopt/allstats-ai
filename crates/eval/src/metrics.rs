use allstats_tensor::JsonValue;

/// Exact 95% Wilson score confidence interval for binomial proportions (`z = 1.96`).
pub fn wilson_ci_95(successes: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 0.0);
    }
    let n = total as f64;
    let p = (successes as f64) / n;
    let z = 1.96_f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * ((p * (1.0 - p) / n) + z2 / (4.0 * n * n)).sqrt();
    (
        (center - half).clamp(0.0, 1.0),
        (center + half).clamp(0.0, 1.0),
    )
}

/// Computes empirical percentile (`0.0..=100.0`) from latency samples in ms.
pub fn percentile_ms(samples: &[f64], pct: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = ((pct / 100.0) * ((sorted.len() - 1) as f64)).round() as usize;
    sorted[rank.min(sorted.len() - 1)]
}

#[derive(Debug, Clone)]
pub struct CategoryResult {
    pub category: String,
    pub metric_name: String,
    pub score: f64,
    pub target: f64,
    pub passed: bool,
    pub sample_size: usize,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub error_notes: Vec<String>,
}

impl CategoryResult {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("category", JsonValue::Str(self.category.clone())),
            ("metric_name", JsonValue::Str(self.metric_name.clone())),
            ("score", JsonValue::Number(self.score)),
            ("target", JsonValue::Number(self.target)),
            ("passed", JsonValue::Bool(self.passed)),
            ("sample_size", JsonValue::Number(self.sample_size as f64)),
            ("ci95_low", JsonValue::Number(self.ci95_low)),
            ("ci95_high", JsonValue::Number(self.ci95_high)),
            ("p50_ms", JsonValue::Number(self.p50_ms)),
            ("p95_ms", JsonValue::Number(self.p95_ms)),
            (
                "error_notes",
                JsonValue::Array(
                    self.error_notes
                        .iter()
                        .map(|s| JsonValue::Str(s.clone()))
                        .collect(),
                ),
            ),
        ])
    }
}

#[derive(Debug, Clone)]
pub struct BenchmarkSuiteReport {
    pub categories: Vec<CategoryResult>,
    pub summary_passed: usize,
    pub summary_total: usize,
    pub total_elapsed_ms: f64,
}

impl BenchmarkSuiteReport {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            (
                "summary_passed",
                JsonValue::Number(self.summary_passed as f64),
            ),
            (
                "summary_total",
                JsonValue::Number(self.summary_total as f64),
            ),
            ("total_elapsed_ms", JsonValue::Number(self.total_elapsed_ms)),
            (
                "categories",
                JsonValue::Array(
                    self.categories
                        .iter()
                        .map(CategoryResult::to_json)
                        .collect(),
                ),
            ),
        ])
    }

    pub fn to_markdown(&self) -> String {
        let mut out = String::from(
            "| Category | Metric | Score | Target | Pass | N | 95% CI | p50 (ms) | p95 (ms) |\n\
             |----------|--------|------:|-------:|:----:|--:|--------|---------:|---------:|\n",
        );
        for c in &self.categories {
            out.push_str(&format!(
                "| {:<15} | {:<14} | {:>5.1}% | {:>5.1}% | {:<4} | {:>2} | [{:.1}%, {:.1}%] | {:>8.2} | {:>8.2} |\n",
                c.category,
                c.metric_name,
                c.score * 100.0,
                c.target * 100.0,
                if c.passed { "PASS" } else { "MISS" },
                c.sample_size,
                c.ci95_low * 100.0,
                c.ci95_high * 100.0,
                c.p50_ms,
                c.p95_ms
            ));
        }
        out.push_str(&format!(
            "\nSummary: {}/{} categories met target thresholds in {:.2} ms.\n",
            self.summary_passed, self.summary_total, self.total_elapsed_ms
        ));
        out
    }
}
