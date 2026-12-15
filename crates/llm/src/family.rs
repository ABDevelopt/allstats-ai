use allstats_transformer::TransformerConfig;

/// Generative LLM architecture presets aligned with Roadmap Steps 18 & 20 (p. 11-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmFamily {
    /// Local CPU validation preset (~213K params with vocab=1024).
    Micro,
    /// ~38M-class small language model preset.
    Tiny,
    /// ~104M-class small language model preset.
    Small,
    /// ~310M-class medium language model preset.
    Base,
    /// ~1B long-term aspirational preset.
    Large,
}

impl LlmFamily {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Micro => "Micro",
            Self::Tiny => "Tiny",
            Self::Small => "Small",
            Self::Base => "Base",
            Self::Large => "Large",
        }
    }

    pub fn config(&self, vocab_override: Option<usize>) -> TransformerConfig {
        let mut cfg = match self {
            Self::Micro => TransformerConfig {
                vocab_size: 1_024,
                d_model: 64,
                n_layers: 2,
                n_heads: 4,
                ffn_dim: 128,
                max_seq_len: 64,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            },
            Self::Tiny => TransformerConfig {
                vocab_size: 24_000,
                d_model: 512,
                n_layers: 8,
                n_heads: 8,
                ffn_dim: 1_408,
                max_seq_len: 1_024,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            },
            Self::Small => TransformerConfig {
                vocab_size: 24_000,
                d_model: 768,
                n_layers: 12,
                n_heads: 12,
                ffn_dim: 2_048,
                max_seq_len: 2_048,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            },
            Self::Base => TransformerConfig {
                vocab_size: 32_000,
                d_model: 1_024,
                n_layers: 22,
                n_heads: 16,
                ffn_dim: 2_816,
                max_seq_len: 4_096,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            },
            Self::Large => TransformerConfig {
                vocab_size: 32_000,
                d_model: 2_048,
                n_layers: 24,
                n_heads: 16,
                ffn_dim: 5_504,
                max_seq_len: 4_096,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            },
        };
        if let Some(v) = vocab_override {
            cfg.vocab_size = v;
        }
        cfg
    }
}

/// Exact parameter count of a `TransformerDecoder` (untied `token_emb` + `lm_head`, SwiGLU blocks).
pub fn estimate_decoder_params(cfg: &TransformerConfig) -> usize {
    let emb = cfg.vocab_size * cfg.d_model;
    let lm_head = cfg.d_model * cfg.vocab_size;
    let attn = 4 * cfg.d_model * cfg.d_model;
    let ffn = 3 * cfg.d_model * cfg.ffn_dim;
    let norms_per_block = 2 * cfg.d_model;
    let per_block = attn + ffn + norms_per_block;
    let final_norm = cfg.d_model;
    emb + cfg.n_layers * per_block + final_norm + lm_head
}

/// Compute budget planning estimate using Roadmap p. 12 formulas:
/// `D = N * tokens_per_param`, `FLOPs = 6 * N * D`, `hours = D / throughput / 3600`, `cost = hours * rate`.
#[derive(Debug, Clone)]
pub struct ComputeEstimate {
    pub family_name: String,
    pub params: usize,
    pub tokens_per_param: f64,
    pub training_tokens: f64,
    pub flops: f64,
    pub gpu_hours: f64,
    pub cost_idr: f64,
}

pub fn estimate_compute_budget_for_params(
    family_name: &str,
    params: usize,
    tokens_per_param: f64,
    throughput_tok_s: f64,
    rate_idr_per_hour: f64,
) -> ComputeEstimate {
    let n = params as f64;
    let training_tokens = n * tokens_per_param;
    let flops = 6.0 * n * training_tokens;
    let gpu_hours = training_tokens / throughput_tok_s.max(1.0) / 3_600.0;
    let cost_idr = gpu_hours * rate_idr_per_hour;
    ComputeEstimate {
        family_name: family_name.to_string(),
        params,
        tokens_per_param,
        training_tokens,
        flops,
        gpu_hours,
        cost_idr,
    }
}

pub fn estimate_compute_budget(
    family: LlmFamily,
    vocab_override: Option<usize>,
    tokens_per_param: f64,
    throughput_tok_s: f64,
    rate_idr_per_hour: f64,
) -> ComputeEstimate {
    let cfg = family.config(vocab_override);
    let params = estimate_decoder_params(&cfg);
    estimate_compute_budget_for_params(
        family.name(),
        params,
        tokens_per_param,
        throughput_tok_s,
        rate_idr_per_hour,
    )
}
