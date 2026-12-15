use allstats_transformer::TransformerConfig;

/// Encoder model family presets aligned with Roadmap Step 12 (p. 9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingFamily {
    /// CPU validation preset (~200K params with vocab=1024).
    Micro,
    /// ~7M target pipeline validation preset.
    Tiny,
    /// ~20M practical target model preset.
    Small,
    /// ~110M long-term target preset.
    Base,
}

impl EmbeddingFamily {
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
                vocab_size: 16_000,
                d_model: 256,
                n_layers: 4,
                n_heads: 4,
                ffn_dim: 1_024,
                max_seq_len: 256,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            },
            Self::Small => TransformerConfig {
                vocab_size: 24_000,
                d_model: 384,
                n_layers: 6,
                n_heads: 6,
                ffn_dim: 1_536,
                max_seq_len: 512,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            },
            Self::Base => TransformerConfig {
                vocab_size: 32_000,
                d_model: 768,
                n_layers: 12,
                n_heads: 12,
                ffn_dim: 3_072,
                max_seq_len: 512,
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

/// Exact parameter count of a `TransformerEncoder` built from `cfg`.
pub fn estimate_encoder_params(cfg: &TransformerConfig) -> usize {
    let emb = cfg.vocab_size * cfg.d_model;
    let attn = 4 * cfg.d_model * cfg.d_model; // wq, wk, wv, wo (no bias)
    let ffn = 3 * cfg.d_model * cfg.ffn_dim; // w_gate, w_up, w_down (SwiGLU, no bias)
    let norms_per_block = 2 * cfg.d_model;
    let per_block = attn + ffn + norms_per_block;
    let final_norm = cfg.d_model;
    emb + cfg.n_layers * per_block + final_norm
}
