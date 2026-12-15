use allstats_tensor::JsonValue;

/// Architecture hyperparameters for `TransformerEncoder` and `TransformerDecoder`.
#[derive(Debug, Clone)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 || self.d_model == 0 || self.n_layers == 0 || self.n_heads == 0 {
            return Err("vocab_size, d_model, n_layers, and n_heads must be > 0".to_string());
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            ));
        }
        let head_dim = self.d_model / self.n_heads;
        if !head_dim.is_multiple_of(2) {
            return Err(format!("head_dim ({head_dim}) must be even for RoPE"));
        }
        if self.ffn_dim == 0 || self.max_seq_len == 0 {
            return Err("ffn_dim and max_seq_len must be > 0".to_string());
        }
        Ok(())
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("vocab_size", JsonValue::Number(self.vocab_size as f64)),
            ("d_model", JsonValue::Number(self.d_model as f64)),
            ("n_layers", JsonValue::Number(self.n_layers as f64)),
            ("n_heads", JsonValue::Number(self.n_heads as f64)),
            ("ffn_dim", JsonValue::Number(self.ffn_dim as f64)),
            ("max_seq_len", JsonValue::Number(self.max_seq_len as f64)),
            ("rope_base", JsonValue::Number(self.rope_base as f64)),
            ("rms_eps", JsonValue::Number(self.rms_eps as f64)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let cfg = Self {
            vocab_size: v
                .get("vocab_size")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "TransformerConfig missing vocab_size".to_string())?,
            d_model: v
                .get("d_model")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "TransformerConfig missing d_model".to_string())?,
            n_layers: v
                .get("n_layers")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "TransformerConfig missing n_layers".to_string())?,
            n_heads: v
                .get("n_heads")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "TransformerConfig missing n_heads".to_string())?,
            ffn_dim: v
                .get("ffn_dim")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "TransformerConfig missing ffn_dim".to_string())?,
            max_seq_len: v
                .get("max_seq_len")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "TransformerConfig missing max_seq_len".to_string())?,
            rope_base: v
                .get("rope_base")
                .and_then(JsonValue::as_f32)
                .unwrap_or(10_000.0),
            rms_eps: v.get("rms_eps").and_then(JsonValue::as_f32).unwrap_or(1e-5),
        };
        cfg.validate()?;
        Ok(cfg)
    }
}
