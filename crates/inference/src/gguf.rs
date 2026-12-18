use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use allstats_autograd::precompute_rope_freqs;
use allstats_llm::{format_chat_messages, ChatMessage, ChatRole};
use allstats_tensor::TensorError;
use allstats_tokenizer::GgufTokenizer;
use allstats_transformer::TransformerConfig;

use crate::quant::{dequantize_ggml_row, ggml_row_bytes, ggml_type_name, QuantizedMatrixInt8};
use crate::quant_decoder::{QuantizedBlock, QuantizedDecoder};

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const MAX_GGUF_PRECOMPUTE_CTX: usize = 16_384;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::I8(v) if v >= 0 => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::I16(v) if v >= 0 => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I64(v) if v >= 0 => usize::try_from(v as u64).ok(),
            _ => None,
        }
    }

    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::U8(v) => Some(v as i32),
            Self::I8(v) => Some(v as i32),
            Self::U16(v) => Some(v as i32),
            Self::I16(v) => Some(v as i32),
            Self::U32(v) => i32::try_from(v).ok(),
            Self::I32(v) => Some(v),
            Self::U64(v) => i32::try_from(v).ok(),
            Self::I64(v) => i32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl GgufTensorInfo {
    pub fn byte_len(&self) -> Result<usize, TensorError> {
        if self.dims.is_empty() {
            return Err(TensorError::InvalidShape(format!(
                "GGUF tensor '{}' has 0 dimensions",
                self.name
            )));
        }
        let ne0 = self.dims[0] as usize;
        let row_bytes = ggml_row_bytes(self.ggml_type, ne0).map_err(TensorError::InvalidShape)?;
        let n_rows = self.dims[1..]
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| {
                TensorError::InvalidShape(format!("GGUF tensor '{}' shape overflow", self.name))
            })?;
        row_bytes.checked_mul(n_rows).ok_or_else(|| {
            TensorError::InvalidShape(format!("GGUF tensor '{}' byte size overflow", self.name))
        })
    }
}

#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

impl GgufHeader {
    pub fn parse<R: Read + Seek>(reader: &mut R) -> Result<Self, TensorError> {
        let mut magic = [0u8; 4];
        read_exact_io(reader, &mut magic)?;
        if magic != GGUF_MAGIC {
            return Err(TensorError::InvalidShape(
                "File bukan GGUF valid (magic header tidak cocok)".to_string(),
            ));
        }

        let version = read_u32(reader)?;
        if !matches!(version, 2 | 3) {
            return Err(TensorError::InvalidShape(format!(
                "Versi GGUF {version} tidak didukung (hanya mendukung v2 dan v3)"
            )));
        }

        let tensor_count = read_u64(reader)?;
        let kv_count = read_u64(reader)?;

        let mut metadata = HashMap::with_capacity(kv_count.min(4096) as usize);
        for _ in 0..kv_count {
            let key = read_gguf_string(reader)?;
            let vtype = read_u32(reader)?;
            let val = read_gguf_value(reader, vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(4096) as usize);
        for _ in 0..tensor_count {
            let name = read_gguf_string(reader)?;
            let n_dims = read_u32(reader)? as usize;
            if n_dims == 0 || n_dims > 8 {
                return Err(TensorError::InvalidShape(format!(
                    "GGUF tensor '{name}' memiliki n_dims tidak valid: {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(reader)?);
            }
            let ggml_type = read_u32(reader)?;
            let offset = read_u64(reader)?;
            tensors.insert(
                name.clone(),
                GgufTensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_usize)
            .map(|v| (v as u64).max(1))
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let pos = reader.stream_position().map_err(io_err)?;
        let rem = pos % alignment;
        let data_offset = if rem == 0 {
            pos
        } else {
            pos + (alignment - rem)
        };

        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo, TensorError> {
        self.tensors.get(name).ok_or_else(|| {
            TensorError::InvalidShape(format!("Tensor GGUF wajib tidak ditemukan: {name}"))
        })
    }

    pub fn read_tensor_bytes<R: Read + Seek>(
        &self,
        reader: &mut R,
        name: &str,
    ) -> Result<(&GgufTensorInfo, Vec<u8>), TensorError> {
        let info = self.tensor_info(name)?;
        let byte_len = info.byte_len()?;
        let abs_offset = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| TensorError::InvalidShape(format!("Offset overflow untuk {name}")))?;
        reader.seek(SeekFrom::Start(abs_offset)).map_err(io_err)?;
        let mut buf = vec![0u8; byte_len];
        read_exact_io(reader, &mut buf)?;
        Ok((info, buf))
    }

    pub fn read_tensor_f32<R: Read + Seek>(
        &self,
        reader: &mut R,
        name: &str,
    ) -> Result<(Vec<u64>, Vec<f32>), TensorError> {
        let (info, raw) = self.read_tensor_bytes(reader, name)?;
        let ne0 = info.dims[0] as usize;
        let row_bytes = ggml_row_bytes(info.ggml_type, ne0).map_err(TensorError::InvalidShape)?;
        let n_rows = info.dims[1..]
            .iter()
            .fold(1usize, |acc, &d| acc * (d as usize));
        let mut out = vec![0.0_f32; ne0 * n_rows];
        for r in 0..n_rows {
            let src = &raw[r * row_bytes..(r + 1) * row_bytes];
            let dst = &mut out[r * ne0..(r + 1) * ne0];
            dequantize_ggml_row(info.ggml_type, src, dst).map_err(TensorError::InvalidShape)?;
        }
        Ok((info.dims.clone(), out))
    }

    pub fn read_matrix_q8<R: Read + Seek>(
        &self,
        reader: &mut R,
        name: &str,
        expected_in: usize,
        expected_out: usize,
    ) -> Result<QuantizedMatrixInt8, TensorError> {
        let (info, raw) = self.read_tensor_bytes(reader, name)?;
        if info.dims.len() != 2 {
            return Err(TensorError::InvalidShape(format!(
                "GGUF matrix '{name}' harus 2D, dapat {:?}",
                info.dims
            )));
        }
        let ne0 = info.dims[0] as usize;
        let ne1 = info.dims[1] as usize;
        if ne0 != expected_in || ne1 != expected_out {
            return Err(TensorError::InvalidShape(format!(
                "GGUF matrix '{name}' shape mismatch: expected [ne0={expected_in}, ne1={expected_out}], got [ne0={ne0}, ne1={ne1}]"
            )));
        }
        QuantizedMatrixInt8::from_gguf_bytes(info.ggml_type, &raw, ne0, ne1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatPromptStyle {
    ChatMl,
    Llama3,
    DeepSeek,
    Llama2,
    Allstats,
}

impl ChatPromptStyle {
    pub fn name(self) -> &'static str {
        match self {
            Self::ChatMl => "chatml",
            Self::Llama3 => "llama3",
            Self::DeepSeek => "deepseek",
            Self::Llama2 => "llama2",
            Self::Allstats => "allstats",
        }
    }

    pub fn add_bos_prefix(self) -> bool {
        matches!(self, Self::Llama2 | Self::Allstats)
    }

    pub fn stop_strings(self) -> &'static [&'static str] {
        match self {
            Self::ChatMl => &["<|im_end|>", "<|endoftext|>", "<|im_start|>"],
            Self::Llama3 => &["<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>"],
            Self::DeepSeek => &[
                "<｜end▁of▁sentence｜>",
                "<｜User｜>",
                "<|endoftext|>",
                "<|im_end|>",
            ],
            Self::Llama2 => &["</s>", "[INST]"],
            Self::Allstats => &["<|end|>", "<|user|>", "<|system|>"],
        }
    }

    pub fn format_prompt(self, history: &[ChatMessage]) -> String {
        match self {
            Self::ChatMl => {
                let mut out = String::new();
                for msg in history {
                    out.push_str("<|im_start|>");
                    out.push_str(role_name(&msg.role));
                    out.push('\n');
                    out.push_str(msg.content.trim());
                    out.push_str("<|im_end|>\n");
                }
                out.push_str("<|im_start|>assistant\n");
                out
            }
            Self::Llama3 => {
                let mut out = String::from("<|begin_of_text|>");
                for msg in history {
                    out.push_str("<|start_header_id|>");
                    out.push_str(role_name(&msg.role));
                    out.push_str("<|end_header_id|>\n\n");
                    out.push_str(msg.content.trim());
                    out.push_str("<|eot_id|>");
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                out
            }
            Self::DeepSeek => {
                let mut out = String::from("<｜begin▁of▁sentence｜>");
                for msg in history {
                    match msg.role {
                        ChatRole::System => {
                            out.push_str(msg.content.trim());
                            out.push('\n');
                        }
                        ChatRole::User => {
                            out.push_str("<｜User｜>");
                            out.push_str(msg.content.trim());
                        }
                        ChatRole::Assistant | ChatRole::Tool => {
                            out.push_str("<｜Assistant｜>");
                            out.push_str(msg.content.trim());
                            out.push_str("<｜end▁of▁sentence｜>");
                        }
                    }
                }
                out.push_str("<｜Assistant｜>");
                out
            }
            Self::Llama2 => {
                let mut out = String::new();
                let mut sys_buf: Option<&str> = None;
                for msg in history {
                    match msg.role {
                        ChatRole::System => sys_buf = Some(msg.content.trim()),
                        ChatRole::User => {
                            out.push_str("[INST] ");
                            if let Some(sys) = sys_buf.take() {
                                out.push_str("<<SYS>>\n");
                                out.push_str(sys);
                                out.push_str("\n<</SYS>>\n\n");
                            }
                            out.push_str(msg.content.trim());
                            out.push_str(" [/INST]");
                        }
                        ChatRole::Assistant | ChatRole::Tool => {
                            out.push(' ');
                            out.push_str(msg.content.trim());
                            out.push_str(" </s>");
                        }
                    }
                }
                out
            }
            Self::Allstats => {
                let mut out = format_chat_messages(history);
                out.push_str("<|assistant|>\n");
                out
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufModelInfo {
    pub architecture: String,
    pub model_name: String,
    pub chat_style: ChatPromptStyle,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub max_seq_len: usize,
    pub rope_neox: bool,
    pub emb_ggml_type: &'static str,
}

/// Stream-loads a dense GGUF v2/v3 transformer model directly into a `QuantizedDecoder`
/// and native `GgufTokenizer` using pure Rust (`std` only).
pub fn load_gguf_bundle<P: AsRef<Path>>(
    path: P,
) -> Result<(QuantizedDecoder, GgufTokenizer, GgufModelInfo), TensorError> {
    let file = File::open(path.as_ref()).map_err(io_err)?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    load_gguf_bundle_from_reader(&mut reader)
}

pub fn load_gguf_bundle_from_reader<R: Read + Seek>(
    reader: &mut R,
) -> Result<(QuantizedDecoder, GgufTokenizer, GgufModelInfo), TensorError> {
    let header = GgufHeader::parse(reader)?;
    let arch = header
        .metadata
        .get("general.architecture")
        .and_then(GgufValue::as_str)
        .ok_or_else(|| {
            TensorError::InvalidShape("GGUF tidak memiliki general.architecture".to_string())
        })?
        .to_string();
    let model_name = header
        .metadata
        .get("general.name")
        .and_then(GgufValue::as_str)
        .unwrap_or(&arch)
        .to_string();

    let tokenizer = build_tokenizer_from_metadata(&header.metadata)?;
    let chat_template = header
        .metadata
        .get("tokenizer.chat_template")
        .and_then(GgufValue::as_str)
        .unwrap_or("");
    let chat_style = detect_chat_style(&arch, chat_template, &tokenizer);

    let n_layers = meta_usize(&header.metadata, &arch, "block_count")?;
    let d_model = meta_usize(&header.metadata, &arch, "embedding_length")?;
    let n_heads = meta_usize(&header.metadata, &arch, "attention.head_count")?;
    let n_kv_heads =
        meta_usize_opt(&header.metadata, &arch, "attention.head_count_kv").unwrap_or(n_heads);
    let ffn_dim = meta_usize(&header.metadata, &arch, "feed_forward_length")?;
    let raw_ctx = meta_usize_opt(&header.metadata, &arch, "context_length").unwrap_or(4096);
    let max_seq_len = raw_ctx.clamp(16, MAX_GGUF_PRECOMPUTE_CTX);
    let rope_base = meta_f32_opt(&header.metadata, &arch, "rope.freq_base").unwrap_or(10000.0);
    let rms_eps =
        meta_f32_opt(&header.metadata, &arch, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6);

    let q_info = header.tensor_info("blk.0.attn_q.weight")?;
    let inferred_head_dim = if q_info.dims.len() == 2 && n_heads > 0 {
        (q_info.dims[1] as usize) / n_heads
    } else {
        d_model / n_heads
    };
    let head_dim = meta_usize_opt(&header.metadata, &arch, "attention.key_length")
        .unwrap_or(inferred_head_dim);

    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(TensorError::InvalidShape(format!(
            "head_dim harus genap positif, dapat {head_dim}"
        )));
    }
    if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(TensorError::InvalidShape(format!(
            "n_heads ({n_heads}) harus habis dibagi n_kv_heads ({n_kv_heads})"
        )));
    }

    let rope_neox = matches!(
        arch.as_str(),
        "qwen2" | "qwen3" | "qwen2moe" | "gemma" | "gemma2" | "phi3" | "starcoder2" | "stablelm"
    );

    let emb_type_name = ggml_type_name(header.tensor_info("token_embd.weight")?.ggml_type);
    let (emb_dims, token_emb) = header.read_tensor_f32(reader, "token_embd.weight")?;
    if emb_dims.len() != 2 || emb_dims[0] as usize != d_model {
        return Err(TensorError::InvalidShape(format!(
            "Bentuk token_embd.weight tidak cocok d_model={d_model}: {:?}",
            emb_dims
        )));
    }
    let vocab_size = emb_dims[1] as usize;

    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let mut blocks = Vec::with_capacity(n_layers);

    for layer in 0..n_layers {
        let norm1_gamma = header
            .read_tensor_f32(reader, &format!("blk.{layer}.attn_norm.weight"))?
            .1;
        let wq = header.read_matrix_q8(
            reader,
            &format!("blk.{layer}.attn_q.weight"),
            d_model,
            q_dim,
        )?;
        let wk = header.read_matrix_q8(
            reader,
            &format!("blk.{layer}.attn_k.weight"),
            d_model,
            kv_dim,
        )?;
        let wv = header.read_matrix_q8(
            reader,
            &format!("blk.{layer}.attn_v.weight"),
            d_model,
            kv_dim,
        )?;
        let wo = header.read_matrix_q8(
            reader,
            &format!("blk.{layer}.attn_output.weight"),
            q_dim,
            d_model,
        )?;

        let bq = read_optional_f32(reader, &header, &format!("blk.{layer}.attn_q.bias"))?;
        let bk = read_optional_f32(reader, &header, &format!("blk.{layer}.attn_k.bias"))?;
        let bv = read_optional_f32(reader, &header, &format!("blk.{layer}.attn_v.bias"))?;
        let q_norm_gamma =
            read_optional_f32(reader, &header, &format!("blk.{layer}.attn_q_norm.weight"))?;
        let k_norm_gamma =
            read_optional_f32(reader, &header, &format!("blk.{layer}.attn_k_norm.weight"))?;

        let norm2_gamma = header
            .read_tensor_f32(reader, &format!("blk.{layer}.ffn_norm.weight"))?
            .1;
        let w_gate = header.read_matrix_q8(
            reader,
            &format!("blk.{layer}.ffn_gate.weight"),
            d_model,
            ffn_dim,
        )?;
        let w_up = header.read_matrix_q8(
            reader,
            &format!("blk.{layer}.ffn_up.weight"),
            d_model,
            ffn_dim,
        )?;
        let w_down = header.read_matrix_q8(
            reader,
            &format!("blk.{layer}.ffn_down.weight"),
            ffn_dim,
            d_model,
        )?;

        blocks.push(QuantizedBlock {
            norm1_gamma,
            wq,
            wk,
            wv,
            wo,
            bq,
            bk,
            bv,
            q_norm_gamma,
            k_norm_gamma,
            norm2_gamma,
            w_gate,
            w_up,
            w_down,
        });
    }

    let final_norm_gamma = header.read_tensor_f32(reader, "output_norm.weight")?.1;
    let lm_head_name = if header.tensors.contains_key("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let lm_head = header.read_matrix_q8(reader, lm_head_name, d_model, vocab_size)?;

    let cfg = TransformerConfig {
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        ffn_dim,
        max_seq_len,
        rope_base,
        rms_eps,
    };
    cfg.validate().map_err(TensorError::InvalidShape)?;
    let (cos, sin) = precompute_rope_freqs(max_seq_len, head_dim, rope_base);

    let decoder = QuantizedDecoder {
        config: cfg,
        n_kv_heads,
        head_dim,
        rope_neox,
        bos_token_id: tokenizer.bos_id.unwrap_or(0),
        eos_token_id: tokenizer.eos_id.unwrap_or(0),
        token_emb,
        blocks,
        final_norm_gamma,
        lm_head,
        cos,
        sin,
    };

    let info = GgufModelInfo {
        architecture: arch,
        model_name,
        chat_style,
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        n_kv_heads,
        head_dim,
        ffn_dim,
        max_seq_len,
        rope_neox,
        emb_ggml_type: emb_type_name,
    };

    Ok((decoder, tokenizer, info))
}

fn role_name(role: &ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

fn read_optional_f32<R: Read + Seek>(
    reader: &mut R,
    header: &GgufHeader,
    name: &str,
) -> Result<Option<Vec<f32>>, TensorError> {
    if !header.tensors.contains_key(name) {
        return Ok(None);
    }
    Ok(Some(header.read_tensor_f32(reader, name)?.1))
}

fn detect_chat_style(arch: &str, template: &str, tok: &GgufTokenizer) -> ChatPromptStyle {
    if tok.token_id("<|im_start|>").is_some() || template.contains("<|im_start|>") {
        return ChatPromptStyle::ChatMl;
    }
    if tok.token_id("<|start_header_id|>").is_some() || template.contains("<|start_header_id|>") {
        return ChatPromptStyle::Llama3;
    }
    if tok.token_id("<｜Assistant｜>").is_some() || template.contains("<｜Assistant｜>") {
        return ChatPromptStyle::DeepSeek;
    }
    if tok.token_id("<|assistant|>").is_some() {
        return ChatPromptStyle::Allstats;
    }
    if template.contains("[INST]") || matches!(arch, "llama" | "mistral") {
        return ChatPromptStyle::Llama2;
    }
    ChatPromptStyle::ChatMl
}

fn build_tokenizer_from_metadata(
    meta: &HashMap<String, GgufValue>,
) -> Result<GgufTokenizer, TensorError> {
    let model_name = meta
        .get("tokenizer.ggml.model")
        .and_then(GgufValue::as_str)
        .unwrap_or("gpt2")
        .to_string();
    let pre_tokenizer = meta
        .get("tokenizer.ggml.pre")
        .and_then(GgufValue::as_str)
        .unwrap_or("")
        .to_string();

    let tokens = meta
        .get("tokenizer.ggml.tokens")
        .and_then(GgufValue::as_array)
        .ok_or_else(|| {
            TensorError::InvalidShape("GGUF tidak memiliki tokenizer.ggml.tokens".to_string())
        })?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_string)
                .ok_or_else(|| TensorError::InvalidShape("Elemen tokens bukan string".to_string()))
        })
        .collect::<Result<Vec<String>, TensorError>>()?;

    let scores = meta
        .get("tokenizer.ggml.scores")
        .and_then(GgufValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(GgufValue::as_f32)
                .collect::<Vec<f32>>()
        })
        .unwrap_or_default();

    let token_types = meta
        .get("tokenizer.ggml.token_type")
        .and_then(GgufValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(GgufValue::as_i32)
                .collect::<Vec<i32>>()
        })
        .unwrap_or_default();

    let merges = meta
        .get("tokenizer.ggml.merges")
        .and_then(GgufValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect::<Vec<String>>()
        })
        .unwrap_or_default();

    let bos_id = meta
        .get("tokenizer.ggml.bos_token_id")
        .and_then(GgufValue::as_usize);
    let eos_id = meta
        .get("tokenizer.ggml.eos_token_id")
        .and_then(GgufValue::as_usize);
    let unk_id = meta
        .get("tokenizer.ggml.unknown_token_id")
        .and_then(GgufValue::as_usize);
    let pad_id = meta
        .get("tokenizer.ggml.padding_token_id")
        .and_then(GgufValue::as_usize);
    let add_bos = meta
        .get("tokenizer.ggml.add_bos_token")
        .and_then(GgufValue::as_bool);
    let add_eos = meta
        .get("tokenizer.ggml.add_eos_token")
        .and_then(GgufValue::as_bool);
    let add_space_prefix = meta
        .get("tokenizer.ggml.add_space_prefix")
        .and_then(GgufValue::as_bool);

    GgufTokenizer::from_gguf_metadata(
        model_name,
        pre_tokenizer,
        tokens,
        scores,
        token_types,
        merges,
        bos_id,
        eos_id,
        unk_id,
        pad_id,
        add_bos,
        add_eos,
        add_space_prefix,
    )
    .map_err(TensorError::InvalidShape)
}

fn meta_usize_opt(meta: &HashMap<String, GgufValue>, arch: &str, suffix: &str) -> Option<usize> {
    meta.get(&format!("{arch}.{suffix}"))
        .and_then(GgufValue::as_usize)
}

fn meta_usize(
    meta: &HashMap<String, GgufValue>,
    arch: &str,
    suffix: &str,
) -> Result<usize, TensorError> {
    let key = format!("{arch}.{suffix}");
    meta.get(&key)
        .and_then(GgufValue::as_usize)
        .ok_or_else(|| TensorError::InvalidShape(format!("Metadata GGUF '{key}' tidak ditemukan")))
}

fn meta_f32_opt(meta: &HashMap<String, GgufValue>, arch: &str, suffix: &str) -> Option<f32> {
    meta.get(&format!("{arch}.{suffix}"))
        .and_then(GgufValue::as_f32)
}

fn io_err(err: std::io::Error) -> TensorError {
    TensorError::InvalidShape(format!("GGUF IO error: {err}"))
}

fn read_exact_io<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<(), TensorError> {
    reader.read_exact(buf).map_err(io_err)
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, TensorError> {
    let mut b = [0u8; 1];
    read_exact_io(r, &mut b)?;
    Ok(b[0])
}

fn read_i8<R: Read>(r: &mut R) -> Result<i8, TensorError> {
    Ok(read_u8(r)? as i8)
}

fn read_u16<R: Read>(r: &mut R) -> Result<u16, TensorError> {
    let mut b = [0u8; 2];
    read_exact_io(r, &mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_i16<R: Read>(r: &mut R) -> Result<i16, TensorError> {
    let mut b = [0u8; 2];
    read_exact_io(r, &mut b)?;
    Ok(i16::from_le_bytes(b))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, TensorError> {
    let mut b = [0u8; 4];
    read_exact_io(r, &mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> Result<i32, TensorError> {
    let mut b = [0u8; 4];
    read_exact_io(r, &mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32, TensorError> {
    let mut b = [0u8; 4];
    read_exact_io(r, &mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64, TensorError> {
    let mut b = [0u8; 8];
    read_exact_io(r, &mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> Result<i64, TensorError> {
    let mut b = [0u8; 8];
    read_exact_io(r, &mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_f64<R: Read>(r: &mut R) -> Result<f64, TensorError> {
    let mut b = [0u8; 8];
    read_exact_io(r, &mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String, TensorError> {
    let len = read_u64(r)? as usize;
    let mut bytes = vec![0u8; len];
    read_exact_io(r, &mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn read_gguf_value<R: Read>(r: &mut R, vtype: u32) -> Result<GgufValue, TensorError> {
    match vtype {
        0 => Ok(GgufValue::U8(read_u8(r)?)),
        1 => Ok(GgufValue::I8(read_i8(r)?)),
        2 => Ok(GgufValue::U16(read_u16(r)?)),
        3 => Ok(GgufValue::I16(read_i16(r)?)),
        4 => Ok(GgufValue::U32(read_u32(r)?)),
        5 => Ok(GgufValue::I32(read_i32(r)?)),
        6 => Ok(GgufValue::F32(read_f32(r)?)),
        7 => Ok(GgufValue::Bool(read_u8(r)? != 0)),
        8 => Ok(GgufValue::Str(read_gguf_string(r)?)),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            let mut items = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                items.push(read_gguf_value(r, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(r)?)),
        11 => Ok(GgufValue::I64(read_i64(r)?)),
        12 => Ok(GgufValue::F64(read_f64(r)?)),
        other => Err(TensorError::InvalidShape(format!(
            "Tipe nilai metadata GGUF tidak dikenal: {other}"
        ))),
    }
}
