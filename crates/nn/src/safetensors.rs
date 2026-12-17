//! Native Pure Rust `.safetensors` binary format reader and writer (`F32`).
//!
//! Layout matches the HuggingFace safetensors specification:
//! `[8-byte LE u64 header_len][UTF-8 JSON header][raw little-endian tensor bytes]`

use allstats_tensor::{JsonValue, Tensor};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Saves named `f32` tensors and string metadata to a `.safetensors` file.
pub fn save_safetensors<P: AsRef<Path>>(
    path: P,
    tensors: &BTreeMap<String, Tensor>,
    metadata: &BTreeMap<String, String>,
) -> Result<(), String> {
    let path_ref = path.as_ref();
    if let Some(parent) = path_ref.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create safetensors dir: {e}"))?;
        }
    }

    let mut header_map = BTreeMap::new();
    if !metadata.is_empty() {
        let mut meta_map = BTreeMap::new();
        for (k, v) in metadata {
            meta_map.insert(k.clone(), JsonValue::Str(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), JsonValue::Object(meta_map));
    }

    let mut raw_bytes: Vec<u8> = Vec::new();
    for (name, tensor) in tensors {
        if name == "__metadata__" {
            return Err("tensor name cannot be '__metadata__'".to_string());
        }
        let start = raw_bytes.len();
        raw_bytes.reserve(tensor.data.len() * 4);
        for &val in &tensor.data {
            raw_bytes.extend_from_slice(&val.to_le_bytes());
        }
        let end = raw_bytes.len();

        let shape_json: Vec<JsonValue> = tensor
            .shape
            .iter()
            .map(|&d| JsonValue::Number(d as f64))
            .collect();
        let entry = JsonValue::object(vec![
            ("dtype", JsonValue::Str("F32".to_string())),
            ("shape", JsonValue::Array(shape_json)),
            (
                "data_offsets",
                JsonValue::Array(vec![
                    JsonValue::Number(start as f64),
                    JsonValue::Number(end as f64),
                ]),
            ),
        ]);
        header_map.insert(name.clone(), entry);
    }

    let header_json = JsonValue::Object(header_map).to_string_compact();
    let header_bytes = header_json.as_bytes();
    let header_len = header_bytes.len() as u64;

    let mut out = Vec::with_capacity(8 + header_bytes.len() + raw_bytes.len());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(header_bytes);
    out.extend_from_slice(&raw_bytes);

    fs::write(path_ref, out).map_err(|e| format!("failed to write safetensors: {e}"))
}

/// Byte-slice descriptor of one `F32` tensor inside a `.safetensors` payload buffer.
#[derive(Debug, Clone)]
pub struct SafetensorsTensorView {
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// Decoded tensor views (`[start, end)` relative to `&bytes[data_offset..]`) and `__metadata__`.
pub type SafetensorsHeaderIndex = (
    usize,
    BTreeMap<String, SafetensorsTensorView>,
    BTreeMap<String, String>,
);

/// Parses `.safetensors` header, `__metadata__`, and bounds-checked tensor byte ranges without allocating `Vec<f32>`.
pub fn parse_safetensors_header(bytes: &[u8]) -> Result<SafetensorsHeaderIndex, String> {
    if bytes.len() < 8 {
        return Err("invalid safetensors file: smaller than 8-byte header length".to_string());
    }

    let mut len_buf = [0u8; 8];
    len_buf.copy_from_slice(&bytes[..8]);
    let header_len = usize::try_from(u64::from_le_bytes(len_buf))
        .map_err(|_| "safetensors header length exceeds usize".to_string())?;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| "safetensors header length overflow".to_string())?;
    if header_end > bytes.len() {
        return Err(format!(
            "safetensors header length {header_len} exceeds file size {}",
            bytes.len()
        ));
    }

    let header_str = std::str::from_utf8(&bytes[8..header_end])
        .map_err(|e| format!("safetensors header is not valid UTF-8: {e}"))?;
    let root = JsonValue::parse(header_str)?;
    let obj = root
        .as_object()
        .ok_or_else(|| "safetensors header must be a JSON object".to_string())?;

    let data_len = bytes.len() - header_end;
    let mut metadata = BTreeMap::new();
    if let Some(meta_val) = obj.get("__metadata__") {
        let meta_obj = meta_val
            .as_object()
            .ok_or_else(|| "__metadata__ must be a JSON object".to_string())?;
        for (k, v) in meta_obj {
            let s = v
                .as_str()
                .ok_or_else(|| format!("__metadata__['{k}'] must be a string"))?;
            metadata.insert(k.clone(), s.to_string());
        }
    }

    let mut views = BTreeMap::new();
    for (name, val) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = val
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("tensor '{name}' missing dtype"))?;
        if dtype != "F32" {
            return Err(format!(
                "unsupported dtype '{dtype}' for tensor '{name}' (expected 'F32')"
            ));
        }

        let shape_arr = val
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| format!("tensor '{name}' missing shape array"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut numel = 1usize;
        for d_val in shape_arr {
            let d = d_val
                .as_usize()
                .ok_or_else(|| format!("invalid dimension in shape for '{name}'"))?;
            numel = numel
                .checked_mul(d)
                .ok_or_else(|| format!("shape overflow for '{name}'"))?;
            shape.push(d);
        }

        let offsets = val
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor '{name}' data_offsets must have length 2"));
        }
        let start = offsets[0]
            .as_usize()
            .ok_or_else(|| format!("invalid start offset for '{name}'"))?;
        let end = offsets[1]
            .as_usize()
            .ok_or_else(|| format!("invalid end offset for '{name}'"))?;
        if start > end || end > data_len {
            return Err(format!(
                "out-of-bounds offsets [{start}, {end}] for '{name}' (data len {data_len})"
            ));
        }
        let expected_bytes = numel
            .checked_mul(4)
            .ok_or_else(|| format!("byte length overflow for '{name}'"))?;
        if end - start != expected_bytes {
            return Err(format!(
                "byte length mismatch for '{name}': got {}, expected {expected_bytes}",
                end - start
            ));
        }
        views.insert(name.clone(), SafetensorsTensorView { shape, start, end });
    }

    Ok((header_end, views, metadata))
}

/// Decoded tensors and string `__metadata__` map loaded from a `.safetensors` file.
pub type LoadedSafetensors = (BTreeMap<String, Tensor>, BTreeMap<String, String>);

/// Loads `F32` tensors and `__metadata__` from a `.safetensors` file with strict bounds checking.
pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<LoadedSafetensors, String> {
    let bytes = fs::read(path.as_ref()).map_err(|e| format!("failed to read safetensors: {e}"))?;
    let (header_end, views, metadata) = parse_safetensors_header(&bytes)?;
    let data_buf = &bytes[header_end..];

    let mut tensors = BTreeMap::new();
    for (name, view) in views {
        let slice = &data_buf[view.start..view.end];
        let mut floats = Vec::with_capacity((view.end - view.start) / 4);
        let (chunks, _) = slice.as_chunks::<4>();
        for &chunk in chunks {
            floats.push(f32::from_le_bytes(chunk));
        }
        let tensor = Tensor::new(floats, view.shape).map_err(|e| format!("{e}"))?;
        tensors.insert(name, tensor);
    }

    Ok((tensors, metadata))
}
