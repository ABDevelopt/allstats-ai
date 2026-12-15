use crate::module::Module;
use allstats_tensor::{JsonValue, Tensor};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

pub const CHECKPOINT_FORMAT_VERSION: u32 = 1;

/// Versioned JSON checkpoint storing model parameters and training metadata.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub format_version: u32,
    pub step: usize,
    pub seed: u64,
    pub metadata: JsonValue,
    pub tensors: BTreeMap<String, Tensor>,
}

impl Checkpoint {
    /// Captures all named parameters of `module` into a `Checkpoint`.
    pub fn from_module<M: Module>(module: &M, step: usize, seed: u64, metadata: JsonValue) -> Self {
        let mut tensors = BTreeMap::new();
        for (name, var) in module.named_parameters() {
            tensors.insert(name, var.data());
        }
        Self {
            format_version: CHECKPOINT_FORMAT_VERSION,
            step,
            seed,
            metadata,
            tensors,
        }
    }

    /// Loads stored tensors into `module`, validating version, parameter names, and shapes.
    pub fn load_into<M: Module>(&self, module: &M) -> Result<(), String> {
        if self.format_version != CHECKPOINT_FORMAT_VERSION {
            return Err(format!(
                "unsupported checkpoint format_version {} (expected {})",
                self.format_version, CHECKPOINT_FORMAT_VERSION
            ));
        }
        for (name, var) in module.named_parameters() {
            let Some(saved) = self.tensors.get(&name) else {
                return Err(format!("checkpoint missing parameter '{name}'"));
            };
            let expected_shape = var.shape();
            if saved.shape != expected_shape {
                return Err(format!(
                    "shape mismatch for '{name}': expected {expected_shape:?}, got {:?}",
                    saved.shape
                ));
            }
            var.set_data(saved.clone());
        }
        Ok(())
    }

    pub fn to_json(&self) -> JsonValue {
        let mut tensor_map = BTreeMap::new();
        for (k, t) in &self.tensors {
            tensor_map.insert(k.clone(), t.to_json());
        }
        JsonValue::object(vec![
            (
                "format_version",
                JsonValue::Number(self.format_version as f64),
            ),
            ("step", JsonValue::Number(self.step as f64)),
            ("seed", JsonValue::Number(self.seed as f64)),
            ("metadata", self.metadata.clone()),
            ("tensors", JsonValue::Object(tensor_map)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let format_version = v
            .get("format_version")
            .and_then(JsonValue::as_u32)
            .ok_or_else(|| "checkpoint missing format_version".to_string())?;
        let step = v
            .get("step")
            .and_then(JsonValue::as_usize)
            .ok_or_else(|| "checkpoint missing step".to_string())?;
        let seed = v
            .get("seed")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| "checkpoint missing seed".to_string())?;
        let metadata = v.get("metadata").cloned().unwrap_or(JsonValue::Null);
        let tensors_obj = v
            .get("tensors")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| "checkpoint missing tensors object".to_string())?;
        let mut tensors = BTreeMap::new();
        for (k, tv) in tensors_obj {
            tensors.insert(k.clone(), Tensor::from_json(tv)?);
        }
        Ok(Self {
            format_version,
            step,
            seed,
            metadata,
            tensors,
        })
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create checkpoint dir: {e}"))?;
            }
        }
        let json = self.to_json().to_string_pretty();
        fs::write(path_ref, json).map_err(|e| format!("failed to write checkpoint: {e}"))
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read checkpoint: {e}"))?;
        let parsed = JsonValue::parse(&raw)?;
        Self::from_json(&parsed)
    }
}
