mod error;
pub mod json;
mod ops;
mod rng;

pub use error::TensorError;
pub use json::JsonValue;
pub use ops::{broadcast_shape, compute_strides};
pub use rng::SeededRng;

/// Dense row-major (C-contiguous) `f32` tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

impl Tensor {
    /// Creates a contiguous tensor and validates `data.len() == product(shape)`.
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Result<Self, TensorError> {
        let expected = numel_of(&shape);
        if data.len() != expected {
            return Err(TensorError::ShapeMismatch {
                expected,
                actual: data.len(),
            });
        }
        let strides = compute_strides(&shape);
        Ok(Self {
            data,
            shape,
            strides,
        })
    }

    /// Creates a 0-D scalar tensor.
    pub fn scalar(value: f32) -> Self {
        Self {
            data: vec![value],
            shape: Vec::new(),
            strides: Vec::new(),
        }
    }

    /// Creates a tensor filled with zeros.
    pub fn zeros(shape: Vec<usize>) -> Self {
        let len = numel_of(&shape);
        let strides = compute_strides(&shape);
        Self {
            data: vec![0.0; len],
            shape,
            strides,
        }
    }

    /// Creates a tensor filled with ones.
    pub fn ones(shape: Vec<usize>) -> Self {
        let len = numel_of(&shape);
        let strides = compute_strides(&shape);
        Self {
            data: vec![1.0; len],
            shape,
            strides,
        }
    }

    /// Creates a tensor filled with a constant value.
    pub fn full(shape: Vec<usize>, value: f32) -> Self {
        let len = numel_of(&shape);
        let strides = compute_strides(&shape);
        Self {
            data: vec![value; len],
            shape,
            strides,
        }
    }

    /// Creates a tensor from a slice and shape.
    pub fn from_slice(slice: &[f32], shape: Vec<usize>) -> Result<Self, TensorError> {
        Self::new(slice.to_vec(), shape)
    }

    /// Creates a tensor sampled from `N(mean, std^2)`.
    pub fn randn(shape: Vec<usize>, mean: f32, std: f32, rng: &mut SeededRng) -> Self {
        let len = numel_of(&shape);
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            data.push(rng.normal(mean, std));
        }
        let strides = compute_strides(&shape);
        Self {
            data,
            shape,
            strides,
        }
    }

    /// Creates a tensor sampled from `U[low, high)`.
    pub fn uniform(shape: Vec<usize>, low: f32, high: f32, rng: &mut SeededRng) -> Self {
        let len = numel_of(&shape);
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            data.push(rng.uniform(low, high));
        }
        let strides = compute_strides(&shape);
        Self {
            data,
            shape,
            strides,
        }
    }

    /// Number of dimensions (0 for scalar).
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Total number of elements (`1` for 0-D scalar).
    pub fn numel(&self) -> usize {
        numel_of(&self.shape)
    }

    /// Returns true if this tensor is a 0-D scalar.
    pub fn is_scalar(&self) -> bool {
        self.shape.is_empty()
    }

    /// Extracts the single value of a 1-element tensor.
    pub fn item(&self) -> Result<f32, TensorError> {
        if self.data.len() != 1 {
            return Err(TensorError::ShapeMismatch {
                expected: 1,
                actual: self.data.len(),
            });
        }
        Ok(self.data[0])
    }

    /// Serializes tensor `{ "shape": [...], "data": [...] }` to `JsonValue`.
    pub fn to_json(&self) -> JsonValue {
        let shape_arr = self
            .shape
            .iter()
            .map(|&d| JsonValue::Number(d as f64))
            .collect();
        let data_arr = self
            .data
            .iter()
            .map(|&v| JsonValue::Number(v as f64))
            .collect();
        JsonValue::object(vec![
            ("shape", JsonValue::Array(shape_arr)),
            ("data", JsonValue::Array(data_arr)),
        ])
    }

    /// Parses a tensor from `JsonValue` (`{"shape": [...], "data": [...]}`).
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let shape_arr = v
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "tensor json missing array 'shape'".to_string())?;
        let data_arr = v
            .get("data")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "tensor json missing array 'data'".to_string())?;

        let mut shape = Vec::with_capacity(shape_arr.len());
        for s in shape_arr {
            shape.push(
                s.as_usize()
                    .ok_or_else(|| "invalid dimension in tensor shape".to_string())?,
            );
        }
        let mut data = Vec::with_capacity(data_arr.len());
        for x in data_arr {
            data.push(
                x.as_f32()
                    .ok_or_else(|| "invalid float in tensor data".to_string())?,
            );
        }
        Self::new(data, shape).map_err(|e| e.to_string())
    }
}

pub(crate) fn numel_of(shape: &[usize]) -> usize {
    shape.iter().copied().product::<usize>()
}
