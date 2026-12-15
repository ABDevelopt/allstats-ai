use allstats_nn::Linear;
use allstats_tensor::{Tensor, TensorError};

/// Symmetric per-column INT8 quantized 2D weight matrix `[rows, cols]`.
#[derive(Debug, Clone)]
pub struct QuantizedMatrixInt8 {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

impl QuantizedMatrixInt8 {
    /// Quantizes a 2D `f32` tensor `[rows, cols]` column-wise into `i8` (`[-127, 127]`).
    pub fn from_tensor(t: &Tensor) -> Result<Self, TensorError> {
        if t.ndim() != 2 {
            return Err(TensorError::InvalidShape(format!(
                "QuantizedMatrixInt8 expects 2D tensor, got {:?}",
                t.shape
            )));
        }
        let (rows, cols) = (t.shape[0], t.shape[1]);
        let mut scales = vec![0.0_f32; cols];
        for j in 0..cols {
            let mut max_abs = 0.0_f32;
            for i in 0..rows {
                let v = t.data[i * cols + j].abs();
                if v > max_abs {
                    max_abs = v;
                }
            }
            scales[j] = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        }

        let mut data = vec![0i8; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let q = (t.data[i * cols + j] / scales[j])
                    .round()
                    .clamp(-127.0, 127.0);
                data[i * cols + j] = q as i8;
            }
        }
        Ok(Self {
            data,
            scales,
            rows,
            cols,
        })
    }

    pub fn dequantize(&self) -> Tensor {
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[i * self.cols + j] = (self.data[i * self.cols + j] as f32) * self.scales[j];
            }
        }
        Tensor::new(out, vec![self.rows, self.cols]).expect("dequantize shape")
    }

    /// Computes `a [M, rows] @ self [rows, cols] -> Vec<f32> [M * cols]` directly from INT8 weights.
    pub fn matmul_rows(&self, a: &[f32], m: usize) -> Result<Vec<f32>, TensorError> {
        if a.len() != m * self.rows {
            return Err(TensorError::MatmulIncompatible {
                lhs: vec![m, a.len() / m.max(1)],
                rhs: vec![self.rows, self.cols],
            });
        }
        let mut out = vec![0.0_f32; m * self.cols];
        for i in 0..m {
            let a_row = &a[i * self.rows..(i + 1) * self.rows];
            let c_row = &mut out[i * self.cols..(i + 1) * self.cols];
            for (k, &aik) in a_row.iter().enumerate() {
                let w_row = &self.data[k * self.cols..(k + 1) * self.cols];
                for j in 0..self.cols {
                    c_row[j] += aik * (w_row[j] as f32);
                }
            }
            for j in 0..self.cols {
                c_row[j] *= self.scales[j];
            }
        }
        Ok(out)
    }

    /// Computes `lhs [M, rows] @ self [rows, cols] -> [M, cols]` directly from INT8 weights.
    pub fn matmul_f32_lhs(&self, lhs: &Tensor) -> Result<Tensor, TensorError> {
        if lhs.ndim() != 2 || lhs.shape[1] != self.rows {
            return Err(TensorError::MatmulIncompatible {
                lhs: lhs.shape.clone(),
                rhs: vec![self.rows, self.cols],
            });
        }
        let out = self.matmul_rows(&lhs.data, lhs.shape[0])?;
        Tensor::new(out, vec![lhs.shape[0], self.cols])
    }

    pub fn byte_size(&self) -> usize {
        self.data.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    pub fn f32_byte_size(&self) -> usize {
        self.rows * self.cols * std::mem::size_of::<f32>()
    }

    pub fn compression_ratio(&self) -> f32 {
        (self.f32_byte_size() as f32) / (self.byte_size().max(1) as f32)
    }
}

/// INT8-quantized Linear inference layer (`y = x @ W_q + b`).
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    pub weight: QuantizedMatrixInt8,
    pub bias: Option<Vec<f32>>,
}

impl QuantizedLinear {
    pub fn from_linear(layer: &Linear) -> Result<Self, TensorError> {
        let w = QuantizedMatrixInt8::from_tensor(&layer.weight.data())?;
        let bias = layer.bias.as_ref().map(|b| b.data().data);
        Ok(Self { weight: w, bias })
    }

    pub fn forward_2d(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        let mut out = self.weight.matmul_f32_lhs(x)?;
        if let Some(ref b) = self.bias {
            let cols = self.weight.cols;
            let rows = out.shape[0];
            for r in 0..rows {
                for c in 0..cols {
                    out.data[r * cols + c] += b[c];
                }
            }
        }
        Ok(out)
    }
}

/// Computes `(mse, max_abs_diff, cosine_similarity)` between original and approximated tensors.
pub fn quantization_error(orig: &Tensor, approx: &Tensor) -> (f32, f32, f32) {
    assert_eq!(orig.data.len(), approx.data.len());
    let mut sq_err = 0.0_f64;
    let mut max_abs = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;

    for (&a, &b) in orig.data.iter().zip(approx.data.iter()) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        sq_err += (d as f64) * (d as f64);
        dot += (a as f64) * (b as f64);
        na += (a as f64) * (a as f64);
        nb += (b as f64) * (b as f64);
    }
    let mse = (sq_err / (orig.data.len().max(1) as f64)) as f32;
    let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
    let cos = (dot / denom) as f32;
    (mse, max_abs, cos)
}
