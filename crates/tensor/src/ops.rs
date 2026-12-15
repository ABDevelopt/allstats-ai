use crate::{numel_of, Tensor, TensorError};

/// Computes C-contiguous (row-major) strides for `shape`.
pub fn compute_strides(shape: &[usize]) -> Vec<usize> {
    if shape.is_empty() {
        return Vec::new();
    }
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len() - 1).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Computes the NumPy-style broadcasted shape of `a` and `b`.
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>, TensorError> {
    let ndim = a.len().max(b.len());
    let mut out = vec![1; ndim];
    for i in 0..ndim {
        let da = a.len().checked_sub(1 + i).map(|idx| a[idx]).unwrap_or(1);
        let db = b.len().checked_sub(1 + i).map(|idx| b[idx]).unwrap_or(1);
        let dim = if da == db || da == 1 || db == 1 {
            da.max(db)
        } else {
            return Err(TensorError::BroadcastError {
                lhs: a.to_vec(),
                rhs: b.to_vec(),
            });
        };
        out[ndim - 1 - i] = dim;
    }
    Ok(out)
}

fn broadcast_strides(shape: &[usize], strides: &[usize], out_ndim: usize) -> Vec<usize> {
    let offset = out_ndim - shape.len();
    let mut b_strides = vec![0; out_ndim];
    for i in 0..shape.len() {
        b_strides[offset + i] = if shape[i] == 1 { 0 } else { strides[i] };
    }
    b_strides
}

impl Tensor {
    /// Applies a broadcasted binary operation across `self` and `other`.
    pub fn binary_op<F>(&self, other: &Self, op: F) -> Result<Self, TensorError>
    where
        F: Fn(f32, f32) -> f32,
    {
        if self.shape == other.shape {
            let data = self
                .data
                .iter()
                .zip(other.data.iter())
                .map(|(&a, &b)| op(a, b))
                .collect();
            return Self::new(data, self.shape.clone());
        }
        if other.numel() == 1 && self.numel() >= 1 && other.ndim() <= self.ndim() {
            let b = other.data[0];
            let data = self.data.iter().map(|&a| op(a, b)).collect();
            return Self::new(data, self.shape.clone());
        }
        if self.numel() == 1 && other.numel() >= 1 && self.ndim() <= other.ndim() {
            let a = self.data[0];
            let data = other.data.iter().map(|&b| op(a, b)).collect();
            return Self::new(data, other.shape.clone());
        }

        let out_shape = broadcast_shape(&self.shape, &other.shape)?;
        let out_numel = numel_of(&out_shape);
        let out_ndim = out_shape.len();
        let a_strides = broadcast_strides(&self.shape, &self.strides, out_ndim);
        let b_strides = broadcast_strides(&other.shape, &other.strides, out_ndim);

        let mut data = Vec::with_capacity(out_numel);
        let mut coords = vec![0usize; out_ndim];
        for _ in 0..out_numel {
            let mut ia = 0usize;
            let mut ib = 0usize;
            for d in 0..out_ndim {
                ia += coords[d] * a_strides[d];
                ib += coords[d] * b_strides[d];
            }
            data.push(op(self.data[ia], other.data[ib]));

            for d in (0..out_ndim).rev() {
                coords[d] += 1;
                if coords[d] < out_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Self::new(data, out_shape)
    }

    pub fn add(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary_op(other, |a, b| a + b)
    }

    pub fn sub(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary_op(other, |a, b| a - b)
    }

    pub fn mul(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary_op(other, |a, b| a * b)
    }

    pub fn div(&self, other: &Self) -> Result<Self, TensorError> {
        self.binary_op(other, |a, b| a / b)
    }

    /// Applies an element-wise unary function.
    pub fn map<F>(&self, f: F) -> Self
    where
        F: Fn(f32) -> f32,
    {
        Self {
            data: self.data.iter().copied().map(f).collect(),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
        }
    }

    pub fn neg(&self) -> Self {
        self.map(|x| -x)
    }

    pub fn scale(&self, factor: f32) -> Self {
        self.map(|x| x * factor)
    }

    pub fn add_scalar(&self, delta: f32) -> Self {
        self.map(|x| x + delta)
    }

    pub fn exp(&self) -> Self {
        self.map(f32::exp)
    }

    pub fn ln(&self) -> Self {
        self.map(f32::ln)
    }

    pub fn sqrt(&self) -> Self {
        self.map(f32::sqrt)
    }

    pub fn powf(&self, p: f32) -> Self {
        self.map(|x| x.powf(p))
    }

    pub fn abs(&self) -> Self {
        self.map(f32::abs)
    }

    pub fn clamp_min(&self, min_val: f32) -> Self {
        self.map(|x| if x < min_val { min_val } else { x })
    }

    pub fn relu(&self) -> Self {
        self.map(|x| x.max(0.0))
    }

    pub fn sigmoid(&self) -> Self {
        self.map(sigmoid_scalar)
    }

    pub fn tanh(&self) -> Self {
        self.map(f32::tanh)
    }

    /// Tanh approximation of GELU matching `torch.nn.functional.gelu(..., approximate="tanh")`.
    pub fn gelu(&self) -> Self {
        let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
        self.map(|x| {
            let inner = sqrt_2_over_pi * (x + 0.044_715_f32 * x * x * x);
            0.5_f32 * x * (1.0_f32 + inner.tanh())
        })
    }

    /// SiLU / Swish activation: `x * sigmoid(x)`.
    pub fn silu(&self) -> Self {
        self.map(|x| x * sigmoid_scalar(x))
    }

    /// Reshapes into `new_shape`, validating total element count.
    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let target_numel = numel_of(&new_shape);
        if target_numel != self.numel() {
            return Err(TensorError::InvalidReshape {
                from_numel: self.numel(),
                to_shape: new_shape,
            });
        }
        Self::new(self.data.clone(), new_shape)
    }

    /// Swaps `dim0` and `dim1`, returning a fresh contiguous tensor.
    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self, TensorError> {
        let ndim = self.ndim();
        if dim0 >= ndim {
            return Err(TensorError::InvalidAxis { axis: dim0, ndim });
        }
        if dim1 >= ndim {
            return Err(TensorError::InvalidAxis { axis: dim1, ndim });
        }
        if dim0 == dim1 {
            return Ok(self.clone());
        }

        let mut new_shape = self.shape.clone();
        new_shape.swap(dim0, dim1);
        let mut new_strides_map = self.strides.clone();
        new_strides_map.swap(dim0, dim1);

        let total = self.numel();
        let mut out_data = Vec::with_capacity(total);
        let mut coords = vec![0usize; ndim];
        for _ in 0..total {
            let mut src_idx = 0usize;
            for d in 0..ndim {
                src_idx += coords[d] * new_strides_map[d];
            }
            out_data.push(self.data[src_idx]);
            for d in (0..ndim).rev() {
                coords[d] += 1;
                if coords[d] < new_shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        Self::new(out_data, new_shape)
    }

    /// 2D transpose convenience method.
    pub fn t(&self) -> Result<Self, TensorError> {
        if self.ndim() != 2 {
            return Err(TensorError::InvalidShape(format!(
                "Tensor::t() expects 2D tensor, got {}D",
                self.ndim()
            )));
        }
        self.transpose(0, 1)
    }

    /// Swaps the last two dimensions (works for >= 2D tensors).
    pub fn transpose_last_two(&self) -> Result<Self, TensorError> {
        if self.ndim() < 2 {
            return Err(TensorError::InvalidShape(format!(
                "transpose_last_two expects >= 2D tensor, got {}D",
                self.ndim()
            )));
        }
        self.transpose(self.ndim() - 2, self.ndim() - 1)
    }

    /// Matrix multiplication supporting 2D `[M, K] @ [K, N]` and N-D batched `[..., M, K] @ [..., K, N]`
    /// with NumPy-style broadcasting on leading batch dimensions.
    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        if self.ndim() < 2 || other.ndim() < 2 {
            return Err(TensorError::MatmulIncompatible {
                lhs: self.shape.clone(),
                rhs: other.shape.clone(),
            });
        }
        let m = self.shape[self.ndim() - 2];
        let k1 = self.shape[self.ndim() - 1];
        let k2 = other.shape[other.ndim() - 2];
        let n = other.shape[other.ndim() - 1];
        if k1 != k2 {
            return Err(TensorError::MatmulIncompatible {
                lhs: self.shape.clone(),
                rhs: other.shape.clone(),
            });
        }

        let a_batch = &self.shape[..self.ndim() - 2];
        let b_batch = &other.shape[..other.ndim() - 2];
        let out_batch = broadcast_shape(a_batch, b_batch)?;
        let batch_count = numel_of(&out_batch).max(1);

        let mut out_shape = out_batch.clone();
        out_shape.push(m);
        out_shape.push(n);

        let mut out_data = vec![0.0_f32; batch_count * m * n];
        let a_mat_stride = m * k1;
        let b_mat_stride = k1 * n;
        let c_mat_stride = m * n;

        if out_batch.is_empty() {
            matmul_2d_slice(&self.data, &other.data, &mut out_data, m, k1, n);
            return Self::new(out_data, out_shape);
        }

        let a_batch_strides_raw = compute_strides(a_batch);
        let b_batch_strides_raw = compute_strides(b_batch);
        let a_b_strides = broadcast_strides(a_batch, &a_batch_strides_raw, out_batch.len());
        let b_b_strides = broadcast_strides(b_batch, &b_batch_strides_raw, out_batch.len());

        let mut coords = vec![0usize; out_batch.len()];
        for batch_idx in 0..batch_count {
            let mut a_batch_offset = 0usize;
            let mut b_batch_offset = 0usize;
            for d in 0..out_batch.len() {
                a_batch_offset += coords[d] * a_b_strides[d];
                b_batch_offset += coords[d] * b_b_strides[d];
            }
            let a_start = a_batch_offset * a_mat_stride;
            let b_start = b_batch_offset * b_mat_stride;
            let c_start = batch_idx * c_mat_stride;

            matmul_2d_slice(
                &self.data[a_start..a_start + a_mat_stride],
                &other.data[b_start..b_start + b_mat_stride],
                &mut out_data[c_start..c_start + c_mat_stride],
                m,
                k1,
                n,
            );

            for d in (0..out_batch.len()).rev() {
                coords[d] += 1;
                if coords[d] < out_batch[d] {
                    break;
                }
                coords[d] = 0;
            }
        }

        Self::new(out_data, out_shape)
    }

    /// Sums all elements into a 0-D scalar tensor.
    pub fn sum_all(&self) -> Self {
        let sum: f32 = self.data.iter().copied().sum();
        Self::scalar(sum)
    }

    /// Computes arithmetic mean of all elements into a 0-D scalar tensor.
    pub fn mean_all(&self) -> Result<Self, TensorError> {
        let n = self.numel();
        if n == 0 {
            return Err(TensorError::EmptyInput("mean_all"));
        }
        let sum: f32 = self.data.iter().copied().sum();
        Ok(Self::scalar(sum / (n as f32)))
    }

    fn reduce_axis<F>(&self, axis: usize, keepdim: bool, reducer: F) -> Result<Self, TensorError>
    where
        F: Fn(&[f32], usize, usize) -> f32,
    {
        let ndim = self.ndim();
        if axis >= ndim {
            return Err(TensorError::InvalidAxis { axis, ndim });
        }
        let axis_len = self.shape[axis];
        if axis_len == 0 {
            return Err(TensorError::EmptyInput("reduce_axis"));
        }
        let outer: usize = self.shape[..axis].iter().copied().product::<usize>().max(1);
        let inner: usize = self.shape[axis + 1..]
            .iter()
            .copied()
            .product::<usize>()
            .max(1);

        let mut out_shape = Vec::with_capacity(if keepdim { ndim } else { ndim - 1 });
        for (i, &dim) in self.shape.iter().enumerate() {
            if i == axis {
                if keepdim {
                    out_shape.push(1);
                }
            } else {
                out_shape.push(dim);
            }
        }

        let mut out_data = Vec::with_capacity(outer * inner);
        for o in 0..outer {
            let base = o * axis_len * inner;
            for i in 0..inner {
                out_data.push(reducer(&self.data[base + i..], axis_len, inner));
            }
        }
        Self::new(out_data, out_shape)
    }

    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_axis(axis, keepdim, |slice, len, stride| {
            let mut acc = 0.0_f32;
            for k in 0..len {
                acc += slice[k * stride];
            }
            acc
        })
    }

    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_axis(axis, keepdim, |slice, len, stride| {
            let mut acc = 0.0_f32;
            for k in 0..len {
                acc += slice[k * stride];
            }
            acc / (len as f32)
        })
    }

    pub fn var_axis(
        &self,
        axis: usize,
        keepdim: bool,
        unbiased: bool,
    ) -> Result<Self, TensorError> {
        self.reduce_axis(axis, keepdim, |slice, len, stride| {
            let mut mean = 0.0_f32;
            for k in 0..len {
                mean += slice[k * stride];
            }
            mean /= len as f32;
            let mut sq_sum = 0.0_f32;
            for k in 0..len {
                let d = slice[k * stride] - mean;
                sq_sum += d * d;
            }
            let denom = if unbiased && len > 1 {
                (len - 1) as f32
            } else {
                len as f32
            };
            sq_sum / denom
        })
    }

    pub fn max_axis(&self, axis: usize, keepdim: bool) -> Result<Self, TensorError> {
        self.reduce_axis(axis, keepdim, |slice, len, stride| {
            let mut m = f32::NEG_INFINITY;
            for k in 0..len {
                let v = slice[k * stride];
                if v > m {
                    m = v;
                }
            }
            m
        })
    }

    /// Numerically stable softmax along `axis`.
    pub fn softmax(&self, axis: usize) -> Result<Self, TensorError> {
        let max_vals = self.max_axis(axis, true)?;
        let shifted = self.sub(&max_vals)?;
        let exps = shifted.exp();
        let sum_exps = exps.sum_axis(axis, true)?;
        exps.div(&sum_exps)
    }

    /// Numerically stable log-softmax along `axis`.
    pub fn log_softmax(&self, axis: usize) -> Result<Self, TensorError> {
        let max_vals = self.max_axis(axis, true)?;
        let shifted = self.sub(&max_vals)?;
        let sum_exps = shifted.exp().sum_axis(axis, true)?;
        let log_sum_exp = sum_exps.ln();
        shifted.sub(&log_sum_exp)
    }
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Cache-friendly `i-k-j` matrix multiplication `C = A[M, K] @ B[K, N]`.
fn matmul_2d_slice(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k_dim: usize, n: usize) {
    for i in 0..m {
        let a_row = &a[i * k_dim..(i + 1) * k_dim];
        let c_row = &mut c[i * n..(i + 1) * n];
        for (k, &aik) in a_row.iter().enumerate() {
            let b_row = &b[k * n..(k + 1) * n];
            for j in 0..n {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SeededRng;

    #[test]
    fn test_broadcast_and_ops() {
        let a = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b = Tensor::new(vec![10.0, 20.0, 30.0], vec![3]).unwrap();
        let c = a.add(&b).unwrap();
        assert_eq!(c.shape, vec![2, 3]);
        assert_eq!(c.data, vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    }

    #[test]
    fn test_rng_reproducible() {
        let mut r1 = SeededRng::seed_from_u64(42);
        let mut r2 = SeededRng::seed_from_u64(42);
        let t1 = Tensor::randn(vec![4, 5], 0.0, 1.0, &mut r1);
        let t2 = Tensor::randn(vec![4, 5], 0.0, 1.0, &mut r2);
        assert_eq!(t1, t2);
    }

    #[test]
    fn test_error_cases() {
        assert!(Tensor::new(vec![1.0, 2.0], vec![3]).is_err());
        let a = Tensor::zeros(vec![2, 3]);
        let b = Tensor::zeros(vec![4, 2]);
        assert!(a.matmul(&b).is_err());
        assert!(a.sum_axis(5, false).is_err());
    }
}
