use crate::pool::parallel_for;
use allstats_nn::Linear;
use allstats_tensor::{Tensor, TensorError};

/// Symmetric per-column INT8 quantized 2D weight matrix logically `[rows, cols]`,
/// stored transposed as `[cols, rows]` so each output column dot product is contiguous in memory.
#[derive(Debug, Clone)]
pub struct QuantizedMatrixInt8 {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_avx2(a: &[f32], w: &[i8]) -> f32 {
    use std::arch::x86_64::*;

    let len = a.len();
    let a_ptr = a.as_ptr();
    let w_ptr = w.as_ptr();

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let mut k = 0usize;
    while k + 32 <= len {
        let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            w_ptr.add(k) as *const __m128i
        )));
        let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            w_ptr.add(k + 8) as *const __m128i
        )));
        let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            w_ptr.add(k + 16) as *const __m128i
        )));
        let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            w_ptr.add(k + 24) as *const __m128i
        )));

        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(k)), w0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(k + 8)), w1, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(k + 16)), w2, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(k + 24)), w3, acc3);
        k += 32;
    }

    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    while k + 8 <= len {
        let wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            w_ptr.add(k) as *const __m128i
        )));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(k)), wv, acc0);
        k += 8;
    }

    let hi128 = _mm256_extractf128_ps(acc0, 1);
    let lo128 = _mm256_castps256_ps128(acc0);
    let sum128 = _mm_add_ps(lo128, hi128);
    let mut tmp = [0.0_f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), sum128);
    let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];

    while k < len {
        sum += *a_ptr.add(k) * (*w_ptr.add(k) as f32);
        k += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_x4_avx2(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], w: &[i8]) -> [f32; 4] {
    use std::arch::x86_64::*;

    let len = w.len();
    let p0 = a0.as_ptr();
    let p1 = a1.as_ptr();
    let p2 = a2.as_ptr();
    let p3 = a3.as_ptr();
    let pw = w.as_ptr();

    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();

    let mut k = 0usize;
    while k + 8 <= len {
        let wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            pw.add(k) as *const __m128i
        )));
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(k)), wv, s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(k)), wv, s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(k)), wv, s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(k)), wv, s3);
        k += 8;
    }

    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let mut tmp = [0.0_f32; 4];
        _mm_storeu_ps(tmp.as_mut_ptr(), s);
        tmp[0] + tmp[1] + tmp[2] + tmp[3]
    };

    let mut r0 = hsum(s0);
    let mut r1 = hsum(s1);
    let mut r2 = hsum(s2);
    let mut r3 = hsum(s3);
    while k < len {
        let wv = *pw.add(k) as f32;
        r0 += *p0.add(k) * wv;
        r1 += *p1.add(k) * wv;
        r2 += *p2.add(k) * wv;
        r3 += *p3.add(k) * wv;
        k += 1;
    }
    [r0, r1, r2, r3]
}

#[inline]
fn dot_f32_i8(a: &[f32], w: &[i8]) -> f32 {
    debug_assert_eq!(a.len(), w.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: length matches (`a.len() == w.len()`) and AVX2+FMA verified at runtime.
            return unsafe { dot_f32_i8_avx2(a, w) };
        }
    }

    let mut acc = [0.0_f32; 8];
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (w_chunks, w_rem) = w.as_chunks::<8>();
    for (ac, wc) in a_chunks.iter().zip(w_chunks.iter()) {
        for idx in 0..8 {
            acc[idx] += ac[idx] * (wc[idx] as f32);
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&av, &wv) in a_rem.iter().zip(w_rem.iter()) {
        sum += av * (wv as f32);
    }
    sum
}

#[inline]
fn dot_f32_i8_x4(a0: &[f32], a1: &[f32], a2: &[f32], a3: &[f32], w: &[i8]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_i8_x4_avx2(a0, a1, a2, a3, w) };
        }
    }
    [
        dot_f32_i8(a0, w),
        dot_f32_i8(a1, w),
        dot_f32_i8(a2, w),
        dot_f32_i8(a3, w),
    ]
}

impl QuantizedMatrixInt8 {
    /// Quantizes row-major `f32` slice `[rows, cols]` into transposed `[cols, rows]` INT8 layout.
    pub fn from_f32_slice(slice: &[f32], rows: usize, cols: usize) -> Result<Self, TensorError> {
        if slice.len() != rows * cols {
            return Err(TensorError::InvalidShape(format!(
                "QuantizedMatrixInt8 slice length {} != {} * {}",
                slice.len(),
                rows,
                cols
            )));
        }

        let mut max_abs = vec![0.0_f32; cols];
        for r in 0..rows {
            let row = &slice[r * cols..(r + 1) * cols];
            for (j, &v) in row.iter().enumerate() {
                let av = v.abs();
                if av > max_abs[j] {
                    max_abs[j] = av;
                }
            }
        }

        let mut scales = vec![1.0_f32; cols];
        let mut inv_scales = vec![1.0_f32; cols];
        for j in 0..cols {
            if max_abs[j] > 0.0 {
                let sc = max_abs[j] / 127.0;
                scales[j] = sc;
                inv_scales[j] = 1.0 / sc;
            }
        }

        let mut data = vec![0i8; rows * cols];
        // Tiled transpose keeps both row-major source reads and column-major destination writes cache-local.
        const TILE: usize = 64;
        for i0 in (0..rows).step_by(TILE) {
            let i_end = (i0 + TILE).min(rows);
            for j0 in (0..cols).step_by(TILE) {
                let j_end = (j0 + TILE).min(cols);
                for i in i0..i_end {
                    let row = &slice[i * cols..(i + 1) * cols];
                    for j in j0..j_end {
                        let q = (row[j] * inv_scales[j]).round().clamp(-127.0, 127.0);
                        data[j * rows + i] = q as i8;
                    }
                }
            }
        }

        Ok(Self {
            data,
            scales,
            rows,
            cols,
        })
    }

    /// Quantizes little-endian `F32` raw bytes `[rows, cols]` directly without an intermediate `Vec<f32>`.
    pub fn from_le_bytes(bytes: &[u8], rows: usize, cols: usize) -> Result<Self, TensorError> {
        let expected = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                TensorError::InvalidShape("QuantizedMatrixInt8 byte overflow".to_string())
            })?;
        if bytes.len() != expected {
            return Err(TensorError::InvalidShape(format!(
                "QuantizedMatrixInt8 LE bytes length {} != expected {}",
                bytes.len(),
                expected
            )));
        }

        let (chunks, _) = bytes.as_chunks::<4>();
        let mut max_abs = vec![0.0_f32; cols];
        for r in 0..rows {
            let row = &chunks[r * cols..(r + 1) * cols];
            for (j, &c) in row.iter().enumerate() {
                let av = f32::from_le_bytes(c).abs();
                if av > max_abs[j] {
                    max_abs[j] = av;
                }
            }
        }

        let mut scales = vec![1.0_f32; cols];
        let mut inv_scales = vec![1.0_f32; cols];
        for j in 0..cols {
            if max_abs[j] > 0.0 {
                let sc = max_abs[j] / 127.0;
                scales[j] = sc;
                inv_scales[j] = 1.0 / sc;
            }
        }

        let mut data = vec![0i8; rows * cols];
        const TILE: usize = 64;
        for i0 in (0..rows).step_by(TILE) {
            let i_end = (i0 + TILE).min(rows);
            for j0 in (0..cols).step_by(TILE) {
                let j_end = (j0 + TILE).min(cols);
                for i in i0..i_end {
                    let row = &chunks[i * cols..(i + 1) * cols];
                    for j in j0..j_end {
                        let v = f32::from_le_bytes(row[j]);
                        let q = (v * inv_scales[j]).round().clamp(-127.0, 127.0);
                        data[j * rows + i] = q as i8;
                    }
                }
            }
        }

        Ok(Self {
            data,
            scales,
            rows,
            cols,
        })
    }

    /// Quantizes a 2D `f32` tensor `[rows, cols]` column-wise into `i8` (`[-127, 127]`).
    pub fn from_tensor(t: &Tensor) -> Result<Self, TensorError> {
        if t.ndim() != 2 {
            return Err(TensorError::InvalidShape(format!(
                "QuantizedMatrixInt8 expects 2D tensor, got {:?}",
                t.shape
            )));
        }
        Self::from_f32_slice(&t.data, t.shape[0], t.shape[1])
    }

    pub fn dequantize(&self) -> Tensor {
        let mut out = vec![0.0_f32; self.rows * self.cols];
        for j in 0..self.cols {
            let sc = self.scales[j];
            let col = &self.data[j * self.rows..(j + 1) * self.rows];
            for (i, &q) in col.iter().enumerate() {
                out[i * self.cols + j] = (q as f32) * sc;
            }
        }
        Tensor::new(out, vec![self.rows, self.cols]).expect("dequantize shape")
    }

    /// Writes `a [M, rows] @ self [rows, cols]` into preallocated `out [M * cols]`.
    pub fn matmul_rows_into(
        &self,
        a: &[f32],
        m: usize,
        out: &mut [f32],
    ) -> Result<(), TensorError> {
        if a.len() != m * self.rows || out.len() != m * self.cols {
            return Err(TensorError::MatmulIncompatible {
                lhs: vec![m, a.len() / m.max(1)],
                rhs: vec![self.rows, self.cols],
            });
        }

        let work = m * self.rows * self.cols;
        let rows = self.rows;
        let cols = self.cols;
        let out_addr = out.as_mut_ptr() as usize;

        if m == 1 {
            let min_chunk = if work >= 16_384 { 32 } else { cols.max(1) };
            parallel_for(cols, min_chunk, |start, end| {
                // Safety: `parallel_for` assigns strictly disjoint `[start, end)` intervals of `out`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((out_addr as *mut f32).add(start), end - start)
                };
                for (local_j, slot) in dst.iter_mut().enumerate() {
                    let j = start + local_j;
                    let w_col = &self.data[j * rows..(j + 1) * rows];
                    *slot = dot_f32_i8(a, w_col) * self.scales[j];
                }
            });
            return Ok(());
        }

        // Prefill / multi-row path: process 4 input rows per column load to cut DRAM bandwidth 4x.
        let min_chunk = if work >= 16_384 { 16 } else { cols.max(1) };
        parallel_for(cols, min_chunk, |start, end| {
            let base_ptr = out_addr as *mut f32;
            let mut r = 0usize;
            while r + 4 <= m {
                let a0 = &a[r * rows..(r + 1) * rows];
                let a1 = &a[(r + 1) * rows..(r + 2) * rows];
                let a2 = &a[(r + 2) * rows..(r + 3) * rows];
                let a3 = &a[(r + 3) * rows..(r + 4) * rows];
                for j in start..end {
                    let w_col = &self.data[j * rows..(j + 1) * rows];
                    let [d0, d1, d2, d3] = dot_f32_i8_x4(a0, a1, a2, a3, w_col);
                    let sc = self.scales[j];
                    unsafe {
                        *base_ptr.add(r * cols + j) = d0 * sc;
                        *base_ptr.add((r + 1) * cols + j) = d1 * sc;
                        *base_ptr.add((r + 2) * cols + j) = d2 * sc;
                        *base_ptr.add((r + 3) * cols + j) = d3 * sc;
                    }
                }
                r += 4;
            }
            while r < m {
                let a_row = &a[r * rows..(r + 1) * rows];
                for j in start..end {
                    let w_col = &self.data[j * rows..(j + 1) * rows];
                    unsafe {
                        *base_ptr.add(r * cols + j) = dot_f32_i8(a_row, w_col) * self.scales[j];
                    }
                }
                r += 1;
            }
        });
        Ok(())
    }

    /// Computes `a [M, rows] @ self [rows, cols] -> Vec<f32> [M * cols]` directly from INT8 weights.
    pub fn matmul_rows(&self, a: &[f32], m: usize) -> Result<Vec<f32>, TensorError> {
        let mut out = vec![0.0_f32; m * self.cols];
        self.matmul_rows_into(a, m, &mut out)?;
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

/// Evaluates 2 or 3 INT8 projections sharing the same `m=1` input `a` inside a single parallel dispatch.
pub(crate) fn matmul_multi_m1_into(
    targets: &mut [(&QuantizedMatrixInt8, &mut [f32])],
    a: &[f32],
) -> Result<(), TensorError> {
    let mut total_cols = 0usize;
    let mut total_work = 0usize;
    let mut ptrs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(targets.len());
    for (mat, out) in targets.iter_mut() {
        if a.len() != mat.rows || out.len() != mat.cols {
            return Err(TensorError::MatmulIncompatible {
                lhs: vec![1, a.len()],
                rhs: vec![mat.rows, mat.cols],
            });
        }
        let start = total_cols;
        total_cols += mat.cols;
        total_work += mat.rows * mat.cols;
        ptrs.push((
            (*mat as *const QuantizedMatrixInt8) as usize,
            out.as_mut_ptr() as usize,
            start,
            mat.cols,
        ));
    }

    let min_chunk = if total_work >= 16_384 {
        32
    } else {
        total_cols.max(1)
    };
    parallel_for(total_cols, min_chunk, |g_start, g_end| {
        for &(mat_addr, out_addr, base_col, cols) in &ptrs {
            let c_end = base_col + cols;
            if g_end <= base_col || g_start >= c_end {
                continue;
            }
            let mat = unsafe { &*(mat_addr as *const QuantizedMatrixInt8) };
            let rows = mat.rows;
            let l_start = g_start.saturating_sub(base_col);
            let l_end = (g_end - base_col).min(cols);
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(l_start), l_end - l_start)
            };
            for (idx, slot) in dst.iter_mut().enumerate() {
                let j = l_start + idx;
                let w_col = &mat.data[j * rows..(j + 1) * rows];
                *slot = dot_f32_i8(a, w_col) * mat.scales[j];
            }
        }
    });
    Ok(())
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
