use crate::pool::parallel_for;
use allstats_nn::Linear;
use allstats_tensor::{Tensor, TensorError};

pub const Q8_BLOCK_SIZE: usize = 32;

/// Symmetric block-32 (`Q8_0`-style) INT8 quantized 2D weight matrix logically `[rows, cols]`,
/// stored column-major `[cols, rows]` so each output column dot product is contiguous in memory.
/// `scales` has length `cols * blocks_per_col`, where `blocks_per_col = rows.div_ceil(32)`.
#[derive(Debug, Clone)]
pub struct QuantizedMatrixInt8 {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal FP16 -> normalized FP32
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << (shift + 1)) & 0x03FF;
            let new_exp = 127u32 - 14u32 - shift;
            sign | (new_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let new_exp = (exp as u32) + (127 - 15);
        sign | (new_exp << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_m256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi128 = _mm256_extractf128_ps(v, 1);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let mut tmp = [0.0_f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), sum128);
    (tmp[0] + tmp[1]) + (tmp[2] + tmp[3])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_avx2(a: &[f32], w: &[i8], col_scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let len = a.len();
    let a_ptr = a.as_ptr();
    let w_ptr = w.as_ptr();

    let mut total = 0.0_f32;
    let mut k = 0usize;
    let mut blk_idx = 0usize;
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

        let acc0 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(k)), w0);
        let acc1 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(k + 8)), w1);
        let acc2 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(k + 16)), w2);
        let acc3 = _mm256_mul_ps(_mm256_loadu_ps(a_ptr.add(k + 24)), w3);
        let blk_vec = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        total += hsum_m256(blk_vec) * col_scales[blk_idx];
        k += 32;
        blk_idx += 1;
    }

    if k < len {
        let mut tail_vec = _mm256_setzero_ps();
        while k + 8 <= len {
            let wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                w_ptr.add(k) as *const __m128i
            )));
            tail_vec = _mm256_fmadd_ps(_mm256_loadu_ps(a_ptr.add(k)), wv, tail_vec);
            k += 8;
        }
        let mut tail_sum = hsum_m256(tail_vec);
        while k < len {
            tail_sum += *a_ptr.add(k) * (*w_ptr.add(k) as f32);
            k += 1;
        }
        total += tail_sum * col_scales[blk_idx];
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_x4_avx2(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    w: &[i8],
    col_scales: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    let len = w.len();
    let p0 = a0.as_ptr();
    let p1 = a1.as_ptr();
    let p2 = a2.as_ptr();
    let p3 = a3.as_ptr();
    let pw = w.as_ptr();

    let mut r0 = 0.0_f32;
    let mut r1 = 0.0_f32;
    let mut r2 = 0.0_f32;
    let mut r3 = 0.0_f32;

    let mut k = 0usize;
    let mut blk_idx = 0usize;
    while k + 32 <= len {
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
        for sub in (0..32).step_by(8) {
            let off = k + sub;
            let wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                pw.add(off) as *const __m128i
            )));
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(off)), wv, s0);
            s1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(off)), wv, s1);
            s2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2.add(off)), wv, s2);
            s3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3.add(off)), wv, s3);
        }
        let sc = col_scales[blk_idx];
        r0 += hsum_m256(s0) * sc;
        r1 += hsum_m256(s1) * sc;
        r2 += hsum_m256(s2) * sc;
        r3 += hsum_m256(s3) * sc;
        k += 32;
        blk_idx += 1;
    }

    if k < len {
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut s2 = _mm256_setzero_ps();
        let mut s3 = _mm256_setzero_ps();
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
        let mut t0 = hsum_m256(s0);
        let mut t1 = hsum_m256(s1);
        let mut t2 = hsum_m256(s2);
        let mut t3 = hsum_m256(s3);
        while k < len {
            let wv = *pw.add(k) as f32;
            t0 += *p0.add(k) * wv;
            t1 += *p1.add(k) * wv;
            t2 += *p2.add(k) * wv;
            t3 += *p3.add(k) * wv;
            k += 1;
        }
        let sc = col_scales[blk_idx];
        r0 += t0 * sc;
        r1 += t1 * sc;
        r2 += t2 * sc;
        r3 += t3 * sc;
    }
    [r0, r1, r2, r3]
}

#[inline]
fn dot_f32_i8(a: &[f32], w: &[i8], col_scales: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), w.len());
    debug_assert_eq!(col_scales.len(), w.len().div_ceil(Q8_BLOCK_SIZE));
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: lengths verified (`a.len() == w.len()`), `col_scales` matches `div_ceil(32)`.
            return unsafe { dot_f32_i8_avx2(a, w, col_scales) };
        }
    }

    let mut total = 0.0_f32;
    for (blk_idx, (a_blk, w_blk)) in a
        .chunks(Q8_BLOCK_SIZE)
        .zip(w.chunks(Q8_BLOCK_SIZE))
        .enumerate()
    {
        let mut sum = 0.0_f32;
        for (&av, &wv) in a_blk.iter().zip(w_blk.iter()) {
            sum += av * (wv as f32);
        }
        total += sum * col_scales[blk_idx];
    }
    total
}

#[inline]
fn dot_f32_i8_x4(
    a0: &[f32],
    a1: &[f32],
    a2: &[f32],
    a3: &[f32],
    w: &[i8],
    col_scales: &[f32],
) -> [f32; 4] {
    debug_assert_eq!(col_scales.len(), w.len().div_ceil(Q8_BLOCK_SIZE));
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_i8_x4_avx2(a0, a1, a2, a3, w, col_scales) };
        }
    }
    [
        dot_f32_i8(a0, w, col_scales),
        dot_f32_i8(a1, w, col_scales),
        dot_f32_i8(a2, w, col_scales),
        dot_f32_i8(a3, w, col_scales),
    ]
}

fn finalize_block_scales(max_abs: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut scales = vec![1.0_f32; max_abs.len()];
    let mut inv_scales = vec![1.0_f32; max_abs.len()];
    for (j, &mx) in max_abs.iter().enumerate() {
        if mx > 0.0 {
            let sc = mx / 127.0;
            scales[j] = sc;
            inv_scales[j] = 1.0 / sc;
        }
    }
    (scales, inv_scales)
}

fn quantize_contiguous_col_q8(src: &[f32], out_q: &mut [i8], out_scales: &mut [f32]) {
    for (blk_idx, (s_blk, q_blk)) in src
        .chunks(Q8_BLOCK_SIZE)
        .zip(out_q.chunks_mut(Q8_BLOCK_SIZE))
        .enumerate()
    {
        let mut mx = 0.0_f32;
        for &v in s_blk {
            let av = v.abs();
            if av > mx {
                mx = av;
            }
        }
        if mx > 0.0 {
            let sc = mx / 127.0;
            let inv = 1.0 / sc;
            out_scales[blk_idx] = sc;
            for (dst, &v) in q_blk.iter_mut().zip(s_blk.iter()) {
                *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
            }
        } else {
            out_scales[blk_idx] = 1.0;
            q_blk.fill(0);
        }
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        6 => "Q5_0",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        30 => "BF16",
        _ => "UNKNOWN",
    }
}

pub fn ggml_row_bytes(ggml_type: u32, ne0: usize) -> Result<usize, String> {
    let (block_elems, block_bytes) = match ggml_type {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        6 => (32, 22),    // Q5_0
        8 => (32, 34),    // Q8_0
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        30 => (1, 2),     // BF16
        other => {
            return Err(format!(
                "unsupported GGML tensor type id {other} ({})",
                ggml_type_name(other)
            ))
        }
    };
    if !ne0.is_multiple_of(block_elems) {
        return Err(format!(
            "GGML row length {ne0} not divisible by block size {block_elems} for type {}",
            ggml_type_name(ggml_type)
        ));
    }
    Ok((ne0 / block_elems) * block_bytes)
}

/// Decodes one contiguous GGML row (`ne0` elements) into `out_f32`.
pub fn dequantize_ggml_row(ggml_type: u32, src: &[u8], out: &mut [f32]) -> Result<(), String> {
    let ne0 = out.len();
    let expected = ggml_row_bytes(ggml_type, ne0)?;
    if src.len() != expected {
        return Err(format!(
            "GGML row byte length mismatch: got {}, expected {expected}",
            src.len()
        ));
    }
    match ggml_type {
        0 => {
            let (chunks, _) = src.as_chunks::<4>();
            for (dst, &c) in out.iter_mut().zip(chunks.iter()) {
                *dst = f32::from_le_bytes(c);
            }
        }
        1 => {
            let (chunks, _) = src.as_chunks::<2>();
            for (dst, &c) in out.iter_mut().zip(chunks.iter()) {
                *dst = f16_to_f32(u16::from_le_bytes(c));
            }
        }
        30 => {
            let (chunks, _) = src.as_chunks::<2>();
            for (dst, &c) in out.iter_mut().zip(chunks.iter()) {
                *dst = bf16_to_f32(u16::from_le_bytes(c));
            }
        }
        2 => {
            for (blk, dst_blk) in src
                .as_chunks::<18>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qs = &blk[2..18];
                for l in 0..16 {
                    let v0 = ((qs[l] & 0x0F) as i32) - 8;
                    let v1 = ((qs[l] >> 4) as i32) - 8;
                    dst_blk[l] = (v0 as f32) * d;
                    dst_blk[l + 16] = (v1 as f32) * d;
                }
            }
        }
        6 => {
            for (blk, dst_blk) in src
                .as_chunks::<22>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for l in 0..16 {
                    let xh0 = (((qh >> l) & 1) << 4) as i32;
                    let xh1 = (((qh >> (l + 16)) & 1) << 4) as i32;
                    let v0 = (((qs[l] & 0x0F) as i32) | xh0) - 16;
                    let v1 = (((qs[l] >> 4) as i32) | xh1) - 16;
                    dst_blk[l] = (v0 as f32) * d;
                    dst_blk[l + 16] = (v1 as f32) * d;
                }
            }
        }
        8 => {
            for (blk, dst_blk) in src
                .as_chunks::<34>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for l in 0..32 {
                    dst_blk[l] = (blk[2 + l] as i8 as f32) * d;
                }
            }
        }
        12 => {
            for (blk, dst_blk) in src
                .as_chunks::<144>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc_bytes = &blk[4..16];
                let qs = &blk[16..144];
                for chunk_i in 0..4 {
                    let is = chunk_i * 2;
                    let (sc1, m1) = get_scale_min_k4(is, sc_bytes);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc_bytes);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let q = &qs[chunk_i * 32..(chunk_i + 1) * 32];
                    let y = &mut dst_blk[chunk_i * 64..(chunk_i + 1) * 64];
                    for l in 0..32 {
                        y[l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                        y[l + 32] = d2 * ((q[l] >> 4) as f32) - min2;
                    }
                }
            }
        }
        13 => {
            for (blk, dst_blk) in src
                .as_chunks::<176>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc_bytes = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                for chunk_i in 0..4 {
                    let is = chunk_i * 2;
                    let (sc1, m1) = get_scale_min_k4(is, sc_bytes);
                    let (sc2, m2) = get_scale_min_k4(is + 1, sc_bytes);
                    let d1 = d * (sc1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let d2 = d * (sc2 as f32);
                    let min2 = dmin * (m2 as f32);
                    let u1 = 1u8 << (chunk_i * 2);
                    let u2 = 1u8 << (chunk_i * 2 + 1);
                    let q = &qs[chunk_i * 32..(chunk_i + 1) * 32];
                    let y = &mut dst_blk[chunk_i * 64..(chunk_i + 1) * 64];
                    for l in 0..32 {
                        let b1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let b2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        y[l] = d1 * (((q[l] & 0x0F) + b1) as f32) - min1;
                        y[l + 32] = d2 * (((q[l] >> 4) + b2) as f32) - min2;
                    }
                }
            }
        }
        14 => {
            for (blk, dst_blk) in src
                .as_chunks::<210>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for half_i in 0..2 {
                    let ql_p = &ql[half_i * 64..];
                    let qh_p = &qh[half_i * 32..];
                    let sc_p = &sc[half_i * 8..];
                    let y = &mut dst_blk[half_i * 128..(half_i + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_p[l] & 0x0F) | ((qh_p[l] & 3) << 4)) as i32) - 32;
                        let q2 =
                            (((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) as i32) - 32;
                        y[l] = d * (sc_p[is] as i8 as f32) * (q1 as f32);
                        y[l + 32] = d * (sc_p[is + 2] as i8 as f32) * (q2 as f32);
                        y[l + 64] = d * (sc_p[is + 4] as i8 as f32) * (q3 as f32);
                        y[l + 96] = d * (sc_p[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        other => {
            return Err(format!("unsupported GGML type {other}"));
        }
    }
    Ok(())
}

impl QuantizedMatrixInt8 {
    pub fn blocks_per_col(&self) -> usize {
        self.rows.div_ceil(Q8_BLOCK_SIZE)
    }

    pub fn from_raw_parts(
        data: Vec<i8>,
        scales: Vec<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<Self, TensorError> {
        let expected_data = rows
            .checked_mul(cols)
            .ok_or_else(|| TensorError::InvalidShape("QuantizedMatrixInt8 overflow".to_string()))?;
        let bpc = rows.div_ceil(Q8_BLOCK_SIZE);
        let expected_scales = cols.checked_mul(bpc).ok_or_else(|| {
            TensorError::InvalidShape("QuantizedMatrixInt8 scales overflow".to_string())
        })?;
        if data.len() != expected_data || scales.len() != expected_scales {
            return Err(TensorError::InvalidShape(format!(
                "QuantizedMatrixInt8 raw parts mismatch: data={} (exp {expected_data}), scales={} (exp {expected_scales})",
                data.len(),
                scales.len()
            )));
        }
        Ok(Self {
            data,
            scales,
            rows,
            cols,
        })
    }

    /// Loads a 2D GGML matrix `[ne0=rows(in), ne1=cols(out)]` directly into Block-32 INT8 without whole-matrix FP32 allocation.
    pub fn from_gguf_bytes(
        ggml_type: u32,
        bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self, TensorError> {
        let row_bytes = ggml_row_bytes(ggml_type, rows).map_err(TensorError::InvalidShape)?;
        let expected_bytes = row_bytes
            .checked_mul(cols)
            .ok_or_else(|| TensorError::InvalidShape("GGUF matrix byte overflow".to_string()))?;
        if bytes.len() != expected_bytes {
            return Err(TensorError::InvalidShape(format!(
                "GGUF matrix byte length {} != expected {expected_bytes}",
                bytes.len()
            )));
        }

        let bpc = rows.div_ceil(Q8_BLOCK_SIZE);
        let mut data = vec![0i8; rows * cols];
        let mut scales = vec![1.0_f32; cols * bpc];

        match ggml_type {
            8 => {
                // Native GGUF Q8_0: 1:1 block-32 copy with FP16 -> FP32 scale conversion.
                for j in 0..cols {
                    let src_row = &bytes[j * row_bytes..(j + 1) * row_bytes];
                    let dst_col = &mut data[j * rows..(j + 1) * rows];
                    let dst_sc = &mut scales[j * bpc..(j + 1) * bpc];
                    for (blk_i, (blk, dst_blk)) in src_row
                        .as_chunks::<34>()
                        .0
                        .iter()
                        .zip(dst_col.chunks_mut(Q8_BLOCK_SIZE))
                        .enumerate()
                    {
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        dst_sc[blk_i] = if d != 0.0 { d } else { 1.0 };
                        for (dq, &sq) in dst_blk.iter_mut().zip(blk[2..34].iter()) {
                            *dq = sq as i8;
                        }
                    }
                }
            }
            2 => {
                // Native GGUF Q4_0: already symmetric block-32 centered at 0 (nibbles - 8).
                for j in 0..cols {
                    let src_row = &bytes[j * row_bytes..(j + 1) * row_bytes];
                    let dst_col = &mut data[j * rows..(j + 1) * rows];
                    let dst_sc = &mut scales[j * bpc..(j + 1) * bpc];
                    for (blk_i, (blk, dst_blk)) in src_row
                        .as_chunks::<18>()
                        .0
                        .iter()
                        .zip(dst_col.chunks_mut(Q8_BLOCK_SIZE))
                        .enumerate()
                    {
                        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                        dst_sc[blk_i] = if d != 0.0 { d } else { 1.0 };
                        let qs = &blk[2..18];
                        for l in 0..16 {
                            dst_blk[l] = ((qs[l] & 0x0F) as i8) - 8;
                            dst_blk[l + 16] = ((qs[l] >> 4) as i8) - 8;
                        }
                    }
                }
            }
            _ => {
                let mut scratch = vec![0.0_f32; rows];
                for j in 0..cols {
                    let src_row = &bytes[j * row_bytes..(j + 1) * row_bytes];
                    dequantize_ggml_row(ggml_type, src_row, &mut scratch)
                        .map_err(TensorError::InvalidShape)?;
                    let dst_col = &mut data[j * rows..(j + 1) * rows];
                    let dst_sc = &mut scales[j * bpc..(j + 1) * bpc];
                    quantize_contiguous_col_q8(&scratch, dst_col, dst_sc);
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

    /// Quantizes row-major `f32` slice `[rows, cols]` into transposed `[cols, rows]` Block-32 INT8 layout.
    pub fn from_f32_slice(slice: &[f32], rows: usize, cols: usize) -> Result<Self, TensorError> {
        if slice.len() != rows * cols {
            return Err(TensorError::InvalidShape(format!(
                "QuantizedMatrixInt8 slice length {} != {} * {}",
                slice.len(),
                rows,
                cols
            )));
        }

        let bpc = rows.div_ceil(Q8_BLOCK_SIZE);
        let mut max_abs = vec![0.0_f32; cols * bpc];
        for r in 0..rows {
            let blk = r / Q8_BLOCK_SIZE;
            let row = &slice[r * cols..(r + 1) * cols];
            for (j, &v) in row.iter().enumerate() {
                let av = v.abs();
                let idx = j * bpc + blk;
                if av > max_abs[idx] {
                    max_abs[idx] = av;
                }
            }
        }

        let (scales, inv_scales) = finalize_block_scales(&max_abs);
        let mut data = vec![0i8; rows * cols];
        // Tiled transpose keeps both row-major source reads and column-major destination writes cache-local.
        const TILE: usize = 64;
        for i0 in (0..rows).step_by(TILE) {
            let i_end = (i0 + TILE).min(rows);
            for j0 in (0..cols).step_by(TILE) {
                let j_end = (j0 + TILE).min(cols);
                for i in i0..i_end {
                    let blk = i / Q8_BLOCK_SIZE;
                    let row = &slice[i * cols..(i + 1) * cols];
                    for j in j0..j_end {
                        let q = (row[j] * inv_scales[j * bpc + blk])
                            .round()
                            .clamp(-127.0, 127.0);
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
        let bpc = rows.div_ceil(Q8_BLOCK_SIZE);
        let mut max_abs = vec![0.0_f32; cols * bpc];
        for r in 0..rows {
            let blk = r / Q8_BLOCK_SIZE;
            let row = &chunks[r * cols..(r + 1) * cols];
            for (j, &c) in row.iter().enumerate() {
                let av = f32::from_le_bytes(c).abs();
                let idx = j * bpc + blk;
                if av > max_abs[idx] {
                    max_abs[idx] = av;
                }
            }
        }

        let (scales, inv_scales) = finalize_block_scales(&max_abs);
        let mut data = vec![0i8; rows * cols];
        const TILE: usize = 64;
        for i0 in (0..rows).step_by(TILE) {
            let i_end = (i0 + TILE).min(rows);
            for j0 in (0..cols).step_by(TILE) {
                let j_end = (j0 + TILE).min(cols);
                for i in i0..i_end {
                    let blk = i / Q8_BLOCK_SIZE;
                    let row = &chunks[i * cols..(i + 1) * cols];
                    for j in j0..j_end {
                        let v = f32::from_le_bytes(row[j]);
                        let q = (v * inv_scales[j * bpc + blk]).round().clamp(-127.0, 127.0);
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

    /// Quantizes a 2D `f32` tensor `[rows, cols]` block-32 column-wise into `i8` (`[-127, 127]`).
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
        let bpc = self.blocks_per_col();
        for j in 0..self.cols {
            let col_scales = &self.scales[j * bpc..(j + 1) * bpc];
            let col = &self.data[j * self.rows..(j + 1) * self.rows];
            for (i, &q) in col.iter().enumerate() {
                out[i * self.cols + j] = (q as f32) * col_scales[i / Q8_BLOCK_SIZE];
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
        let bpc = self.blocks_per_col();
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
                    let col_scales = &self.scales[j * bpc..(j + 1) * bpc];
                    *slot = dot_f32_i8(a, w_col, col_scales);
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
                    let col_scales = &self.scales[j * bpc..(j + 1) * bpc];
                    let [d0, d1, d2, d3] = dot_f32_i8_x4(a0, a1, a2, a3, w_col, col_scales);
                    unsafe {
                        *base_ptr.add(r * cols + j) = d0;
                        *base_ptr.add((r + 1) * cols + j) = d1;
                        *base_ptr.add((r + 2) * cols + j) = d2;
                        *base_ptr.add((r + 3) * cols + j) = d3;
                    }
                }
                r += 4;
            }
            while r < m {
                let a_row = &a[r * rows..(r + 1) * rows];
                for j in start..end {
                    let w_col = &self.data[j * rows..(j + 1) * rows];
                    let col_scales = &self.scales[j * bpc..(j + 1) * bpc];
                    unsafe {
                        *base_ptr.add(r * cols + j) = dot_f32_i8(a_row, w_col, col_scales);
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
            let bpc = mat.blocks_per_col();
            let l_start = g_start.saturating_sub(base_col);
            let l_end = (g_end - base_col).min(cols);
            let dst = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(l_start), l_end - l_start)
            };
            for (idx, slot) in dst.iter_mut().enumerate() {
                let j = l_start + idx;
                let w_col = &mat.data[j * rows..(j + 1) * rows];
                let col_scales = &mat.scales[j * bpc..(j + 1) * bpc];
                *slot = dot_f32_i8(a, w_col, col_scales);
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
