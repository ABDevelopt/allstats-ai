use crate::var::{unbroadcast, Var};
use allstats_tensor::{Tensor, TensorError};

impl Var {
    pub fn add(&self, other: &Self) -> Result<Self, TensorError> {
        let a_t = self.data();
        let b_t = other.data();
        let out = a_t.add(&b_t)?;
        let a_shape = a_t.shape;
        let b_shape = b_t.shape;
        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| vec![unbroadcast(g, &a_shape), unbroadcast(g, &b_shape)]),
        ))
    }

    pub fn sub(&self, other: &Self) -> Result<Self, TensorError> {
        let a_t = self.data();
        let b_t = other.data();
        let out = a_t.sub(&b_t)?;
        let a_shape = a_t.shape;
        let b_shape = b_t.shape;
        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| vec![unbroadcast(g, &a_shape), unbroadcast(&g.neg(), &b_shape)]),
        ))
    }

    pub fn mul(&self, other: &Self) -> Result<Self, TensorError> {
        let a_t = self.data();
        let b_t = other.data();
        let out = a_t.mul(&b_t)?;
        let a_shape = a_t.shape.clone();
        let b_shape = b_t.shape.clone();
        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let da = g.mul(&b_t).expect("mul backward da");
                let db = g.mul(&a_t).expect("mul backward db");
                vec![unbroadcast(&da, &a_shape), unbroadcast(&db, &b_shape)]
            }),
        ))
    }

    pub fn div(&self, other: &Self) -> Result<Self, TensorError> {
        let a_t = self.data();
        let b_t = other.data();
        let out = a_t.div(&b_t)?;
        let a_shape = a_t.shape.clone();
        let b_shape = b_t.shape.clone();
        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let da = g.div(&b_t).expect("div backward da");
                let b_sq = b_t.mul(&b_t).expect("b^2");
                let db = g
                    .mul(&a_t)
                    .expect("g*a")
                    .neg()
                    .div(&b_sq)
                    .expect("div backward db");
                vec![unbroadcast(&da, &a_shape), unbroadcast(&db, &b_shape)]
            }),
        ))
    }

    pub fn neg(&self) -> Self {
        let out = self.data().neg();
        Self::from_op(out, vec![self.clone()], Box::new(|g| vec![g.neg()]))
    }

    pub fn scale(&self, factor: f32) -> Self {
        let out = self.data().scale(factor);
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![g.scale(factor)]),
        )
    }

    pub fn add_scalar(&self, delta: f32) -> Self {
        let out = self.data().add_scalar(delta);
        Self::from_op(out, vec![self.clone()], Box::new(|g| vec![g.clone()]))
    }

    pub fn matmul(&self, other: &Self) -> Result<Self, TensorError> {
        let a_t = self.data();
        let b_t = other.data();
        let out = a_t.matmul(&b_t)?;
        let a_shape = a_t.shape.clone();
        let b_shape = b_t.shape.clone();
        Ok(Self::from_op(
            out,
            vec![self.clone(), other.clone()],
            Box::new(move |g| {
                let bt = b_t.transpose_last_two().expect("b transpose last two");
                let at = a_t.transpose_last_two().expect("a transpose last two");
                let da = g.matmul(&bt).expect("dC @ B^T");
                let db = at.matmul(g).expect("A^T @ dC");
                vec![unbroadcast(&da, &a_shape), unbroadcast(&db, &b_shape)]
            }),
        ))
    }

    pub fn transpose(&self, dim0: usize, dim1: usize) -> Result<Self, TensorError> {
        let out = self.data().transpose(dim0, dim1)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![g.transpose(dim0, dim1).expect("transpose backward")]),
        ))
    }

    pub fn t(&self) -> Result<Self, TensorError> {
        let out = self.data().t()?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(|g| vec![g.t().expect("t backward")]),
        ))
    }

    pub fn reshape(&self, new_shape: Vec<usize>) -> Result<Self, TensorError> {
        let orig_shape = self.shape();
        let out = self.data().reshape(new_shape)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![g.reshape(orig_shape.clone()).expect("reshape backward")]),
        ))
    }

    pub fn sum_all(&self) -> Self {
        let orig_shape = self.shape();
        let out = self.data().sum_all();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let s = g.data[0];
                vec![Tensor::full(orig_shape.clone(), s)]
            }),
        )
    }

    pub fn mean_all(&self) -> Result<Self, TensorError> {
        let orig_shape = self.shape();
        let n = self.numel() as f32;
        let out = self.data().mean_all()?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let s = g.data[0] / n;
                vec![Tensor::full(orig_shape.clone(), s)]
            }),
        ))
    }

    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Result<Self, TensorError> {
        let orig_shape = self.shape();
        let out = self.data().sum_axis(axis, keepdim)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let g_expanded = expand_reduced_grad(g, &orig_shape, axis, keepdim);
                vec![Tensor::zeros(orig_shape.clone())
                    .add(&g_expanded)
                    .expect("broadcast sum backward")]
            }),
        ))
    }

    pub fn mean_axis(&self, axis: usize, keepdim: bool) -> Result<Self, TensorError> {
        let orig_shape = self.shape();
        let axis_len = orig_shape[axis] as f32;
        let out = self.data().mean_axis(axis, keepdim)?;
        Ok(Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let g_expanded = expand_reduced_grad(g, &orig_shape, axis, keepdim);
                let scaled = g_expanded.scale(1.0 / axis_len);
                vec![Tensor::zeros(orig_shape.clone())
                    .add(&scaled)
                    .expect("broadcast mean backward")]
            }),
        ))
    }

    pub fn exp(&self) -> Self {
        let out = self.data().exp();
        let out_c = out.clone();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![g.mul(&out_c).expect("exp backward")]),
        )
    }

    pub fn ln(&self) -> Self {
        let x = self.data();
        let out = x.ln();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| vec![g.div(&x).expect("ln backward")]),
        )
    }

    pub fn sqrt(&self) -> Self {
        let out = self.data().sqrt();
        let out_c = out.clone();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let denom = out_c.scale(2.0);
                vec![g.div(&denom).expect("sqrt backward")]
            }),
        )
    }

    pub fn powf(&self, p: f32) -> Self {
        let x = self.data();
        let out = x.powf(p);
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let deriv = x.powf(p - 1.0).scale(p);
                vec![g.mul(&deriv).expect("powf backward")]
            }),
        )
    }

    pub fn clamp_min(&self, min_val: f32) -> Self {
        let x = self.data();
        let out = x.clamp_min(min_val);
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let grad_data = g
                    .data
                    .iter()
                    .zip(x.data.iter())
                    .map(|(&gi, &xi)| if xi >= min_val { gi } else { 0.0 })
                    .collect();
                vec![Tensor::new(grad_data, x.shape.clone()).expect("clamp_min backward")]
            }),
        )
    }

    pub fn relu(&self) -> Self {
        self.clamp_min(0.0)
    }

    pub fn sigmoid(&self) -> Self {
        let out = self.data().sigmoid();
        let out_c = out.clone();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let deriv: Vec<f32> = out_c.data.iter().map(|&s| s * (1.0 - s)).collect();
                let dt = Tensor::new(deriv, out_c.shape.clone()).expect("sigmoid deriv");
                vec![g.mul(&dt).expect("sigmoid backward")]
            }),
        )
    }

    pub fn tanh(&self) -> Self {
        let out = self.data().tanh();
        let out_c = out.clone();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let deriv: Vec<f32> = out_c.data.iter().map(|&t| 1.0 - t * t).collect();
                let dt = Tensor::new(deriv, out_c.shape.clone()).expect("tanh deriv");
                vec![g.mul(&dt).expect("tanh backward")]
            }),
        )
    }

    pub fn gelu(&self) -> Self {
        let x = self.data();
        let out = x.gelu();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let k = (2.0_f32 / std::f32::consts::PI).sqrt();
                let deriv: Vec<f32> = x
                    .data
                    .iter()
                    .map(|&v| {
                        let inner = k * (v + 0.044_715 * v * v * v);
                        let th = inner.tanh();
                        let sech2 = 1.0 - th * th;
                        let d_inner = k * (1.0 + 3.0 * 0.044_715 * v * v);
                        0.5 * (1.0 + th) + 0.5 * v * sech2 * d_inner
                    })
                    .collect();
                let dt = Tensor::new(deriv, x.shape.clone()).expect("gelu deriv");
                vec![g.mul(&dt).expect("gelu backward")]
            }),
        )
    }

    pub fn silu(&self) -> Self {
        let x = self.data();
        let out = x.silu();
        Self::from_op(
            out,
            vec![self.clone()],
            Box::new(move |g| {
                let sig = x.sigmoid();
                let deriv: Vec<f32> = x
                    .data
                    .iter()
                    .zip(sig.data.iter())
                    .map(|(&xi, &si)| si * (1.0 + xi * (1.0 - si)))
                    .collect();
                let dt = Tensor::new(deriv, x.shape.clone()).expect("silu deriv");
                vec![g.mul(&dt).expect("silu backward")]
            }),
        )
    }

    pub fn softmax(&self, axis: usize) -> Result<Self, TensorError> {
        let s = self.data().softmax(axis)?;
        let s_c = s.clone();
        Ok(Self::from_op(
            s,
            vec![self.clone()],
            Box::new(move |g| {
                let gs = g.mul(&s_c).expect("g*s");
                let dot = gs.sum_axis(axis, true).expect("sum(g*s)");
                let diff = g.sub(&dot).expect("g - sum");
                vec![s_c.mul(&diff).expect("s*(g - sum)")]
            }),
        ))
    }

    pub fn log_softmax(&self, axis: usize) -> Result<Self, TensorError> {
        let lsm = self.data().log_softmax(axis)?;
        let sm = lsm.exp();
        Ok(Self::from_op(
            lsm,
            vec![self.clone()],
            Box::new(move |g| {
                let sum_g = g.sum_axis(axis, true).expect("sum(g)");
                let scaled = sm.mul(&sum_g).expect("sm * sum(g)");
                vec![g.sub(&scaled).expect("g - sm * sum(g)")]
            }),
        ))
    }
}

fn expand_reduced_grad(g: &Tensor, orig_shape: &[usize], axis: usize, keepdim: bool) -> Tensor {
    if keepdim {
        g.clone()
    } else {
        let mut s = orig_shape.to_vec();
        s[axis] = 1;
        g.reshape(s).expect("expand reduced grad")
    }
}

/// Differentiable embedding table lookup (`table`: `[V, D]`) returning `[out_prefix_shape..., D]`.
pub fn embedding_lookup(
    table: &Var,
    indices: &[usize],
    out_prefix_shape: &[usize],
) -> Result<Var, TensorError> {
    let table_t = table.data();
    if table_t.ndim() != 2 {
        return Err(TensorError::InvalidShape(format!(
            "embedding table must be 2D [V, D], got {:?}",
            table_t.shape
        )));
    }
    let vocab_size = table_t.shape[0];
    let embed_dim = table_t.shape[1];
    let expected_indices: usize = out_prefix_shape.iter().copied().product::<usize>().max(1);
    if !out_prefix_shape.is_empty() && indices.len() != expected_indices {
        return Err(TensorError::InvalidShape(format!(
            "indices len {} does not match prefix shape {:?}",
            indices.len(),
            out_prefix_shape
        )));
    }

    let mut out_data = Vec::with_capacity(indices.len() * embed_dim);
    for &idx in indices {
        if idx >= vocab_size {
            return Err(TensorError::InvalidShape(format!(
                "embedding index {idx} out of bounds for vocab size {vocab_size}"
            )));
        }
        let start = idx * embed_dim;
        out_data.extend_from_slice(&table_t.data[start..start + embed_dim]);
    }
    let mut out_shape = out_prefix_shape.to_vec();
    out_shape.push(embed_dim);
    let out = Tensor::new(out_data, out_shape)?;

    let idx_owned = indices.to_vec();
    let table_shape = table_t.shape;
    Ok(Var::from_op(
        out,
        vec![table.clone()],
        Box::new(move |g| {
            let mut grad_table = vec![0.0_f32; vocab_size * embed_dim];
            for (pos, &tok_id) in idx_owned.iter().enumerate() {
                let g_slice = &g.data[pos * embed_dim..(pos + 1) * embed_dim];
                let dst_slice = &mut grad_table[tok_id * embed_dim..(tok_id + 1) * embed_dim];
                for j in 0..embed_dim {
                    dst_slice[j] += g_slice[j];
                }
            }
            vec![Tensor::new(grad_table, table_shape.clone()).expect("embedding grad")]
        }),
    ))
}

/// Fused numerically-stable cross-entropy loss over 2D `logits: [N, C]` and `targets: [N]`.
pub fn cross_entropy(
    logits: &Var,
    targets: &[usize],
    ignore_index: Option<usize>,
) -> Result<Var, TensorError> {
    let logits_t = logits.data();
    if logits_t.ndim() != 2 {
        return Err(TensorError::InvalidShape(format!(
            "cross_entropy expects 2D [N, C] logits, got {:?}",
            logits_t.shape
        )));
    }
    let n = logits_t.shape[0];
    let c = logits_t.shape[1];
    if targets.len() != n {
        return Err(TensorError::ShapeMismatch {
            expected: n,
            actual: targets.len(),
        });
    }

    let probs = logits_t.softmax(1)?;
    let log_probs = logits_t.log_softmax(1)?;

    let mut total_loss = 0.0_f32;
    let mut valid_count = 0usize;
    for (row, &tgt) in targets.iter().enumerate() {
        if ignore_index == Some(tgt) {
            continue;
        }
        if tgt >= c {
            return Err(TensorError::InvalidShape(format!(
                "target {tgt} out of bounds for {c} classes"
            )));
        }
        total_loss -= log_probs.data[row * c + tgt];
        valid_count += 1;
    }

    if valid_count == 0 {
        return Err(TensorError::EmptyInput(
            "cross_entropy has zero valid targets",
        ));
    }

    let mean_loss = total_loss / (valid_count as f32);
    let targets_owned = targets.to_vec();
    let inv_count = 1.0_f32 / (valid_count as f32);

    Ok(Var::from_op(
        Tensor::scalar(mean_loss),
        vec![logits.clone()],
        Box::new(move |g| {
            let upstream = g.data[0];
            let mut grad_logits = probs.data.clone();
            for (row, &tgt) in targets_owned.iter().enumerate() {
                let row_slice = &mut grad_logits[row * c..(row + 1) * c];
                if ignore_index == Some(tgt) {
                    row_slice.fill(0.0);
                } else {
                    row_slice[tgt] -= 1.0;
                    for v in row_slice.iter_mut() {
                        *v *= upstream * inv_count;
                    }
                }
            }
            vec![Tensor::new(grad_logits, vec![n, c]).expect("cross_entropy grad")]
        }),
    ))
}

/// Precomputes `(cos, sin)` tables of shape `[max_seq_len, head_dim / 2]` for RoPE.
pub fn precompute_rope_freqs(max_seq_len: usize, head_dim: usize, base: f32) -> (Tensor, Tensor) {
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(2),
        "RoPE head_dim must be non-zero and even, got {head_dim}"
    );
    let half = head_dim / 2;
    let mut cos_data = Vec::with_capacity(max_seq_len * half);
    let mut sin_data = Vec::with_capacity(max_seq_len * half);
    let inv_freqs: Vec<f32> = (0..half)
        .map(|j| 1.0_f32 / base.powf((2 * j) as f32 / (head_dim as f32)))
        .collect();

    for pos in 0..max_seq_len {
        let p = pos as f32;
        for &inv in &inv_freqs {
            let angle = p * inv;
            cos_data.push(angle.cos());
            sin_data.push(angle.sin());
        }
    }
    (
        Tensor::new(cos_data, vec![max_seq_len, half]).expect("rope cos"),
        Tensor::new(sin_data, vec![max_seq_len, half]).expect("rope sin"),
    )
}

/// Applies Rotary Position Embedding (RoPE) to `x` of shape `[B, H, T, D]`.
pub fn rope_apply(
    x: &Var,
    cos: &Tensor,
    sin: &Tensor,
    start_pos: usize,
) -> Result<Var, TensorError> {
    let x_t = x.data();
    if x_t.ndim() != 4 {
        return Err(TensorError::InvalidShape(format!(
            "rope_apply expects 4D [B, H, T, D], got {:?}",
            x_t.shape
        )));
    }
    let d = x_t.shape[3];
    let t_len = x_t.shape[2];
    if d == 0 || !d.is_multiple_of(2) {
        return Err(TensorError::InvalidShape(format!(
            "rope_apply expects even head_dim, got {d}"
        )));
    }
    let half = d / 2;
    if cos.ndim() != 2 || cos.shape != sin.shape || cos.shape[1] != half {
        return Err(TensorError::InvalidShape(format!(
            "rope cos/sin shape mismatch: {:?} vs {:?} (expected [max_len, {half}])",
            cos.shape, sin.shape
        )));
    }
    if start_pos + t_len > cos.shape[0] {
        return Err(TensorError::InvalidShape(format!(
            "rope sequence end {} exceeds max_seq_len {}",
            start_pos + t_len,
            cos.shape[0]
        )));
    }

    let out_data = apply_rope_rotation(&x_t.data, &x_t.shape, cos, sin, start_pos, true);
    let out = Tensor::new(out_data, x_t.shape.clone())?;
    let cos_c = cos.clone();
    let sin_c = sin.clone();
    let x_shape = x_t.shape;

    Ok(Var::from_op(
        out,
        vec![x.clone()],
        Box::new(move |g| {
            let dx = apply_rope_rotation(&g.data, &x_shape, &cos_c, &sin_c, start_pos, false);
            vec![Tensor::new(dx, x_shape.clone()).expect("rope backward")]
        }),
    ))
}

fn apply_rope_rotation(
    data: &[f32],
    shape: &[usize],
    cos: &Tensor,
    sin: &Tensor,
    start_pos: usize,
    forward: bool,
) -> Vec<f32> {
    let b = shape[0];
    let h = shape[1];
    let t_len = shape[2];
    let d = shape[3];
    let half = d / 2;
    let sign = if forward { 1.0_f32 } else { -1.0_f32 };

    let mut out = vec![0.0_f32; data.len()];
    for bi in 0..b {
        for hi in 0..h {
            for ti in 0..t_len {
                let row_off = ((bi * h + hi) * t_len + ti) * d;
                let freq_off = (start_pos + ti) * half;
                for j in 0..half {
                    let c = cos.data[freq_off + j];
                    let s = sign * sin.data[freq_off + j];
                    let x0 = data[row_off + j];
                    let x1 = data[row_off + half + j];
                    out[row_off + j] = x0 * c - x1 * s;
                    out[row_off + half + j] = x0 * s + x1 * c;
                }
            }
        }
    }
    out
}
