use allstats_autograd::{cross_entropy, Var};
use allstats_nn::l2_normalize;
use allstats_tensor::{Tensor, TensorError};

/// InfoNCE contrastive loss (v1) with in-batch false-negative masking by `family_id`.
/// Any off-diagonal pair `(i != j)` sharing the same `family_id` is masked with `-1e9`.
pub fn infonce_filtered_loss(
    queries: &Var,
    positives: &Var,
    family_ids: &[&str],
    temperature: f32,
) -> Result<Var, TensorError> {
    let q_shape = queries.shape();
    let p_shape = positives.shape();
    if q_shape.len() != 2 || q_shape != p_shape {
        return Err(TensorError::InvalidShape(format!(
            "infonce_filtered_loss expects matching [B, D], got {q_shape:?} and {p_shape:?}"
        )));
    }
    let batch = q_shape[0];
    if batch == 0 || family_ids.len() != batch {
        return Err(TensorError::InvalidShape(format!(
            "family_ids len ({}) must match batch ({batch})",
            family_ids.len()
        )));
    }

    let q_n = l2_normalize(queries, 1, 1e-6)?;
    let p_n = l2_normalize(positives, 1, 1e-6)?;
    let mut logits = q_n.matmul(&p_n.t()?)?.scale(1.0 / temperature);

    let mut fn_mask = vec![0.0_f32; batch * batch];
    for i in 0..batch {
        for j in 0..batch {
            if i != j && family_ids[i] == family_ids[j] {
                fn_mask[i * batch + j] = -1e9_f32;
            }
        }
    }
    let mask_var = Var::constant(Tensor::new(fn_mask, vec![batch, batch])?);
    logits = logits.add(&mask_var)?;

    let targets: Vec<usize> = (0..batch).collect();
    cross_entropy(&logits, &targets, None)
}

/// Non-graded SCACL loss (v2): false-negative-filtered InfoNCE + smooth hard-negative contrast.
pub fn scacl_non_graded_loss(
    queries: &Var,
    positives: &Var,
    hard_negatives: &Var,
    family_ids: &[&str],
    temperature: f32,
) -> Result<Var, TensorError> {
    let base = infonce_filtered_loss(queries, positives, family_ids, temperature)?;

    let q_n = l2_normalize(queries, 1, 1e-6)?;
    let p_n = l2_normalize(positives, 1, 1e-6)?;
    let h_n = l2_normalize(hard_negatives, 1, 1e-6)?;

    let s_pos = q_n.mul(&p_n)?.sum_axis(1, false)?.scale(1.0 / temperature);
    let s_hard = q_n.mul(&h_n)?.sum_axis(1, false)?.scale(1.0 / temperature);
    let hard_term = s_hard.sub(&s_pos)?.exp().add_scalar(1.0).ln().mean_all()?;

    base.add(&hard_term.scale(0.5))
}

/// Graded SCACL loss (v3): false-negative-filtered InfoNCE + 4-tier graded margin ordering
/// (`grade3` exact > `grade2` same scheme+topic > `grade1` same scheme > `grade0` unrelated).
#[allow(clippy::too_many_arguments)]
pub fn scacl_graded_loss(
    queries: &Var,
    grade3: &Var,
    grade2: &Var,
    grade1: &Var,
    grade0: &Var,
    family_ids: &[&str],
    temperature: f32,
    margin_scale: f32,
) -> Result<Var, TensorError> {
    let base = infonce_filtered_loss(queries, grade3, family_ids, temperature)?;

    let q_n = l2_normalize(queries, 1, 1e-6)?;
    let d3 = l2_normalize(grade3, 1, 1e-6)?;
    let d2 = l2_normalize(grade2, 1, 1e-6)?;
    let d1 = l2_normalize(grade1, 1, 1e-6)?;
    let d0 = l2_normalize(grade0, 1, 1e-6)?;

    let s3 = q_n.mul(&d3)?.sum_axis(1, false)?;
    let s2 = q_n.mul(&d2)?.sum_axis(1, false)?;
    let s1 = q_n.mul(&d1)?.sum_axis(1, false)?;
    let s0 = q_n.mul(&d0)?.sum_axis(1, false)?;

    let step_margin = margin_scale / 3.0_f32;
    let l32 = s2.sub(&s3)?.add_scalar(step_margin).clamp_min(0.0);
    let l21 = s1.sub(&s2)?.add_scalar(step_margin).clamp_min(0.0);
    let l10 = s0.sub(&s1)?.add_scalar(step_margin).clamp_min(0.0);
    let l30 = s0.sub(&s3)?.add_scalar(margin_scale).clamp_min(0.0);

    let rank_loss = l32.add(&l21)?.add(&l10)?.add(&l30)?.mean_all()?;
    base.add(&rank_loss.scale(0.5))
}
