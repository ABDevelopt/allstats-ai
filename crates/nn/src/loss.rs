use allstats_autograd::{cross_entropy, Var};
use allstats_tensor::TensorError;

/// Mean Squared Error loss: `mean((pred - target)^2)`.
pub fn mse_loss(pred: &Var, target: &Var) -> Result<Var, TensorError> {
    let diff = pred.sub(target)?;
    diff.mul(&diff)?.mean_all()
}

/// Cross-entropy loss over 2D `[N, C]` logits and target class IDs.
pub fn cross_entropy_loss(
    logits: &Var,
    targets: &[usize],
    ignore_index: Option<usize>,
) -> Result<Var, TensorError> {
    cross_entropy(logits, targets, ignore_index)
}

/// Differentiable L2 normalization along `axis`: `x / sqrt(sum(x^2) + eps)`.
pub fn l2_normalize(x: &Var, axis: usize, eps: f32) -> Result<Var, TensorError> {
    let sq_sum = x.mul(x)?.sum_axis(axis, true)?;
    let norm = sq_sum.add_scalar(eps).sqrt();
    x.div(&norm)
}

/// Cosine triplet margin loss on 2D `[B, D]` embeddings:
/// `mean(clamp_min((1 - cos(a, p)) - (1 - cos(a, n)) + margin, 0.0))`.
pub fn triplet_loss(
    anchor: &Var,
    positive: &Var,
    negative: &Var,
    margin: f32,
) -> Result<Var, TensorError> {
    let a = l2_normalize(anchor, 1, 1e-6)?;
    let p = l2_normalize(positive, 1, 1e-6)?;
    let n = l2_normalize(negative, 1, 1e-6)?;

    let sim_pos = a.mul(&p)?.sum_axis(1, false)?;
    let sim_neg = a.mul(&n)?.sum_axis(1, false)?;
    // (1 - sim_pos) - (1 - sim_neg) + margin = sim_neg - sim_pos + margin
    let loss_per_item = sim_neg.sub(&sim_pos)?.add_scalar(margin).clamp_min(0.0);
    loss_per_item.mean_all()
}

/// Symmetric or query-to-positive InfoNCE contrastive loss with in-batch negatives.
/// `queries` and `positives` must have shape `[B, D]`.
pub fn infonce_loss(queries: &Var, positives: &Var, temperature: f32) -> Result<Var, TensorError> {
    let q_shape = queries.shape();
    let p_shape = positives.shape();
    if q_shape.len() != 2 || q_shape != p_shape {
        return Err(TensorError::InvalidShape(format!(
            "infonce_loss expects matching 2D [B, D] tensors, got {:?} and {:?}",
            q_shape, p_shape
        )));
    }
    let batch = q_shape[0];
    if batch == 0 {
        return Err(TensorError::EmptyInput("infonce_loss"));
    }
    let q_norm = l2_normalize(queries, 1, 1e-6)?;
    let p_norm = l2_normalize(positives, 1, 1e-6)?;
    let logits = q_norm.matmul(&p_norm.t()?)?.scale(1.0 / temperature);
    let targets: Vec<usize> = (0..batch).collect();
    cross_entropy(&logits, &targets, None)
}
