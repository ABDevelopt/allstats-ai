use allstats_autograd::Var;
use allstats_nn::{cross_entropy_loss, Linear, Module};
use allstats_tensor::{SeededRng, TensorError};
use allstats_tokenizer::BPE_BASE_VOCAB;
use allstats_transformer::{TransformerConfig, TransformerEncoder};

/// Masked Language Modeling (MLM) wrapper around `TransformerEncoder`.
#[derive(Debug, Clone)]
pub struct MlmModel {
    pub encoder: TransformerEncoder,
    pub mlm_head: Linear,
}

impl MlmModel {
    pub fn new(config: TransformerConfig, rng: &mut SeededRng) -> Result<Self, String> {
        let d_model = config.d_model;
        let vocab_size = config.vocab_size;
        let encoder = TransformerEncoder::new(config, rng)?;
        let mlm_head = Linear::new(d_model, vocab_size, true, rng);
        Ok(Self { encoder, mlm_head })
    }

    /// Computes masked cross-entropy loss and masked-token top-1 accuracy.
    pub fn mlm_loss_and_acc(
        &self,
        masked_inputs: &[Vec<usize>],
        targets: &[Vec<usize>],
        pad_id: usize,
    ) -> Result<(Var, f32), TensorError> {
        let h = self.encoder.forward(masked_inputs, pad_id)?;
        let logits = self.mlm_head.forward(&h)?; // [B, T, V]
        let shape = logits.shape();
        let (b, t, v) = (shape[0], shape[1], shape[2]);

        let flat_logits = logits.reshape(vec![b * t, v])?;
        let mut flat_targets = Vec::with_capacity(b * t);
        for row in targets {
            if row.len() != t {
                return Err(TensorError::InvalidShape(
                    "MlmModel target row length mismatch".to_string(),
                ));
            }
            flat_targets.extend_from_slice(row);
        }

        let acc = compute_masked_accuracy(&flat_logits.data().data, &flat_targets, v, pad_id);
        let loss = cross_entropy_loss(&flat_logits, &flat_targets, Some(pad_id))?;
        Ok((loss, acc))
    }
}

impl Module for MlmModel {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut params = Vec::new();
        for (k, v) in self.encoder.named_parameters() {
            params.push((format!("encoder.{k}"), v));
        }
        for (k, v) in self.mlm_head.named_parameters() {
            params.push((format!("mlm_head.{k}"), v));
        }
        params
    }
}

/// Applies BERT-style 80/10/10 masking to a padded `[B, T]` batch of token IDs.
/// Unmasked and pad positions receive `pad_id` in `targets` (used as `ignore_index`).
pub fn mask_batch(
    seqs: &[Vec<usize>],
    vocab_size: usize,
    mask_id: usize,
    pad_id: usize,
    mask_prob: f32,
    rng: &mut SeededRng,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut masked_inputs = Vec::with_capacity(seqs.len());
    let mut targets = Vec::with_capacity(seqs.len());
    let rand_low = 4usize.min(vocab_size.saturating_sub(1));
    let rand_span = vocab_size.saturating_sub(rand_low).max(1);
    let _ = BPE_BASE_VOCAB;

    for row in seqs {
        let mut inp = row.clone();
        let mut tgt = vec![pad_id; row.len()];
        let mut valid_positions = Vec::new();
        let mut masked_count = 0usize;

        for (i, &tok) in row.iter().enumerate() {
            if tok == pad_id {
                continue;
            }
            valid_positions.push(i);
            if rng.next_f32() < mask_prob {
                tgt[i] = tok;
                masked_count += 1;
                let r = rng.next_f32();
                if r < 0.8 {
                    inp[i] = mask_id;
                } else if r < 0.9 {
                    inp[i] = rand_low + rng.gen_range(rand_span);
                }
            }
        }

        // Guarantee at least one masked token per non-empty sequence to avoid empty cross-entropy.
        if masked_count == 0 && !valid_positions.is_empty() {
            let pick = valid_positions[rng.gen_range(valid_positions.len())];
            tgt[pick] = row[pick];
            inp[pick] = mask_id;
        }

        masked_inputs.push(inp);
        targets.push(tgt);
    }

    (masked_inputs, targets)
}

fn compute_masked_accuracy(logits: &[f32], targets: &[usize], vocab: usize, pad_id: usize) -> f32 {
    let mut correct = 0usize;
    let mut total = 0usize;
    for (row_idx, &tgt) in targets.iter().enumerate() {
        if tgt == pad_id {
            continue;
        }
        let row = &logits[row_idx * vocab..(row_idx + 1) * vocab];
        let pred = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(pad_id);
        if pred == tgt {
            correct += 1;
        }
        total += 1;
    }
    if total == 0 {
        0.0
    } else {
        (correct as f32) / (total as f32)
    }
}
