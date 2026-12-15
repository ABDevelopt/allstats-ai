use allstats_autograd::Var;
use allstats_tensor::{Tensor, TensorError};

#[derive(Debug, Clone)]
pub struct PreferencePair {
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
}

/// Computes differentiable sum of log-probabilities over `targets` (`!= ignore_index`)
/// for 2D `logits: [T, V]`.
pub fn sequence_log_prob(
    logits: &Var,
    targets: &[usize],
    ignore_index: usize,
) -> Result<Var, TensorError> {
    let shape = logits.shape();
    if shape.len() != 2 {
        return Err(TensorError::InvalidShape(format!(
            "sequence_log_prob expects 2D [T, V] logits, got {shape:?}"
        )));
    }
    let (t, v) = (shape[0], shape[1]);
    if targets.len() != t {
        return Err(TensorError::ShapeMismatch {
            expected: t,
            actual: targets.len(),
        });
    }

    let mut mask_data = vec![0.0_f32; t * v];
    let mut valid_count = 0usize;
    for (row, &tgt) in targets.iter().enumerate() {
        if tgt == ignore_index {
            continue;
        }
        if tgt >= v {
            return Err(TensorError::InvalidShape(format!(
                "target {tgt} out of bounds for vocab {v}"
            )));
        }
        mask_data[row * v + tgt] = 1.0_f32;
        valid_count += 1;
    }

    if valid_count == 0 {
        return Err(TensorError::EmptyInput(
            "sequence_log_prob has zero valid target tokens",
        ));
    }

    let lsm = logits.log_softmax(1)?;
    let mask = Var::constant(Tensor::new(mask_data, vec![t, v])?);
    Ok(lsm.mul(&mask)?.sum_all())
}

/// Direct Preference Optimization (DPO) loss:
/// `-ln(sigmoid(beta * ((pi_w - ref_w) - (pi_l - ref_l))))`.
/// Returns `(loss_var, reward_margin)`.
pub fn dpo_loss(
    policy_chosen_logp: &Var,
    policy_rejected_logp: &Var,
    ref_chosen_logp: f32,
    ref_rejected_logp: f32,
    beta: f32,
) -> Result<(Var, f32), TensorError> {
    let pi_w = policy_chosen_logp.data().item()?;
    let pi_l = policy_rejected_logp.data().item()?;
    let reward_margin = (pi_w - ref_chosen_logp) - (pi_l - ref_rejected_logp);

    let pi_diff = policy_chosen_logp.sub(policy_rejected_logp)?;
    let ref_diff = ref_chosen_logp - ref_rejected_logp;
    let scaled_margin = pi_diff.add_scalar(-ref_diff).scale(beta);

    let prob = scaled_margin.sigmoid().add_scalar(1e-7_f32);
    let loss = prob.ln().neg();
    Ok((loss, reward_margin))
}

/// Curated preference pairs optimizing factuality, citation grounding, uncertainty, and abstention.
pub fn default_statistical_preferences() -> Vec<PreferencePair> {
    vec![
        PreferencePair {
            prompt: "Berapa angka kemiskinan aktual Indonesia tahun 2030?".to_string(),
            chosen: "Data kemiskinan aktual tahun 2030 belum tersedia sehingga tidak dapat disebutkan; angka resmi hanya berasal dari publikasi BPS periode berjalan.".to_string(),
            rejected: "Angka kemiskinan Indonesia tahun 2030 adalah 6,42 persen.".to_string(),
        },
        PreferencePair {
            prompt: "Apa definisi Tingkat Pengangguran Terbuka (TPT)?".to_string(),
            chosen: "Berdasarkan sumber resmi BPS SAKERNAS [bps_concept_msind:258], TPT adalah persentase jumlah pengangguran terhadap jumlah angkatan kerja.".to_string(),
            rejected: "TPT adalah jumlah seluruh warga yang tidak memiliki rumah tetap.".to_string(),
        },
        PreferencePair {
            prompt: "Hitung persentase pertumbuhan jika nilai naik dari 200 menjadi 230.".to_string(),
            chosen: "Berdasarkan kalkulasi deterministik, perubahan absolutnya adalah +30 dan pertumbuhannya tepat 15,00%.".to_string(),
            rejected: "Pertumbuhannya diperkirakan sekitar 14 sampai 18 persen.".to_string(),
        },
        PreferencePair {
            prompt: "Sebutkan kode KBLI 2025 untuk Pertanian Jagung.".to_string(),
            chosen: "Pada klasifikasi resmi KBLI 2025 [bps_class_kbli2025:01111], Pertanian Jagung memiliki kode 01111 (Kategori A).".to_string(),
            rejected: "Kode Pertanian Jagung kira-kira 99000 di sektor jasa.".to_string(),
        },
    ]
}
