pub mod attention;
pub mod block;
pub mod config;
pub mod decoder;
pub mod encoder;
pub mod ffn;

pub use attention::{causal_mask, padding_mask, MultiHeadAttention};
pub use block::TransformerBlock;
pub use config::TransformerConfig;
pub use decoder::TransformerDecoder;
pub use encoder::TransformerEncoder;
pub use ffn::SwiGluFfn;

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_autograd::{check_gradients, no_grad, precompute_rope_freqs, Var};
    use allstats_nn::Module;
    use allstats_optim::{AdamW, Optimizer};
    use allstats_tensor::{SeededRng, Tensor};

    fn tiny_cfg() -> TransformerConfig {
        TransformerConfig {
            vocab_size: 32,
            d_model: 16,
            n_layers: 2,
            n_heads: 4,
            ffn_dim: 32,
            max_seq_len: 16,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
        }
    }

    #[test]
    fn test_decoder_causal_invariance() {
        let mut rng = SeededRng::seed_from_u64(42);
        let dec = TransformerDecoder::new(tiny_cfg(), &mut rng).unwrap();

        let seq_orig = vec![3usize, 7, 11, 5, 19, 24];
        let seq_mutated = vec![3usize, 7, 11, 5, 29, 1]; // mutate positions 4 and 5 only

        let (l1, l2) = no_grad(|| {
            (
                dec.forward_logits(&[seq_orig]).unwrap().data(),
                dec.forward_logits(&[seq_mutated]).unwrap().data(),
            )
        });

        let v = tiny_cfg().vocab_size;
        // Positions 0..=3 MUST remain strictly identical (diff < 1e-6)
        for pos in 0..=3 {
            for j in 0..v {
                let idx = pos * v + j;
                let diff = (l1.data[idx] - l2.data[idx]).abs();
                assert!(
                    diff < 1e-6,
                    "future token leaked to pos={pos}, vocab={j}, diff={diff}"
                );
            }
        }
        // Position 4 must differ because token[4] itself changed
        let pos4_diff: f32 = (0..v)
            .map(|j| (l1.data[4 * v + j] - l2.data[4 * v + j]).abs())
            .fold(0.0_f32, f32::max);
        assert!(pos4_diff > 1e-3);
    }

    #[test]
    fn test_encoder_padding_mask_invariance() {
        let mut rng = SeededRng::seed_from_u64(77);
        let enc = TransformerEncoder::new(tiny_cfg(), &mut rng).unwrap();
        let pad_id = 0usize;

        // Same valid prefix [3, 9, 14] with different pad lengths ([0] vs [0, 0, 0])
        let s1 = vec![3usize, 9, 14, 0];
        let s2 = vec![3usize, 9, 14, 0, 0, 0];

        let (h1, h2, p1, p2) = no_grad(|| {
            (
                enc.forward(std::slice::from_ref(&s1), pad_id)
                    .unwrap()
                    .data(),
                enc.forward(std::slice::from_ref(&s2), pad_id)
                    .unwrap()
                    .data(),
                enc.encode_pooled(&[s1], pad_id).unwrap().data(),
                enc.encode_pooled(&[s2], pad_id).unwrap().data(),
            )
        });

        let d = tiny_cfg().d_model;
        for pos in 0..3 {
            for j in 0..d {
                let diff = (h1.data[pos * d + j] - h2.data[pos * d + j]).abs();
                assert!(diff < 1e-5, "pad leaked at pos={pos}, dim={j}, diff={diff}");
            }
        }
        let pooled_diff = p1
            .data
            .iter()
            .zip(p2.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            pooled_diff < 1e-5,
            "pooled embedding changed under extra padding: diff={pooled_diff}"
        );
    }

    #[test]
    fn test_transformer_block_grad_check() {
        let mut rng = SeededRng::seed_from_u64(13);
        let d_model = 8;
        let block = TransformerBlock::new(d_model, 2, 12, 1e-5, &mut rng);
        let x = Var::param(Tensor::randn(vec![1, 3, d_model], 0.0, 0.5, &mut rng));
        let w = Var::constant(Tensor::randn(vec![1, 3, d_model], 0.0, 0.4, &mut rng));
        let (cos, sin) = precompute_rope_freqs(8, 4, 10_000.0);
        let mask = causal_mask(3);

        let res = check_gradients(
            "TransformerBlock",
            &[
                &x,
                &block.norm1.gamma,
                &block.attn.wq.weight,
                &block.attn.wo.weight,
                &block.ffn.w_gate.weight,
                &block.ffn.w_down.weight,
            ],
            || {
                block
                    .forward(&x, &cos, &sin, Some(&mask), 0)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum_all()
            },
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(res.is_ok(), "{res:?}");
    }

    #[test]
    fn test_decoder_overfit_checkpoint_and_resume() {
        let mut rng = SeededRng::seed_from_u64(42);
        let dec = TransformerDecoder::new(tiny_cfg(), &mut rng).unwrap();
        let inputs = vec![vec![2usize, 5, 9, 12, 15, 18, 21]];
        let targets = vec![vec![5usize, 9, 12, 15, 18, 21, 3]];

        let mut opt = AdamW::new(dec.parameters(), 0.03, 0.0);
        let init_loss = no_grad(|| {
            dec.loss(&inputs, &targets, None)
                .unwrap()
                .data()
                .item()
                .unwrap()
        });

        let mut mid_loss = init_loss;
        for _ in 0..20 {
            opt.zero_grad();
            let loss = dec.loss(&inputs, &targets, None).unwrap();
            mid_loss = loss.data().item().unwrap();
            loss.backward();
            opt.step();
        }
        assert!(mid_loss < init_loss * 0.7, "{init_loss} -> {mid_loss}");

        let ckpt_path = std::env::temp_dir().join("allstats_test_transformer_resume.json");
        dec.save_checkpoint(&ckpt_path, 20, 42).unwrap();

        let (resumed, ckpt) = TransformerDecoder::load_checkpoint(&ckpt_path).unwrap();
        assert_eq!(ckpt.step, 20);

        let orig_logits = no_grad(|| dec.forward_logits(&inputs).unwrap().data());
        let res_logits = no_grad(|| resumed.forward_logits(&inputs).unwrap().data());
        let max_diff = orig_logits
            .data
            .iter()
            .zip(res_logits.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-6, "resume logit parity failed: {max_diff}");

        let mut opt2 = AdamW::new(resumed.parameters(), 0.03, 0.0);
        let mut final_loss = mid_loss;
        for _ in 0..20 {
            opt2.zero_grad();
            let loss = resumed.loss(&inputs, &targets, None).unwrap();
            final_loss = loss.data().item().unwrap();
            loss.backward();
            opt2.step();
        }
        assert!(
            final_loss < mid_loss * 0.6,
            "resumed loss failed to drop: {mid_loss} -> {final_loss}"
        );
        let _ = std::fs::remove_file(ckpt_path);
    }

    #[test]
    fn test_decoder_safetensors_exact_parity() {
        let mut rng = SeededRng::seed_from_u64(101);
        let dec = TransformerDecoder::new(tiny_cfg(), &mut rng).unwrap();
        let st_path = std::env::temp_dir().join("allstats_test_decoder.safetensors");
        dec.save_safetensors(&st_path, 42, 101).unwrap();

        let (reloaded, meta) = TransformerDecoder::load_safetensors(&st_path).unwrap();
        assert_eq!(meta.get("step").map(String::as_str), Some("42"));

        let inputs = vec![vec![1usize, 5, 9, 14, 2]];
        let l1 = no_grad(|| dec.forward_logits(&inputs).unwrap().data());
        let l2 = no_grad(|| reloaded.forward_logits(&inputs).unwrap().data());
        let max_diff = l1
            .data
            .iter()
            .zip(l2.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-6, "safetensors reload logit diff={max_diff}");
        let _ = std::fs::remove_file(st_path);
    }
}
