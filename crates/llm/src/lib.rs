pub mod bigram;

pub use bigram::{BigramConfig, BigramLM};

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_nn::{cross_entropy_loss, Module};
    use allstats_optim::{AdamW, Optimizer};
    use allstats_tensor::SeededRng;
    use allstats_tokenizer::{CharTokenizer, Tokenizer};

    #[test]
    fn test_bigram_learns_and_bundle_reload_exact_parity() {
        let text = "tingkat pengangguran terbuka di indonesia diukur setiap semester. \
                    tingkat kemiskinan dihitung berdasarkan garis kemiskinan nasional.";
        let mut tok = CharTokenizer::new();
        tok.fit(&[text]);
        let ids = tok.encode(text);
        let inputs = &ids[..ids.len() - 1];
        let targets = &ids[1..];

        let mut rng = SeededRng::seed_from_u64(42);
        let model = BigramLM::new(
            BigramConfig {
                vocab_size: tok.vocab_size(),
                embed_dim: 24,
            },
            &mut rng,
        );
        let mut opt = AdamW::new(model.parameters(), 0.05, 0.0);

        let initial_loss = model
            .forward_logits(inputs)
            .and_then(|l| cross_entropy_loss(&l, targets, None))
            .unwrap()
            .data()
            .item()
            .unwrap();

        let mut final_loss = initial_loss;
        for _ in 0..80 {
            opt.zero_grad();
            let logits = model.forward_logits(inputs).unwrap();
            let loss = cross_entropy_loss(&logits, targets, None).unwrap();
            final_loss = loss.data().item().unwrap();
            loss.backward();
            opt.step();
        }
        assert!(
            final_loss < initial_loss * 0.65,
            "Bigram loss did not drop enough: {initial_loss} -> {final_loss}"
        );

        let bundle_path = std::env::temp_dir().join("allstats_test_bigram_bundle.json");
        model.save_bundle(&bundle_path, &tok, 80, 42).unwrap();
        let (reloaded, reloaded_tok, ckpt) = BigramLM::load_bundle(&bundle_path).unwrap();
        assert_eq!(ckpt.step, 80);
        assert_eq!(reloaded_tok.vocab_size(), tok.vocab_size());

        let orig_logits = model.forward_logits(inputs).unwrap().data();
        let rel_logits = reloaded.forward_logits(inputs).unwrap().data();
        let max_diff = orig_logits
            .data
            .iter()
            .zip(rel_logits.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-6, "reload logit diff={max_diff}");

        let g1 = reloaded
            .generate(
                &reloaded_tok,
                "tingkat ",
                20,
                0.8,
                Some(5),
                &mut SeededRng::seed_from_u64(123),
            )
            .unwrap();
        let g2 = reloaded
            .generate(
                &reloaded_tok,
                "tingkat ",
                20,
                0.8,
                Some(5),
                &mut SeededRng::seed_from_u64(123),
            )
            .unwrap();
        assert_eq!(g1, g2);
        let _ = std::fs::remove_file(bundle_path);
    }
}
