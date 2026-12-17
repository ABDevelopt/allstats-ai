pub mod checkpoint;
pub mod layers;
pub mod loss;
pub mod module;
pub mod norm;
pub mod safetensors;

pub use checkpoint::{Checkpoint, CHECKPOINT_FORMAT_VERSION};
pub use layers::{Dropout, Embedding, Linear};
pub use loss::{cross_entropy_loss, infonce_loss, l2_normalize, mse_loss, triplet_loss};
pub use module::Module;
pub use norm::{LayerNorm, RMSNorm};
pub use safetensors::{
    load_safetensors, parse_safetensors_header, save_safetensors, SafetensorsTensorView,
};

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_autograd::{check_gradients, Var};
    use allstats_tensor::{JsonValue, SeededRng, Tensor};

    #[test]
    fn test_layernorm_and_rmsnorm_grad_check() {
        let mut rng = SeededRng::seed_from_u64(3);
        let x = Var::param(Tensor::randn(vec![2, 4], 0.5, 1.0, &mut rng));
        let ln = LayerNorm::new(4, 1e-5);
        let rms = RMSNorm::new(4, 1e-5);
        let w = Var::constant(Tensor::randn(vec![2, 4], 0.0, 0.5, &mut rng));

        let res_ln = check_gradients(
            "LayerNorm",
            &[&x, &ln.gamma, &ln.beta],
            || ln.forward(&x).unwrap().mul(&w).unwrap().sum_all(),
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(res_ln.is_ok(), "{res_ln:?}");

        let res_rms = check_gradients(
            "RMSNorm",
            &[&x, &rms.gamma],
            || rms.forward(&x).unwrap().mul(&w).unwrap().sum_all(),
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(res_rms.is_ok(), "{res_rms:?}");
    }

    #[test]
    fn test_triplet_and_infonce_grad_check() {
        let mut rng = SeededRng::seed_from_u64(19);
        let a = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.8, &mut rng));
        let p = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.8, &mut rng));
        let n = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.8, &mut rng));

        let res_triplet = check_gradients(
            "triplet_loss",
            &[&a, &p, &n],
            || triplet_loss(&a, &p, &n, 0.4).unwrap(),
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(res_triplet.is_ok(), "{res_triplet:?}");

        let res_infonce = check_gradients(
            "infonce_loss",
            &[&a, &p],
            || infonce_loss(&a, &p, 0.25).unwrap(),
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(res_infonce.is_ok(), "{res_infonce:?}");
    }

    #[test]
    fn test_checkpoint_roundtrip_and_shape_validation() {
        let mut rng = SeededRng::seed_from_u64(42);
        let l1 = Linear::new(3, 2, true, &mut rng);
        let ckpt = Checkpoint::from_module(
            &l1,
            10,
            42,
            JsonValue::object(vec![("tag", JsonValue::Str("unit".to_string()))]),
        );
        let path = std::env::temp_dir().join("allstats_test_ckpt.json");
        ckpt.save_to_file(&path).unwrap();

        let loaded = Checkpoint::load_from_file(&path).unwrap();
        let l2 = Linear::new(3, 2, true, &mut SeededRng::seed_from_u64(99));
        loaded.load_into(&l2).unwrap();
        assert_eq!(l1.weight.data(), l2.weight.data());
        assert_eq!(
            l1.bias.as_ref().unwrap().data(),
            l2.bias.as_ref().unwrap().data()
        );

        let wrong = Linear::new(4, 2, true, &mut rng);
        assert!(loaded.load_into(&wrong).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn test_safetensors_roundtrip_and_bounds_validation() {
        let mut rng = SeededRng::seed_from_u64(17);
        let t1 = Tensor::randn(vec![3, 5], 0.0, 1.0, &mut rng);
        let t2 = Tensor::new(vec![0.0, -1.25, 3.5, 42.0], vec![4]).unwrap();

        let mut tensors = std::collections::BTreeMap::new();
        tensors.insert("layer.weight".to_string(), t1.clone());
        tensors.insert("layer.bias".to_string(), t2.clone());

        let mut meta = std::collections::BTreeMap::new();
        meta.insert("format".to_string(), "allstats_safetensors_v1".to_string());
        meta.insert("step".to_string(), "100".to_string());

        let path = std::env::temp_dir().join("allstats_test_weights.safetensors");
        save_safetensors(&path, &tensors, &meta).unwrap();

        let (loaded, loaded_meta) = load_safetensors(&path).unwrap();
        assert_eq!(
            loaded_meta.get("format").map(String::as_str),
            Some("allstats_safetensors_v1")
        );
        assert_eq!(loaded_meta.get("step").map(String::as_str), Some("100"));
        assert_eq!(loaded.get("layer.weight"), Some(&t1));
        assert_eq!(loaded.get("layer.bias"), Some(&t2));

        // Truncated file must return Err
        let bad_path = std::env::temp_dir().join("allstats_test_bad.safetensors");
        let mut raw = std::fs::read(&path).unwrap();
        raw.truncate(raw.len() - 4);
        std::fs::write(&bad_path, raw).unwrap();
        assert!(load_safetensors(&bad_path).is_err());

        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(bad_path);
    }
}
