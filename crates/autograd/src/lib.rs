pub mod grad_check;
pub mod ops;
pub mod var;

pub use grad_check::check_gradients;
pub use ops::{cross_entropy, embedding_lookup, precompute_rope_freqs, rope_apply};
pub use var::{is_grad_enabled, no_grad, unbroadcast, Var};

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_tensor::{SeededRng, Tensor};

    #[test]
    fn test_roadmap_example_z_equals_ab_plus_c() {
        let a = Var::param(Tensor::scalar(3.0));
        let b = Var::param(Tensor::scalar(-2.0));
        let c = Var::param(Tensor::scalar(5.0));

        let z = a.mul(&b).unwrap().add(&c).unwrap();
        z.backward();

        assert!((a.grad().unwrap().item().unwrap() - (-2.0)).abs() < 1e-6);
        assert!((b.grad().unwrap().item().unwrap() - 3.0).abs() < 1e-6);
        assert!((c.grad().unwrap().item().unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_repeated_parameter_diamond_dag() {
        // y = x * x + 3 * x => dy/dx = 2*x + 3
        let x = Var::param(Tensor::new(vec![1.5, -2.0, 0.5], vec![3]).unwrap());
        let check = check_gradients(
            "diamond_dag",
            &[&x],
            || {
                let x2 = x.mul(&x).unwrap();
                let three_x = x.scale(3.0);
                x2.add(&three_x).unwrap().sum_all()
            },
            1e-3,
            2e-3,
            2e-2,
        );
        assert!(check.is_ok(), "{check:?}");

        x.zero_grad();
        let y = x.mul(&x).unwrap().add(&x.scale(3.0)).unwrap().sum_all();
        y.backward();
        let g = x.grad().unwrap().data;
        assert!((g[0] - 6.0).abs() < 1e-5);
        assert!((g[1] - (-1.0)).abs() < 1e-5);
        assert!((g[2] - 4.0).abs() < 1e-5);
    }

    #[test]
    fn test_broadcast_and_batched_matmul_grad_check() {
        let mut rng = SeededRng::seed_from_u64(7);
        let a = Var::param(Tensor::randn(vec![2, 1, 3, 4], 0.0, 0.8, &mut rng));
        let b = Var::param(Tensor::randn(vec![1, 2, 4, 2], 0.0, 0.8, &mut rng));
        let bias = Var::param(Tensor::randn(vec![2], 0.0, 0.5, &mut rng));

        let res = check_gradients(
            "batched_matmul_broadcast",
            &[&a, &b, &bias],
            || {
                let mm = a.matmul(&b).unwrap();
                let shifted = mm.add(&bias).unwrap();
                shifted.gelu().mean_all().unwrap()
            },
            1e-3,
            3e-3,
            2e-2,
        );
        assert!(res.is_ok(), "{res:?}");
    }

    #[test]
    fn test_embedding_lookup_duplicate_indices_grad_check() {
        let mut rng = SeededRng::seed_from_u64(11);
        let table = Var::param(Tensor::randn(vec![5, 4], 0.0, 0.5, &mut rng));
        let w = Var::param(Tensor::randn(vec![4, 3], 0.0, 0.5, &mut rng));
        let indices = vec![1usize, 3, 1, 0, 3]; // duplicated tokens 1 and 3

        let res = check_gradients(
            "embedding_dup",
            &[&table, &w],
            || {
                let emb = embedding_lookup(&table, &indices, &[5]).unwrap();
                emb.matmul(&w).unwrap().silu().sum_all()
            },
            1e-3,
            3e-3,
            2e-2,
        );
        assert!(res.is_ok(), "{res:?}");
    }

    #[test]
    fn test_activations_softmax_and_cross_entropy_grad_check() {
        let mut rng = SeededRng::seed_from_u64(99);
        let x = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.7, &mut rng));
        let targets = vec![2usize, 0, 3];

        let res_ce = check_gradients(
            "cross_entropy_ignore",
            &[&x],
            || cross_entropy(&x, &targets, Some(0)).unwrap(),
            1e-3,
            3e-3,
            2e-2,
        );
        assert!(res_ce.is_ok(), "{res_ce:?}");

        let w = Var::param(Tensor::new(vec![0.4, -0.7, 1.1, -0.3, 0.9, 0.2], vec![2, 3]).unwrap());
        let target_w =
            Var::constant(Tensor::new(vec![1.0, -0.5, 0.2, 0.8, 0.1, -0.4], vec![2, 3]).unwrap());

        let res_act = check_gradients(
            "activations_softmax",
            &[&w],
            || {
                let a = w.sigmoid().add(&w.tanh()).unwrap();
                let b = a.relu().add(&w.log_softmax(1).unwrap()).unwrap();
                let c = b.softmax(1).unwrap().sub(&target_w).unwrap();
                c.powf(2.0).mean_all().unwrap()
            },
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(res_act.is_ok(), "{res_act:?}");
    }

    #[test]
    fn test_no_grad_disables_graph() {
        let x = Var::param(Tensor::scalar(2.0));
        let y = no_grad(|| x.mul(&x).unwrap());
        assert!(!y.requires_grad());
    }

    #[test]
    fn test_rope_apply_grad_check() {
        let mut rng = SeededRng::seed_from_u64(55);
        let x = Var::param(Tensor::randn(vec![2, 2, 4, 6], 0.0, 0.7, &mut rng));
        let w = Var::constant(Tensor::randn(vec![2, 2, 4, 6], 0.0, 0.5, &mut rng));
        let (cos, sin) = precompute_rope_freqs(16, 6, 10000.0);

        for start_pos in [0usize, 3] {
            let res = check_gradients(
                "rope_apply",
                &[&x],
                || {
                    rope_apply(&x, &cos, &sin, start_pos)
                        .unwrap()
                        .mul(&w)
                        .unwrap()
                        .sum_all()
                },
                1e-3,
                3e-3,
                2e-2,
            );
            assert!(res.is_ok(), "start_pos={start_pos}: {res:?}");
        }
    }
}
