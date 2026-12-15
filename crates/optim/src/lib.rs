pub mod adam;
pub mod scheduler;
pub mod sgd;

pub use adam::{Adam, AdamW};
pub use scheduler::WarmupCosineScheduler;
pub use sgd::SGD;

use allstats_autograd::Var;

/// Common interface for gradient-based optimizers.
pub trait Optimizer {
    fn step(&mut self);
    fn zero_grad(&self);
    fn lr(&self) -> f32;
    fn set_lr(&mut self, lr: f32);
}

/// Clips the global L2 norm of all parameter gradients in-place and returns the pre-clip norm.
pub fn clip_grad_norm(params: &[Var], max_norm: f32) -> f32 {
    assert!(max_norm > 0.0, "max_norm must be > 0");
    let mut sq_sum = 0.0_f32;
    for p in params {
        if let Some(g) = p.grad() {
            for &v in &g.data {
                sq_sum += v * v;
            }
        }
    }
    let total_norm = sq_sum.sqrt();
    if total_norm > max_norm {
        let scale = max_norm / (total_norm + 1e-6);
        for p in params {
            p.scale_grad(scale);
        }
    }
    total_norm
}

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_tensor::Tensor;

    #[test]
    fn test_clip_grad_norm_scales_down() {
        let p = Var::param(Tensor::new(vec![3.0, 4.0], vec![2]).unwrap());
        let loss = p.mul(&p).unwrap().sum_all().scale(0.5); // grad = [3.0, 4.0], norm = 5.0
        loss.backward();

        let pre_norm = clip_grad_norm(std::slice::from_ref(&p), 1.0);
        assert!((pre_norm - 5.0).abs() < 1e-5);
        let clipped = p.grad().unwrap();
        let new_norm: f32 = clipped.data.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((new_norm - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_adamw_overfit_quadratic() {
        let x = Var::param(Tensor::new(vec![5.0, -3.0], vec![2]).unwrap());
        let mut opt = AdamW::new(vec![x.clone()], 0.2, 0.0);
        for _ in 0..200 {
            opt.zero_grad();
            let loss = x.mul(&x).unwrap().sum_all();
            loss.backward();
            opt.step();
        }
        let val = x.data();
        assert!(
            val.data[0].abs() < 0.05 && val.data[1].abs() < 0.05,
            "val={:?}",
            val.data
        );
    }

    #[test]
    fn test_scheduler_warmup_and_decay() {
        let sched = WarmupCosineScheduler::new(0.1, 0.01, 10, 100);
        assert!((sched.lr_at(0) - 0.01).abs() < 1e-6);
        assert!((sched.lr_at(9) - 0.1).abs() < 1e-6);
        assert!((sched.lr_at(10) - 0.1).abs() < 1e-6);
        assert!(sched.lr_at(55) < 0.1 && sched.lr_at(55) > 0.01);
        assert!((sched.lr_at(100) - 0.01).abs() < 1e-6);
    }
}
