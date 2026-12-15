use crate::Optimizer;
use allstats_autograd::Var;

/// Stochastic Gradient Descent with optional momentum.
pub struct SGD {
    params: Vec<Var>,
    lr: f32,
    momentum: f32,
    weight_decay: f32,
    velocities: Vec<Option<Vec<f32>>>,
}

impl SGD {
    pub fn new(params: Vec<Var>, lr: f32, momentum: f32, weight_decay: f32) -> Self {
        let len = params.len();
        Self {
            params,
            lr,
            momentum,
            weight_decay,
            velocities: vec![None; len],
        }
    }
}

impl Optimizer for SGD {
    fn step(&mut self) {
        for (idx, param) in self.params.iter().enumerate() {
            let Some(grad) = param.grad() else {
                continue;
            };
            let vel_slot = &mut self.velocities[idx];
            param.with_data_mut(|t| {
                if self.momentum > 0.0 {
                    let v = vel_slot.get_or_insert_with(|| vec![0.0; t.data.len()]);
                    for i in 0..t.data.len() {
                        let g = grad.data[i] + self.weight_decay * t.data[i];
                        v[i] = self.momentum * v[i] + g;
                        t.data[i] -= self.lr * v[i];
                    }
                } else {
                    for i in 0..t.data.len() {
                        let g = grad.data[i] + self.weight_decay * t.data[i];
                        t.data[i] -= self.lr * g;
                    }
                }
            });
        }
    }

    fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    fn lr(&self) -> f32 {
        self.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}
