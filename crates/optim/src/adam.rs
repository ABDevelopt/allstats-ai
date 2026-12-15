use crate::Optimizer;
use allstats_autograd::Var;

struct AdamState {
    params: Vec<Var>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    decoupled_decay: bool,
    step_count: usize,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamState {
    fn new(
        params: Vec<Var>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        decoupled_decay: bool,
    ) -> Self {
        let m = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        Self {
            params,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            decoupled_decay,
            step_count: 0,
            m,
            v,
        }
    }

    fn step_impl(&mut self) {
        self.step_count += 1;
        let t = self.step_count as i32;
        let bias_corr1 = 1.0_f32 - self.beta1.powi(t);
        let bias_corr2 = 1.0_f32 - self.beta2.powi(t);

        for (idx, param) in self.params.iter().enumerate() {
            let Some(grad) = param.grad() else {
                continue;
            };
            let m_buf = &mut self.m[idx];
            let v_buf = &mut self.v[idx];
            param.with_data_mut(|data| {
                for i in 0..data.data.len() {
                    let mut g = grad.data[i];
                    if self.weight_decay != 0.0 {
                        if self.decoupled_decay {
                            data.data[i] -= self.lr * self.weight_decay * data.data[i];
                        } else {
                            g += self.weight_decay * data.data[i];
                        }
                    }
                    m_buf[i] = self.beta1 * m_buf[i] + (1.0 - self.beta1) * g;
                    v_buf[i] = self.beta2 * v_buf[i] + (1.0 - self.beta2) * g * g;
                    let m_hat = m_buf[i] / bias_corr1;
                    let v_hat = v_buf[i] / bias_corr2;
                    data.data[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
                }
            });
        }
    }
}

/// Adam optimizer (coupled L2 weight decay).
pub struct Adam(AdamState);

impl Adam {
    pub fn new(params: Vec<Var>, lr: f32) -> Self {
        Self::with_config(params, lr, 0.9, 0.999, 1e-8, 0.0)
    }

    pub fn with_config(
        params: Vec<Var>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Self {
        Self(AdamState::new(
            params,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            false,
        ))
    }
}

impl Optimizer for Adam {
    fn step(&mut self) {
        self.0.step_impl();
    }

    fn zero_grad(&self) {
        for p in &self.0.params {
            p.zero_grad();
        }
    }

    fn lr(&self) -> f32 {
        self.0.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.0.lr = lr;
    }
}

/// AdamW optimizer (decoupled weight decay).
pub struct AdamW(AdamState);

impl AdamW {
    pub fn new(params: Vec<Var>, lr: f32, weight_decay: f32) -> Self {
        Self::with_config(params, lr, 0.9, 0.999, 1e-8, weight_decay)
    }

    pub fn with_config(
        params: Vec<Var>,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Self {
        Self(AdamState::new(
            params,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            true,
        ))
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) {
        self.0.step_impl();
    }

    fn zero_grad(&self) {
        for p in &self.0.params {
            p.zero_grad();
        }
    }

    fn lr(&self) -> f32 {
        self.0.lr
    }

    fn set_lr(&mut self, lr: f32) {
        self.0.lr = lr;
    }
}
