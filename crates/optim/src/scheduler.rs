/// Linear warmup followed by cosine decay learning rate schedule.
#[derive(Debug, Clone)]
pub struct WarmupCosineScheduler {
    pub base_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl WarmupCosineScheduler {
    pub fn new(base_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        assert!(total_steps > 0, "total_steps must be > 0");
        Self {
            base_lr,
            min_lr,
            warmup_steps,
            total_steps,
        }
    }

    /// Returns the learning rate at 0-indexed `step`.
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            let frac = ((step + 1) as f32) / (self.warmup_steps as f32);
            return self.base_lr * frac;
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = (self.total_steps.saturating_sub(self.warmup_steps)).max(1);
        let progress = ((step - self.warmup_steps) as f32) / (decay_steps as f32);
        let cosine = 0.5_f32 * (1.0_f32 + (std::f32::consts::PI * progress).cos());
        self.min_lr + (self.base_lr - self.min_lr) * cosine
    }
}
