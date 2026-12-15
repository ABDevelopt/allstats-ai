/// Deterministic pseudo-random number generator (`SplitMix64` + `Xoshiro256**`).
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: [u64; 4],
    spare_normal: Option<f32>,
}

impl SeededRng {
    /// Creates a deterministic generator from a 64-bit seed.
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut sm = seed;
        let mut next_splitmix = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let s0 = next_splitmix();
        let s1 = next_splitmix();
        let s2 = next_splitmix();
        let s3 = next_splitmix();
        let state = if (s0 | s1 | s2 | s3) == 0 {
            [1, 2, 3, 4]
        } else {
            [s0, s1, s2, s3]
        };
        Self {
            state,
            spare_normal: None,
        }
    }

    /// Generates the next uniform `u64` via `Xoshiro256**`.
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.state[1].wrapping_mul(5))
            .rotate_left(7)
            .wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        let bits = self.next_u64() >> 40;
        (bits as f32) / ((1u32 << 24) as f32)
    }

    /// Generates a uniform `f32` in `[low, high)`.
    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.next_f32()
    }

    /// Generates a normal `f32` with given `mean` and `std` via Box-Muller transform.
    pub fn normal(&mut self, mean: f32, std: f32) -> f32 {
        if let Some(z1) = self.spare_normal.take() {
            return mean + std * z1;
        }
        let u1 = self.next_f32().max(1e-7_f32);
        let u2 = self.next_f32();
        let r = (-2.0_f32 * u1.ln()).sqrt();
        let theta = 2.0_f32 * std::f32::consts::PI * u2;
        let z0 = r * theta.cos();
        let z1 = r * theta.sin();
        self.spare_normal = Some(z1);
        mean + std * z0
    }

    /// Generates a random index in `0..upper`.
    pub fn gen_range(&mut self, upper: usize) -> usize {
        assert!(upper > 0, "upper bound must be > 0");
        (self.next_u64() as usize) % upper
    }

    /// In-place Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }

    /// Samples an index from a discrete probability distribution (assumed non-negative).
    pub fn sample_categorical(&mut self, probs: &[f32]) -> usize {
        assert!(!probs.is_empty(), "probabilities must not be empty");
        let total: f32 = probs
            .iter()
            .copied()
            .filter(|p| p.is_finite() && *p > 0.0)
            .sum();
        if total <= 0.0 {
            return self.gen_range(probs.len());
        }
        let target = self.next_f32() * total;
        let mut cdf = 0.0_f32;
        for (idx, &p) in probs.iter().enumerate() {
            if p.is_finite() && p > 0.0 {
                cdf += p;
                if target <= cdf {
                    return idx;
                }
            }
        }
        probs.len() - 1
    }
}
