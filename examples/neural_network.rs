use allstats_ai::autograd::{no_grad, Var};
use allstats_ai::nn::{mse_loss, Checkpoint, Linear, Module};
use allstats_ai::optim::{Adam, Optimizer, SGD};
use allstats_ai::tensor::{JsonValue, SeededRng, Tensor};
use std::time::Instant;

struct XorMlp {
    l1: Linear,
    l2: Linear,
}

impl XorMlp {
    fn new(hidden_dim: usize, rng: &mut SeededRng) -> Self {
        Self {
            l1: Linear::new(2, hidden_dim, true, rng),
            l2: Linear::new(hidden_dim, 1, true, rng),
        }
    }

    fn forward(&self, x: &Var) -> Var {
        let h = self.l1.forward(x).unwrap().gelu();
        self.l2.forward(&h).unwrap().sigmoid()
    }
}

impl Module for XorMlp {
    fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut out = Vec::new();
        for (k, v) in self.l1.named_parameters() {
            out.push((format!("l1.{k}"), v));
        }
        for (k, v) in self.l2.named_parameters() {
            out.push((format!("l2.{k}"), v));
        }
        out
    }
}

fn run_linear_regression() {
    println!("=== Experiment 1A: Linear Regression (y = 3x - 2) ===");
    let n = 40usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let x = -2.0_f32 + 4.0_f32 * (i as f32) / ((n - 1) as f32);
        xs.push(x);
        ys.push(3.0_f32 * x - 2.0_f32);
    }

    let x_var = Var::constant(Tensor::new(xs, vec![n, 1]).unwrap());
    let y_var = Var::constant(Tensor::new(ys, vec![n, 1]).unwrap());

    let mut rng = SeededRng::seed_from_u64(42);
    let layer = Linear::new(1, 1, true, &mut rng);
    let mut opt = SGD::new(layer.parameters(), 0.08, 0.9, 0.0);

    let mut first_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    for step in 0..400 {
        opt.zero_grad();
        let pred = layer.forward(&x_var).unwrap();
        let loss = mse_loss(&pred, &y_var).unwrap();
        let val = loss.data().item().unwrap();
        if step == 0 {
            first_loss = val;
        }
        if step % 100 == 0 || step == 399 {
            println!("  step {step:3}: mse = {val:.6}");
        }
        final_loss = val;
        loss.backward();
        opt.step();
    }

    let w = layer.weight.data().data[0];
    let b = layer.bias.as_ref().unwrap().data().data[0];
    println!("  learned: w = {w:.4}, b = {b:.4} (loss {first_loss:.6} -> {final_loss:.6})");
    assert!(final_loss < first_loss * 0.001);
    assert!((w - 3.0).abs() < 0.05, "expected w ~ 3.0, got {w}");
    assert!((b + 2.0).abs() < 0.05, "expected b ~ -2.0, got {b}");
}

fn run_xor() {
    println!("\n=== Experiment 1B: XOR Classification (2 -> 8 -> 1 MLP) ===");
    let x = Var::constant(
        Tensor::new(vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], vec![4, 2]).unwrap(),
    );
    let y = Var::constant(Tensor::new(vec![0.0, 1.0, 1.0, 0.0], vec![4, 1]).unwrap());

    let seed = 42u64;
    let mut rng = SeededRng::seed_from_u64(seed);
    let mlp = XorMlp::new(8, &mut rng);
    let mut opt = Adam::new(mlp.parameters(), 0.05);

    let steps = 1500usize;
    let mut first_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    for step in 0..steps {
        opt.zero_grad();
        let pred = mlp.forward(&x);
        let loss = mse_loss(&pred, &y).unwrap();
        let val = loss.data().item().unwrap();
        if step == 0 {
            first_loss = val;
        }
        if step % 300 == 0 || step == steps - 1 {
            println!("  step {step:4}: mse = {val:.6}");
        }
        final_loss = val;
        loss.backward();
        opt.step();
    }

    let preds = no_grad(|| mlp.forward(&x).data());
    let expected = [0.0_f32, 1.0, 1.0, 0.0];
    let mut correct = 0usize;
    for (i, (&p, &e)) in preds.data.iter().zip(expected.iter()).enumerate() {
        let cls = if p >= 0.5 { 1.0 } else { 0.0 };
        if (cls - e).abs() < 1e-6 {
            correct += 1;
        }
        println!("  sample {i}: pred = {p:.4} (class={cls:.0}, target={e:.0})");
    }
    println!("  accuracy: {correct}/4 (loss {first_loss:.6} -> {final_loss:.6})");
    assert_eq!(correct, 4, "XOR must achieve 4/4 accuracy");
    assert!(final_loss < 0.01, "XOR loss too high: {final_loss}");

    let ckpt_path = "checkpoints/neural_network_xor.json";
    let ckpt = Checkpoint::from_module(
        &mlp,
        steps,
        seed,
        JsonValue::object(vec![("task", JsonValue::Str("xor".to_string()))]),
    );
    ckpt.save_to_file(ckpt_path).unwrap();

    let loaded_ckpt = Checkpoint::load_from_file(ckpt_path).unwrap();
    let reloaded = XorMlp::new(8, &mut SeededRng::seed_from_u64(999));
    loaded_ckpt.load_into(&reloaded).unwrap();
    let reloaded_preds = no_grad(|| reloaded.forward(&x).data());
    let max_diff = preds
        .data
        .iter()
        .zip(reloaded_preds.data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("  checkpoint reload max prediction diff: {max_diff:.2e}");
    assert!(max_diff < 1e-6);
}

fn main() {
    let t0 = Instant::now();
    run_linear_regression();
    run_xor();
    println!(
        "\nCompleted neural_network in {:.2} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
