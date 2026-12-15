use allstats_ai::llm::{BigramConfig, BigramLM};
use allstats_ai::nn::{cross_entropy_loss, Module};
use allstats_ai::optim::{clip_grad_norm, AdamW, Optimizer, WarmupCosineScheduler};
use allstats_ai::tensor::SeededRng;
use allstats_ai::tokenizer::{CharTokenizer, Tokenizer};
use std::time::Instant;

const CORPUS: &str = "\
Tingkat pengangguran terbuka mengukur persentase jumlah pengangguran terhadap total angkatan kerja. \
Tingkat partisipasi angkatan kerja menunjukkan proporsi penduduk usia kerja yang aktif bekerja atau mencari pekerjaan. \
Inflasi diukur melalui perubahan indeks harga konsumen yang mencerminkan perkembangan harga barang dan jasa rumah tangga. \
Inflasi inti mencerminkan komponen harga yang dipengaruhi faktor fundamental ekonomi dan bersifat persisten. \
Pertumbuhan ekonomi diukur menggunakan produk domestik regional bruto atas dasar harga konstan untuk melihat produksi riil. \
Persentase penduduk miskin dihitung berdasarkan garis kemiskinan makanan dan bukan makanan per kapita per bulan. \
Indeks kedalaman kemiskinan menunjukkan rata rata kesenjangan pengeluaran penduduk miskin terhadap garis kemiskinan. \
Indeks pembangunan manusia mencakup dimensi umur panjang hidup sehat pengetahuan dan standar hidup layak. \
Rasio gini digunakan untuk mengevaluasi tingkat ketimpangan distribusi pengeluaran penduduk antar kelompok. \
Nilai tukar petani membandingkan indeks harga yang diterima petani dengan indeks harga yang dibayar petani. \
Produksi padi dihitung dari perkalian luas panen kerangka sampel area dan angka produktivitas ubinan. \
Tingkat penghunian kamar hotel menggambarkan persentase malam kamar terpakai terhadap kapasitas kamar tersedia. \
Neraca perdagangan mencatat selisih nilai ekspor barang dan nilai impor barang pada periode pengamatan.\n";

fn eval_loss(model: &BigramLM, ids: &[usize]) -> f32 {
    allstats_ai::autograd::no_grad(|| {
        let inputs = &ids[..ids.len() - 1];
        let targets = &ids[1..];
        let logits = model.forward_logits(inputs).unwrap();
        cross_entropy_loss(&logits, targets, None)
            .unwrap()
            .data()
            .item()
            .unwrap()
    })
}

fn main() {
    let t0 = Instant::now();

    // Repeat clean synthetic corpus for stable char-bigram mini-batch training and split 85/15.
    let full_text = CORPUS.repeat(4);
    let chars: Vec<char> = full_text.chars().collect();
    let split = (chars.len() * 85) / 100;
    let train_text: String = chars[..split].iter().collect();
    let val_text: String = chars[split..].iter().collect();

    let mut tokenizer = CharTokenizer::new();
    tokenizer.fit(&[&train_text]);
    let vocab_size = tokenizer.vocab_size();
    let expected_init = (vocab_size as f32).ln();

    let train_ids = tokenizer.encode(&train_text);
    let val_ids = tokenizer.encode(&val_text);
    println!(
        "CharTokenizer vocab = {vocab_size}, train_tokens = {}, val_tokens = {}, ln(V) = {expected_init:.4}",
        train_ids.len(),
        val_ids.len()
    );

    let seed = 42u64;
    let mut rng = SeededRng::seed_from_u64(seed);
    let model = BigramLM::new(
        BigramConfig {
            vocab_size,
            embed_dim: 32,
        },
        &mut rng,
    );

    let init_train_loss = eval_loss(&model, &train_ids);
    let init_val_loss = eval_loss(&model, &val_ids);
    println!("Initial loss: train = {init_train_loss:.4}, val = {init_val_loss:.4}");

    let steps = 400usize;
    let batch_size = 16usize;
    let seq_len = 32usize;
    let scheduler = WarmupCosineScheduler::new(0.04, 0.004, 40, steps);
    let params = model.parameters();
    let mut opt = AdamW::new(params.clone(), scheduler.lr_at(0), 0.01);

    let max_start = train_ids.len() - seq_len - 1;
    let mut total_tokens_processed = 0usize;
    let train_t0 = Instant::now();

    for step in 0..steps {
        opt.set_lr(scheduler.lr_at(step));
        opt.zero_grad();

        let mut batch_inputs = Vec::with_capacity(batch_size * seq_len);
        let mut batch_targets = Vec::with_capacity(batch_size * seq_len);
        for _ in 0..batch_size {
            let start = rng.gen_range(max_start);
            batch_inputs.extend_from_slice(&train_ids[start..start + seq_len]);
            batch_targets.extend_from_slice(&train_ids[start + 1..start + 1 + seq_len]);
        }
        total_tokens_processed += batch_inputs.len();

        let logits = model.forward_logits(&batch_inputs).unwrap();
        let loss = cross_entropy_loss(&logits, &batch_targets, None).unwrap();
        loss.backward();
        clip_grad_norm(&params, 1.0);
        opt.step();

        if step % 100 == 0 || step == steps - 1 {
            let train_l = eval_loss(&model, &train_ids);
            let val_l = eval_loss(&model, &val_ids);
            println!(
                "  step {step:3}: lr={:.4} train_loss={train_l:.4} val_loss={val_l:.4}",
                opt.lr()
            );
        }
    }

    let train_secs = train_t0.elapsed().as_secs_f64();
    let final_train_loss = eval_loss(&model, &train_ids);
    let final_val_loss = eval_loss(&model, &val_ids);
    println!("Final loss: train = {final_train_loss:.4}, val = {final_val_loss:.4}");
    assert!(
        final_train_loss < init_train_loss * 0.72,
        "train loss did not drop enough: {init_train_loss} -> {final_train_loss}"
    );
    assert!(
        final_val_loss < init_val_loss * 0.72,
        "val loss did not drop enough: {init_val_loss} -> {final_val_loss}"
    );

    let bundle_path = "checkpoints/language_model.json";
    model
        .save_bundle(bundle_path, &tokenizer, steps, seed)
        .unwrap();
    let (reloaded, reloaded_tok, ckpt) = BigramLM::load_bundle(bundle_path).unwrap();
    assert_eq!(ckpt.step, steps);

    let probe = &val_ids[..val_ids.len().min(64)];
    let orig_logits = model.forward_logits(probe).unwrap().data();
    let rel_logits = reloaded.forward_logits(probe).unwrap().data();
    let max_diff = orig_logits
        .data
        .iter()
        .zip(rel_logits.data.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("Bundle reload max logit diff: {max_diff:.2e}");
    assert!(max_diff < 1e-6);

    let mut gen_rng = SeededRng::seed_from_u64(2026);
    for prompt in ["Tingkat ", "Inflasi "] {
        let sample = reloaded
            .generate(&reloaded_tok, prompt, 80, 0.8, Some(8), &mut gen_rng)
            .unwrap();
        println!("Generated (\"{prompt}\"): {sample}");
    }

    let steps_per_sec = (steps as f64) / train_secs;
    let tokens_per_sec = (total_tokens_processed as f64) / train_secs;
    println!(
        "\nBenchmark: {steps} steps, {total_tokens_processed} tokens in {:.2} ms ({steps_per_sec:.1} steps/s, {tokens_per_sec:.0} tokens/s)",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
