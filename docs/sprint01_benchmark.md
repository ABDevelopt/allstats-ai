# Allstats AI — Sprint 01 Benchmark & Verification Report

Fondasi **Allstats AI** dibangun menggunakan **100% Pure Rust (`std`-only, zero external dependencies)** pada CPU tanpa pretrained weights eksternal.

## 1. Struktur Workspace

| Crate / File | Peran |
|---|---|
| `crates/tensor` (`allstats-tensor`) | Tensor f32 C-contiguous, broadcasting NumPy-style, matmul 2D & N-D batched, reduksi, softmax/log-softmax stabil, PRNG deterministik (`SplitMix64` + `Xoshiro256**`), dan parser/serializer JSON internal (`JsonValue`) |
| `crates/autograd` (`allstats-autograd`) | Reverse-mode autodiff (`Var`, DAG, topological sort, gradient accumulation, `unbroadcast`, `no_grad`, `embedding_lookup` scatter-add, fused `cross_entropy`, finite-difference `grad_check`) |
| `crates/nn` (`allstats-nn`) | `Module`, `Linear`, `Embedding`, `Dropout`, `LayerNorm`, `RMSNorm`, `mse_loss`, `cross_entropy_loss`, `l2_normalize`, `triplet_loss`, `infonce_loss`, dan `Checkpoint` JSON berversi |
| `crates/optim` (`allstats-optim`) | `SGD` (momentum), `Adam`, `AdamW` (decoupled weight decay), `clip_grad_norm`, dan `WarmupCosineScheduler` |
| `crates/tokenizer` (`allstats-tokenizer`) | `WordTokenizer` (menjaga desimal/tahun seperti `12,5`, `2025`, fallback `<unk>`) dan `CharTokenizer` (Unicode penuh + `<pad>/<unk>/<bos>/<eos>`) |
| `crates/embedding` (`allstats-embedding`) | `EmbeddingModel` (masked mean pooling + L2 normalization) dan `SemanticIndex` (top-k cosine similarity) |
| `crates/llm` (`allstats-llm`) | `BigramLM` (`Embedding -> Linear`), autoregressive `generate` (temperature + top-k), dan `save_bundle` / `load_bundle` |
| `examples/` | `neural_network.rs`, `semantic_search.rs`, `language_model.rs` |
| `tests/scripts/generate_tensor_parity.py` | Generator golden fixture numerik dari PyTorch/NumPy (`tests/fixtures/tensor_parity.json`) |

## 2. Cara Menjalankan

```powershell
# 1. Regenerasi fixture parity PyTorch (opsional jika fixture sudah tersedia)
python tests/scripts/generate_tensor_parity.py

# 2. Format, clippy, dan seluruh unit + parity + gradient-check tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -j 1 -- -D warnings
cargo test --workspace -j 1

# 3. Tiga program target Sprint 01 (--release)
cargo run --release -j 1 --example neural_network
cargo run --release -j 1 --example semantic_search
cargo run --release -j 1 --example language_model
```

> Catatan: Flag `-j 1` disarankan pada mesin dengan RAM terbatas (~10 GB) untuk mencegah kelelahan paging file Windows saat mengompilasi semua crate secara paralel.

## 3. Hasil Terukur (AMD Ryzen 3 5300U, CPU-only, RAM 9.9 GB)

### A. Quality & Numerical Gates
- `cargo fmt --all -- --check`: **Lolos (0 diff)**
- `cargo clippy --workspace --all-targets -j 1 -- -D warnings`: **Lolos (0 warnings)**
- `cargo test --workspace -j 1`: **22/22 test lolos**
  - `allstats-tensor`: 5 unit tests + 1 suite `parity.rs` mencakup **20 operasi** (broadcasting, reshape, transpose, 2D/3D batched matmul, sum/mean/var, exp/ln/sqrt, softmax/log_softmax, GELU, SiLU) cocok dengan PyTorch (`atol = 1e-5`).
  - `allstats-autograd`: 6 finite-difference gradient check suites (`z = a*b+c`, diamond DAG/parameter berulang, batched matmul + broadcast, `embedding_lookup` duplikat, aktivasi/softmax, `cross_entropy`).
  - `allstats-nn`: 3 tests (gradient check `LayerNorm`, `RMSNorm`, `triplet_loss`, `infonce_loss`, serta checkpoint round-trip & validasi shape).
  - `allstats-optim`: 3 tests (`clip_grad_norm`, `AdamW` overfit, `WarmupCosineScheduler`).
  - `allstats-tokenizer`: 2 tests (`WordTokenizer` angka/OOV, `CharTokenizer` Unicode round-trip).
  - `allstats-embedding`: 2 tests (InfoNCE + unseen/OOV retrieval, Triplet loss).
  - `allstats-llm`: 1 test (penurunan loss bigram, reload logit parity `< 1e-6`, determinisme seed).

### B. Tiga Target Program (`--release`)

1. **`neural_network`** (durasi **88.84 ms**)
   - Linear Regression (`y = 3x - 2`): MSE `31.651926 -> 0.000000`, bobot terpelajar `w = 3.0000, b = -2.0000`.
   - XOR (`2 -> 8 -> 1`): MSE `0.247194 -> 0.000007`, akurasi **4/4 (100%)**, *checkpoint reload max diff* `0.00e0`.

2. **`semantic_search`** (durasi **390.65 ms**)
   - Korpus konsep statistik Indonesia sintetis (16 indikator BPS, 0% PII), `WordTokenizer` vocab = `175`.
   - InfoNCE loss: `1.1576 -> 0.0141`.
   - Evaluasi query *unseen*: Recall@1 naik dari `37.50%` menjadi **`68.75%`**, Recall@3 naik dari `62.50%` menjadi **`87.50%`**.
   - Query OOV (`"berapa kenaikan harga konsumen rumah tangga zzz_oov_2026?"` dan 100% OOV) menghasilkan skor finite (`#1 bps_05 inflasi, score=0.7017`) tanpa `NaN`/panic; *checkpoint reload max diff* `0.00e0`.

3. **`language_model`** (durasi **1.25–1.31 s**, throughput **162.234 – 170.132 tokens/s**, **316.9 – 332.3 steps/s**)
   - `CharTokenizer` vocab = `34` ($\ln(V) = 3.5264$), split 85/15 (`4.909` train / `867` val tokens).
   - Train loss: `3.5461 -> 2.0128`; Val loss: `3.5508 -> 2.0285`.
   - *Bundle reload max logit diff*: `0.00e0`.
   - Uji reproduksibilitas (2x eksekusi seed `42`): nilai loss akhir (`2.0128` / `2.0285`) dan teks generasi **100% identik**.
