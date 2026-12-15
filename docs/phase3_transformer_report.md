# Allstats AI — Phase III Report (Byte-Level BPE & Transformer)

Fase III menambahkan **Statistical-Aware Byte-Level BPE Tokenizer** dan arsitektur **Transformer Encoder + Decoder** (`allstats-transformer`) dari nol (**100% Pure Rust, zero external dependencies**), tervalidasi dengan gate matematis pada Roadmap hlm. 8.

## 1. Komponen yang Ditambahkan

1. **Differentiable RoPE (`crates/autograd`)**
   - `precompute_rope_freqs` & `rope_apply` di [ops.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/autograd/src/ops.rs) dengan rotasi ortogonal balik eksak pada backward pass.
   - Terverifikasi oleh `test_rope_apply_grad_check` (*central finite difference*, baik `start_pos = 0` maupun `start_pos > 0`).
2. **Statistical-Aware Byte-Level BPE (`crates/tokenizer/src/bpe.rs`)**
   - `BPE_PAD_ID=0`, `BPE_UNK_ID=1`, `BPE_BOS_ID=2`, `BPE_EOS_ID=3`, plus 256 byte fallback (`4..260`).
   - `pre_tokenize` lossless (`pre_tokenize(text).concat() == text`) yang menjaga angka desimal/tahun/kode statistik (`12,5`, `2025-08`, `64`).
   - `BpeTokenizer::train`, `evaluate` (`fertility`, `compression_ratio`), serta serialisasi `to_json`/`from_json`.
3. **Transformer Crate (`crates/transformer`)**
   - `TransformerConfig` ([config.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/transformer/src/config.rs))
   - `MultiHeadAttention` + `causal_mask` + `padding_mask` ([attention.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/transformer/src/attention.rs))
   - `SwiGluFfn` ([ffn.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/transformer/src/ffn.rs)) & Pre-RMSNorm `TransformerBlock` ([block.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/transformer/src/block.rs))
   - `TransformerEncoder` bidirectional + masked mean pooling ([encoder.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/transformer/src/encoder.rs))
   - `TransformerDecoder` causal + `loss` + autoregressive `generate` + `save_checkpoint`/`load_checkpoint` ([decoder.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/transformer/src/decoder.rs))
4. **Runnable Example (`examples/mini_gpt.rs`)**
   - Melatih `BpeTokenizer` ketat pada `train.jsonl` korpus `allstats_v0.1`, melatih Tiny `TransformerDecoder`, menyimpan & memuat ulang checkpoint di tengah training, melanjutkan training, dan menghasilkan teks autoregresif.

## 2. Hasil Verifikasi & Gate Tests

- `cargo fmt --all -- --check`: **Lolos (0 diff)**
- `cargo clippy --workspace --all-targets -j 1 -- -D warnings`: **Lolos (0 warnings)**
- `cargo test --workspace -j 1`: **33/33 tests lolos**, termasuk gate wajib Fase III:
  - `test_rope_apply_grad_check` (finite difference)
  - `test_bpe_lossless_roundtrip_compression_and_json` (`unk = 0`, exact round-trip)
  - `test_decoder_causal_invariance` (mutasi token masa depan tidak memengaruhi logit posisi sebelumnya, `diff < 1e-6`)
  - `test_encoder_padding_mask_invariance` (perbedaan panjang padding tidak mengubah hidden states & pooled embedding token valid)
  - `test_transformer_block_grad_check` (finite-difference gradient check penuh pada `TransformerBlock`)
  - `test_decoder_overfit_checkpoint_and_resume` (logit parity `< 1e-6` dan penurunan loss pasca-resume)

## 3. Hasil Terukur `examples/mini_gpt.rs` (Ryzen 3 5300U, CPU-only)

- **BPE Training (`train.jsonl`, 11.105 records)**:
  - `vocab_size = 1024` (`764` merges) dilatih dalam **3.345,49 ms** (3,35 detik).
  - Evaluasi pada `test.jsonl` (717 records): `182.502` bytes -> `61.125` tokens, **`unk = 0`**, fertility **`2.581`**, compression **`2.986x`**.
- **Tiny `TransformerDecoder` (`213.312` params: `d_model=64, n_layers=2, n_heads=4, ffn_dim=128, max_seq_len=64`)**:
  - `ln(1024) = 6.9315`
  - Initial loss: `train = 6.9765`, `val = 6.9838`
  - Checkpoint reload pada step 80: `max logit diff = 0.00e0`
  - Resume step 80 -> 100 -> Final loss: **`train = 5.6352`**, **`val = 5.7515`**
  - Throughput CPU: **28,83 steps/s**, **5.535 tokens/s**; durasi total (BPE + 100 steps + eval + generasi) **7.135,50 ms** (7,14 detik).
