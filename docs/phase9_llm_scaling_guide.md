# Allstats AI — Phase IX: Jalur Scaling Model Gen AI (PyTorch GPU <-> Pure Rust Bridge)

Fase IX membangun jembatan kompatibel biner antara pelatihan skala besar di **GPU (PyTorch)** dan mesin inferensi **100% Pure Rust (`std`-only)** melalui format `.safetensors` native dan dekoder **INT8 KV-cache `Send + Sync`**.

---

## 1. Komponen yang Ditambahkan

| Modul / File | Peran |
|---|---|
| [crates/nn/src/safetensors.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/nn/src/safetensors.rs) | Reader & writer `.safetensors` (`F32`, header 8-byte LE + JSON metadata, validasi *bounds* ketat) tanpa dependensi eksternal |
| [crates/transformer/src/decoder.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/transformer/src/decoder.rs) | `TransformerDecoder::save_safetensors` & `TransformerDecoder::load_safetensors` dengan validasi konfigurasi & bentuk tensor |
| [crates/inference/src/quant_decoder.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/inference/src/quant_decoder.rs) | `QuantizedDecoder` (`Send + Sync`, nol `Rc<RefCell>`): memuat `.safetensors` langsung ke bobot INT8 + KV-cache inkremental |
| [scripts/train_gpu_llm.py](file:///d:/01_Kedinasan_BPS/allstats-intelligent/scripts/train_gpu_llm.py) | Trainer PyTorch GPU (`AMP bf16/fp16`, `AdamW`, warmup+cosine, `grad_accum`, `--save-every`, `--eval-every`, trainer BPE JSON, pretrain & SFT chat masking) + ekspor `.safetensors` ber-transpose `[in, out]` |
| [notebooks/allstats_colab_train.ipynb](file:///d:/01_Kedinasan_BPS/allstats-intelligent/notebooks/allstats_colab_train.ipynb) | Notebook Google Colab siap pakai (9 sel): mount Drive, campur Wikipedia ID + BPS, latih BPE 16K, pretrain auto-resume, SFT chat, dan ekspor ke lokal |
| [examples/verify_scaling_bridge.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/verify_scaling_bridge.rs) | Verifikasi otomatis paritas logit PyTorch <-> Rust FP32 & INT8, loader BPE, + proyeksi memori keluarga `LlmFamily` |

---

## 2. Hasil Verifikasi Bridge Terukur (Lokal CPU, Ryzen 3 5300U)

- **`cargo fmt --all -- --check` & `cargo clippy --workspace --all-targets -j 1 -- -D warnings`**: Lolos (0 diff, 0 warnings).
- **`cargo test --workspace -j 1`**: **53/53 tests lolos** (`+3` test baru: `test_safetensors_roundtrip_and_bounds_validation`, `test_decoder_safetensors_exact_parity`, `test_quantized_decoder_send_sync_and_parity`).
- **Uji End-to-End PyTorch -> `.safetensors` -> Pure Rust (`verify_scaling_bridge`)**:
  - Skrip latih: `python scripts/train_gpu_llm.py --family micro --mode pretrain --steps 10 --batch-size 4 --seq-len 32 --output checkpoints/gpu_bridge_micro.safetensors --export-parity-json checkpoints/gpu_bridge_parity.json`
  - **Paritas Logit PyTorch <-> Rust FP32 (`T=19, V=1024`)**: **`max_abs_diff = 4.768e-7`**
  - **Ukuran Checkpoint di Disk**: `.safetensors = 855.361 B` vs JSON = `6.282.193 B` (**`7,34x` lebih kecil**)
  - **Waktu Load**: FP32 `TransformerDecoder = 4,54 ms` | INT8 `QuantizedDecoder = 3,06 ms`
  - **Memori RAM INT8 (`Micro`)**: `419.584 B` vs ekuivalen FP32 `853.248 B` (**kompresi `2,03x`** termasuk `token_emb` FP32)
  - **Akurasi FP32 `CachedDecoder` <-> INT8 `QuantizedDecoder`**: `MSE = 5.966e-6`, `max_abs = 7.337e-3`, **`cos_sim = 0.999991`**
  - **Kecepatan Generasi (20 token, KV-cache)**: FP32 `6,35 ms` -> **INT8 (`Send+Sync`) `1,51 ms`** (`same_greedy_output = true`)

### Proyeksi Jejak Memori Keluarga LLM (`verify_scaling_bridge`)

| Family | Params (`vocab` 1K / 24K / 32K) | FP32 | Estimasi INT8 `QuantizedDecoder` |
|---|---:|---:|---:|
| `Micro` | `213.312` | `0,8 MB` | `~0,4 MB` |
| `Tiny` | `50.274.816` | `191,8 MB` | `~85,0 MB` |
| `Small` | `121.817.856` | `464,7 MB` | `~174,1 MB` |
| `Base` | `348.173.312` | `1.328,2 MB` | `~441,6 MB` |

---

## 3. Cara Pakai Google Colab (Notebook Siap Pakai)

1. Buka [notebooks/allstats_colab_train.ipynb](file:///d:/01_Kedinasan_BPS/allstats-intelligent/notebooks/allstats_colab_train.ipynb) di Google Colab (**Runtime -> Change runtime type -> T4 GPU**).
2. Unggah **3 file publik saja** (`0` PII) ke Google Drive folder `MyDrive/allstats-ai/inputs/` (atau isi `REPO_URL` di Cell 1):
   - `scripts/train_gpu_llm.py`
   - `data/processed/allstats_v0.1/train.jsonl`
   - `data/processed/allstats_v0.1/validation.jsonl`
3. Jalankan Cell 1 s.d. Cell 8 secara berurutan (membangun campuran Wikipedia ID + korpus BPS, pasangan SFT chat Indonesia publik + tanya-jawab BPS, checkpoint otomatis tiap 250 langkah ke Google Drive, dan dukungan auto-resume).
4. Unduh `bpe_v0.2.json`, `allstats_tiny_sft.safetensors`, dan `allstats_tiny_parity.json` ke folder lokal `checkpoints/`, lalu verifikasi & jalankan chat interaktif di Windows PowerShell lokal:
   ```powershell
   cargo run --release -j 1 --example verify_scaling_bridge -- checkpoints/allstats_tiny_sft.safetensors checkpoints/allstats_tiny_parity.json checkpoints/bpe_v0.2.json

   # Mode hybrid: fakta BPS + kalkulator deterministik tetap lewat RAG, obrolan umum diteruskan ke QuantizedDecoder INT8
   cargo run --release -j 1 --example allstats_chat -- --model checkpoints/allstats_tiny_sft.safetensors --bpe checkpoints/bpe_v0.2.json --mode hybrid --interactive

   # Mode gen: percakapan langsung 100% melalui QuantizedDecoder INT8
   cargo run --release -j 1 --example allstats_chat -- --model checkpoints/allstats_tiny_sft.safetensors --bpe checkpoints/bpe_v0.2.json --mode gen --interactive
   ```

- **Smoke Test Colab Pipeline Lokal (CPU, BPE `vocab=320`, `--save-every 3`, `--eval-every 3`, `--resume` ke `--mode sft`)**:
  - Paritas PyTorch <-> Rust FP32 (`T=32, V=320`): **`max_abs_diff = 5.364e-7`**
  - Akurasi INT8 `QuantizedDecoder`: `cos_sim = 0.999992`, `MSE = 5.550e-6`, generasi 20 token **`1,82 ms`** vs `5,94 ms` FP32.
  - BPE JSON buatan Python dimuat bersih oleh `BpeTokenizer::load_from_file` Rust.

### Alternatif CLI Langsung (Di Luar Notebook)

### Prasyarat Korpus & Tokenizer
- Pastikan `checkpoints/bpe_v0.1.json` dan `data/processed/allstats_v0.1/train.jsonl` ikut disalin ke lingkungan GPU (**hanya data metadata publik BPS/Wikipedia, nol PII**).
- Untuk kapasitas `Tiny`/`Small` penuh (`24K` vocab sesuai preset), Anda dapat melatih tokenizer BPE 24K terlebih dahulu atau langsung memakai `checkpoints/bpe_v0.1.json` (`--vocab` otomatis menyesuaikan `tokenizer.vocab_size`).

### A. Pre-training & SFT Skala `Tiny` (~38M–50M Params, GPU T4/L4/RTX)
```bash
# 1. Pre-training di GPU dengan AMP + gradient accumulation
python scripts/train_gpu_llm.py \
  --family tiny \
  --mode pretrain \
  --steps 2000 \
  --batch-size 16 \
  --grad-accum 4 \
  --seq-len 512 \
  --lr 3e-4 \
  --max-docs 0 \
  --output checkpoints/allstats_tiny_pretrain.safetensors

# 2. Supervised Fine-Tuning (chat assistant-only loss masking) dari bobot pretrain
python scripts/train_gpu_llm.py \
  --family tiny \
  --mode sft \
  --resume checkpoints/allstats_tiny_pretrain.safetensors \
  --steps 800 \
  --batch-size 8 \
  --grad-accum 2 \
  --seq-len 512 \
  --lr 5e-5 \
  --max-docs 0 \
  --output checkpoints/allstats_tiny_sft.safetensors \
  --export-parity-json checkpoints/allstats_tiny_parity.json
```

### B. Pre-training Skala `Small` (~104M–122M Params, GPU L4/A100)
```bash
python scripts/train_gpu_llm.py \
  --family small \
  --mode pretrain \
  --steps 4000 \
  --batch-size 16 \
  --grad-accum 8 \
  --seq-len 1024 \
  --lr 2e-4 \
  --max-docs 0 \
  --output checkpoints/allstats_small_pretrain.safetensors
```

### C. Verifikasi & Kuantisasi di Mesin Lokal (Pure Rust)
Salin file `.safetensors` hasil GPU ke folder lokal `checkpoints/`, lalu verifikasi paritas & konversi INT8 di CPU:
```powershell
cargo run --release -j 1 --example verify_scaling_bridge -- checkpoints/allstats_tiny_sft.safetensors checkpoints/allstats_tiny_parity.json
```
