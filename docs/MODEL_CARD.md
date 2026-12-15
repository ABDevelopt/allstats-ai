# Model Card — Allstats AI (`v0.1` Pure Rust Foundation)

**Allstats AI** adalah keluarga model dan mesin kecerdasan statistik berbahasa Indonesia yang dibangun 100% dari nol menggunakan **Pure Rust (`std`-only, nol dependensi eksternal)** di atas korpus ontologi statistik resmi Badan Pusat Statistik (BPS) dan Wikipedia Indonesia.

---

## 1. Informasi Model & Artefak Lokal (`checkpoints/`)

| ID Registry | Peran | Arsitektur / Konfigurasi | Skala Parameter | Checkpoint Utama |
|---|---|---|---:|---|
| `allstats-bpe` | Statistical-Aware Byte-Level BPE Tokenizer | 4 special tokens + 256 byte fallback + 764 merges (`vocab=1024`) | — | `checkpoints/bpe_v0.1.json` |
| `allstats-embed` | Dense Statistical Encoder | `TransformerEncoder` (`d=64, L=2, H=4, ffn=128, seq=32`, Pre-RMSNorm + RoPE + SwiGLU + masked mean pooling) | `147.776` (Encoder `Micro`) | `checkpoints/allstats_embed_micro.json` (pre-trained MLM: `checkpoints/encoder_mlm.json`) |
| `allstats-mini-gpt` | Causal Decoder (Pretrain -> SFT -> DPO) | `TransformerDecoder` (`d=64, L=2, H=4, ffn=128, seq=64`, Pre-RMSNorm + RoPE + SwiGLU, untied `lm_head`) | `213.312` (LLM `Micro`) | `checkpoints/mini_gpt_dpo.json` (SFT: `mini_gpt_sft.json`, base: `mini_gpt.json`) |

- **Mesin Produksi RAG & Tool Calling**: `StatisticalRagEngine` menggabungkan `Bm25Index` (12.922 dokumen resmi), `DenseRetriever` + `ContextReranker` (`RRF`), `ToolRegistry` deterministik (7 *allowlisted tools*), *prompt-injection sanitizer*, deteksi tahun masa depan (*abstention*), *citation integrity verifier*, serta penanganan sapaan/identitas sehari-hari.
- **Mesin Optimasi & Serving (`allstats-inference`)**: Kuantisasi bobot **INT8 simetris per-baris (`i8` + `f32` scale)**, dekoder **KV-cache inkremental**, `ModelRegistry` berversi dengan *rollback* SHA-256, dan server HTTP/1.1 (`allstats_server`).

---

## 2. Intended Use & Batasan Desain

### Penggunaan yang Diperbolehkan
- Pencarian konsep, definisi, variabel, kegiatan statistik, serta klasifikasi resmi Indonesia (`KBLI 2025`, `KBJI 2026`, `SDSN`, `SIRuSa`, `MSIND`, `MSVAR`, `MSKEG`, `CSA`, `HS`).
- Perhitungan statistik deterministik bebas halusinasi (`calculate_growth`, `calculate_percentage`, statistik deskriptif, Welch's *t*-test, korelasi Pearson *r*).
- Penyusunan ringkasan laporan analitis bersitasi dengan referensi `[document_id]` dari basis data resmi.

### Penggunaan di Luar Cakupan (*Out-of-Scope*)
- Pemrosesan data mikro individu/rumah tangga/perusahaan ke layanan cloud (wajib patuh UU No. 16/1997 tentang Statistik & UU No. 27/2022 tentang Pelindungan Data Pribadi).
- Percakapan pengetahuan umum terbuka skala luas tanpa dasar korpus lokal atau penalaran kompleks setara LLM miliaran parameter.

---

## 3. Hasil Evaluasi Terukur (`AllstatsBench` 10 Kategori)

Dieksekusi pada **AMD Ryzen 3 5300U (CPU-only)** menggunakan `cargo run --release -j 1 --example run_benchmark` terhadap `12.922` dokumen (`717` dokumen *held-out* `test.jsonl`):

| Category | Metric | Score | Target | Status | N | 95% CI (Wilson) | p50 (ms) | p95 (ms) |
|---|---|---:|---:|:---:|---:|---|---:|---:|
| `StatSim-ID` | `PairAccuracy` | 75,0% | 75,0% | **PASS** | 4 | `[30.1%, 95.4%]` | 2,08 | 2,60 |
| `StatRetrieval-ID` | `Recall@10` | 80,0% | 90,0% | **MISS** | 25 | `[60.9%, 91.1%]` | 44,45 | 50,96 |
| `StatContext-ID` | `ContextAcc` | 100,0% | 90,0% | **PASS** | 4 | `[51.0%, 100.0%]` | 44,12 | 45,02 |
| `StatQA-ID` | `GroundedQA` | 100,0% | 85,0% | **PASS** | 6 | `[61.0%, 100.0%]` | 43,27 | 44,34 |
| `StatMethod-ID` | `MethodAcc` | 100,0% | 85,0% | **PASS** | 5 | `[56.6%, 100.0%]` | 43,07 | 43,88 |
| `StatMath-ID` | `NumericalAcc` | 100,0% | 99,0% | **PASS** | 5 | `[56.6%, 100.0%]` | 0,01 | 0,03 |
| `StatTable-ID` | `TableAcc` | 100,0% | 95,0% | **PASS** | 3 | `[43.8%, 100.0%]` | 0,00 | 0,00 |
| `StatFact-ID` | `Factuality` | 100,0% | 95,0% | **PASS** | 4 | `[51.0%, 100.0%]` | 0,00 | 43,63 |
| `StatReport-ID` | `CitationAcc` | 100,0% | 95,0% | **PASS** | 3 | `[43.8%, 100.0%]` | 42,53 | 43,14 |
| `StatTools-ID` | `ToolSuccess` | 100,0% | 95,0% | **PASS** | 4 | `[51.0%, 100.0%]` | 6,52 | 27,52 |

- **Ringkasan Keseluruhan**: **9/10 kategori lolos ambang target** dalam total **1.778,18 ms**.
- **Performa Inferensi Fase VIII (`mini_gpt_dpo.json`)**:
  - **Kuantisasi INT8 (15 layer `Linear`)**: `FP32 = 589.824 B` -> `INT8 = 156.160 B` (**kompresi 3,78x**); *error* proyeksi `lm_head` vs FP32: `MSE = 2.267755e-5`, `max_abs = 2.072997e-2`, `cosine_similarity = 0.999979`.
  - **KV-Cache Decoder (20 token)**: Paritas logit eksak `max_diff = 7.629e-6`, `exact_text_match = true`, latensi turun dari `15,47 ms` menjadi `1,24 ms` (**speedup 12,43x**).

---

## 4. Keterbatasan Teknis & Risiko yang Diketahui

1. **Retrieval Skala 12,9K (`StatRetrieval-ID`: 80,0% vs target 90,0%)**: Setelah indeks multi-field (`text`, `indicator`, `code`, `scheme`) di `Bm25Index` dan kalibrasi bobot RRF (`1.0` sparse / `0.35` dense), `Recall@10` pada 25 kueri *held-out* `test.jsonl` naik dari `56,0%` ke `80,0%`, tetapi masih di bawah gate `90,0%` karena keterbatasan kapasitas encoder `Micro` (`147K` params, `max_seq_len=32`, 35 langkah CPU). Peningkatan kapasitas ke `Tiny`/`Small` dan pelatihan kontrasif lebih panjang pada GPU tetap dibutuhkan.
2. **Skala LLM Generatif Bebas**: `mini_gpt_dpo` (`213K` params, ~400K kata korpus) berfungsi sebagai prototipe arsitektur end-to-end Pure Rust; jawaban QA terstruktur tetap bergantung pada `StatisticalRagEngine` + *tool calling*, belum menghasilkan teks percakapan bebas berskala `Tiny`–`Large` (50M–1,35B params).
3. **Concurrency HTTP Server**: Karena `TransformerEncoder` dan `TransformerDecoder` memakai `Rc<RefCell<Node>>` (`!Send + !Sync`), `serve_listener` memproses koneksi secara sekuensial pada *thread* listener.
