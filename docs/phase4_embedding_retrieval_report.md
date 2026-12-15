# Allstats AI — Phase IV Report (Embedding, SCACL & Hybrid Retrieval)

Fase IV mengimplementasikan **Embedding Foundation Model** (`EmbeddingFamily`), **MLM Pre-training**, **Contrastive & SCACL v1/v2/v3**, **Hybrid Retrieval (BM25 + Dense + RRF + ContextReranker)**, dan **evaluasi independen** pada korpus resmi `allstats_v0.1` (**100% Pure Rust, zero external dependencies**).

## 1. Komponen yang Dibangun (`crates/embedding` & `examples/`)

| Modul / File | Peran |
|---|---|
| [family.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/embedding/src/family.rs) | Preset arsitektur `Micro`, `Tiny`, `Small`, `Base` + `estimate_encoder_params` |
| [mlm.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/embedding/src/mlm.rs) | `MlmModel`, BERT 80/10/10 `mask_batch`, serta `mlm_loss_and_acc` |
| [scacl.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/embedding/src/scacl.rs) | `infonce_filtered_loss` (v1, masking *false negatives* via `family_id`), `scacl_non_graded_loss` (v2), dan `scacl_graded_loss` (v3, margin bertingkat 0–3) |
| [retrieval.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/embedding/src/retrieval.rs) | `MetadataFilter`, `Bm25Index`, `DenseRetriever`, `rrf_fuse`, `weighted_fuse`, `ContextReranker`, serta `evaluate_retrieval` (`Recall@K`, `MRR@10`, `nDCG@10`, `ms/q`) |
| [train_embedding.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/train_embedding.rs) | Pipeline training MLM -> ablasi SCACL v1/v2/v3 -> benchmark held-out `test.jsonl` |
| [allstats_search.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/allstats_search.rs) | Pencarian interaktif Two-Stage Hybrid di seluruh **12.922** catatan resmi BPS + filter metadata (`--scheme`, `--topic`, `--code-prefix`) |

## 2. Hasil Verifikasi & Benchmark Terukur (Ryzen 3 5300U, CPU-only)

### A. Quality Gates (`cargo fmt`, `clippy`, `test`)
- `cargo fmt --all -- --check`: **Lolos (0 diff)**
- `cargo clippy --workspace --all-targets -j 1 -- -D warnings`: **Lolos (0 warnings)**
- `cargo test --workspace -j 1`: **35/35 tests lolos**, termasuk finite-difference gradient checks pada `infonce_filtered_loss`, `scacl_non_graded_loss`, dan `scacl_graded_loss`, MLM loss drop, serta uji exact `nDCG@10`/`MRR@10`.

### B. Hasil `train_embedding` (`Micro`, `147.776` params, `vocab = 1024`, durasi `9,73 s`)
- **Part A — MLM Pre-training (40 steps)**: `val_loss 6.9824 -> 6.4229`.
- **Part B — Training Loss Ablasi (35 steps dari checkpoint MLM)**:
  - `v1_infonce`: `1.7228 -> 1.7016`
  - `v2_scacl_non_graded`: `2.0054 -> 1.9495`
  - `v3_scacl_graded`: `2.0024 -> 1.2296`
- **Part C — Independent Held-Out Benchmark (50 queries pada 160 dokumen `test.jsonl`)**:

| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | ms/q |
|---|---:|---:|---:|---:|---:|---:|
| **BM25** | **80.00%** | **80.00%** | 80.00% | **0.8000** | 0.4885 | 0.01 |
| Dense v1 (InfoNCE) | 10.00% | 28.00% | 34.00% | 0.1686 | 0.2375 | 0.51 |
| Dense v2 (SCACL non-graded) | 8.00% | 14.00% | 26.00% | 0.1146 | 0.2229 | 0.50 |
| Dense v3 (SCACL graded) | 14.00% | 24.00% | 30.00% | 0.1926 | 0.2619 | 0.50 |
| Hybrid RRF (BM25 + Dense v3) | 42.00% | 68.00% | 80.00% | 0.5212 | 0.4418 | 0.55 |
| **Hybrid + ContextReranker** | 68.00% | 78.00% | **80.00%** | 0.7137 | **0.5048** | 0.60 |

> **Catatan Evaluasi Jujur (Gate Roadmap hlm. 10)**: Pada skala model *Micro* (`147K` params, `max_seq_len=32`, 35 steps CPU), `Dense v3 (SCACL graded)` mengungguli `v1`/`v2` di antara model dense (`Recall@1` 14% vs 10%/8%, `nDCG@10` 0.2619 vs 0.2375/0.2229), dan gabungan **Hybrid + ContextReranker** meraih `nDCG@10` tertinggi (`0.5048` vs `0.4885` BM25). Untuk *exact lexical match* (`Recall@1`), BM25 masih unggul (`80.00%` vs `68.00%`) sehingga menaikkan kapasitas ke `Tiny`/`Small` dengan training GPU lebih panjang di fase skala lanjut tetap diperlukan agar model dense melampaui BM25 secara mandiri.

### C. Hasil `allstats_search` pada Seluruh `12.922` Catatan Resmi BPS
- **Indexing**: `12.922` dokumen terindeks dalam **262,81 ms**, footprint BM25 **11,39 MB**.
- **Latensi query (Two-Stage Hybrid + ContextReranker)**: **36,45 – 38,40 ms/query**.
- **Top-1 Hit Uji Coba**:
  - `"apa definisi tingkat pengangguran terbuka TPT"` -> `[bps_concept_msind:258]` (score `1.2000`, SAKERNAS)
  - `"klasifikasi pertanian jagung KBLI"` -> `[bps_class_kbli2025:01111]` (score `1.1990`, KBLI 2025)
  - `"indeks harga konsumen inflasi rumah tangga"` -> `[bps_concept_sdsn:27010028]` (score `1.1500`, SDSN)
  - `"angka kematian spesifik ASDR penduduk"` -> `[bps_concept_sdsn:10110007]` (score `1.2400`, SDSN)
  - `"indeks pembangunan manusia IPM"` -> `[bps_concept_sdsn:33110001]` (score `1.3000`, SDSN)
  - `"pertanian jagung" --scheme kbli2025` -> `[bps_class_kbli2025:01111]` (score `1.2812`, `37,12 ms`)
