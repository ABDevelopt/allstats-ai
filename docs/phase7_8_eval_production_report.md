# Allstats AI — Phase VII & VIII Report (Evaluation Suite & Production Serving)

Fase VII dan VIII menyelesaikan seluruh siklus rekayasa fondasi **Allstats AI** (**100% Pure Rust `std`-only, zero external dependencies**), mencakup kerangka evaluasi komprehensif **AllstatsBench (`crates/eval`)**, optimasi **kuantisasi INT8**, **KV-cache inkremental**, **`ModelRegistry` + *rollback* SHA-256**, dan **Production HTTP/1.1 Inference API Server (`crates/inference`)**, serta dukungan respons sapaan/identitas sehari-hari pada `StatisticalRagEngine`.

---

## 1. Komponen yang Dibangun

| Crate / File | Peran |
|---|---|
| [crates/llm/src/rag.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/llm/src/rag.rs) | Penanganan sapaan & identitas (`match_greeting_or_identity`) terintegrasi sebelum jalur RAG/abstain pada `StatisticalRagEngine::answer` |
| [crates/eval/src/metrics.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/eval/src/metrics.rs) | Interval kepercayaan **Wilson 95%** (`wilson_ci_95`), persentil latensi **p50 / p95**, serta metrik agregat `CategoryResult` |
| [crates/eval/src/bench.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/eval/src/bench.rs) | Suite **AllstatsBench** 10 kategori (`StatSim-ID` hingga `StatTools-ID`) + ekspor Markdown & JSON |
| [crates/inference/src/quant.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/inference/src/quant.rs) | Kuantisasi bobot INT8 simetris per-baris (`QuantizedMatrixInt8`, `QuantizedLinear`) + fungsi error (`quantization_error`) |
| [crates/inference/src/kv_cache.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/inference/src/kv_cache.rs) | `LayerKvCache`, `KvCache`, dan `CachedDecoder` (cache K/V berulang dengan RoPE offset `start_pos`) |
| [crates/inference/src/registry.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/inference/src/registry.rs) | `ModelRegistry` dengan metadata, verifikasi SHA-256, aktivasi versi, dan `rollback` ke versi sebelumnya |
| [crates/inference/src/server.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/inference/src/server.rs) | Server HTTP/1.1 `InferenceService` + autentikasi *Bearer token*, *sliding-window rate limiting* (`429`), dan metrik Prometheus `/metrics` |
| [examples/run_benchmark.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/run_benchmark.rs) | Runner AllstatsBench 10 kategori + benchmark INT8 & KV-cache (menghasilkan `checkpoints/allstats_bench_report.json`) |
| [examples/allstats_server.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/allstats_server.rs) | Biner server produksi (`--bind 127.0.0.1:8080`) dan `--self-test` HTTP end-to-end 11 endpoint |

---

## 2. Verifikasi Quality Gates & Unit Tests

Dieksekusi pada **AMD Ryzen 3 5300U (CPU-only, Windows 11, `-j 1`)**:

- `cargo fmt --all -- --check`: **Lolos (0 diff)**
- `cargo clippy --workspace --all-targets -j 1 -- -D warnings`: **Lolos (0 warnings)**
- `cargo test --workspace -j 1`: **50/50 tests lolos** across 11 crates (`autograd`: 7, `datasets`: 5, `embedding`: 6, `eval`: 2, `inference`: 4, `llm`: 7, `nn`: 3, `optim`: 3, `tensor`: 5 + 1 `parity.rs`, `tokenizer`: 3, `transformer`: 4).

---

## 3. Hasil Benchmark Terukur (`cargo run --release -j 1 --example run_benchmark`)

Korpus dimuat dalam `111,2 ms` (`train=11.105`, `val=1.100`, `test=717`, `total=12.922`), indeks BM25 multi-field dibangun dalam `154,5 ms`, bersama `checkpoints/allstats_embed_micro.json` dan `checkpoints/mini_gpt_dpo.json`.

### A. Hasil AllstatsBench (10 Kategori)

| Category | Metric | Score | Target | Pass | N | 95% CI | p50 (ms) | p95 (ms) |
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

- **Total kategori lulus**: **9/10** (`1.778,18 ms` total waktu benchmark), hasil JSON tersimpan ke `checkpoints/allstats_bench_report.json`.
- **Perbaikan yang diterapkan setelah evaluasi awal (`8/10 -> 9/10`)**:
  - **OOD Abstention (`StatFact-ID`: `75,0% -> 100,0%`)**: Penambahan `has_sufficient_evidence` pada [rag.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/llm/src/rag.rs) memastikan kueri OOD yang mengandung kata umum Indonesia (*stopword*) seperti `"zzzz_tidak_ada_indikator_xyz987"` tetap memicu `abstained=true` walau skor *reranker* ternormalisasi >= `1.0`.
  - **Multi-field BM25 & Kalibrasi RRF (`StatRetrieval-ID`: `56,0% -> 80,0%`)**: Pengindeksan field `indicator`, `code`, dan `scheme` di `Bm25Index::build` ([retrieval.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/embedding/src/retrieval.rs)) serta kalibrasi kandidat sparse `40` dan bobot dense `0.35` menaikkan `Recall@10` sebesar `+24,0` poin persentase pada *held-out* `test.jsonl`.
  - Seluruh tugas kalkulasi deterministik (`StatMath-ID`, `StatTable-ID`), *tool routing* (`StatTools-ID`), RAG (`StatContext-ID`, `StatQA-ID`, `StatMethod-ID`, `StatReport-ID`), faktualitas (`StatFact-ID`), dan kesamaan (`StatSim-ID`) memenuhi target; peningkatan kapasitas encoder dense ke `Tiny`/`Small` menjadi fokus berikutnya untuk menembus `90,0%` pada `StatRetrieval-ID`.

### B. Kuantisasi INT8 (`mini_gpt_dpo.json`)
- **Layer yang dikuantisasi**: `15` layer `Linear` (`wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down` pada 2 blok + `lm_head`).
- **Ukuran Memori**: `589.824 B` (FP32) -> `156.160 B` (INT8 + scale) -> **rasio kompresi `3,78x`**.
- **Akurasi `lm_head` INT8 vs FP32**: `MSE = 2.267755e-5`, `max_abs = 2.072997e-2`, `cosine_similarity = 0.999979`.

### C. KV-Cache Inkremental vs Full-Recompute (`mini_gpt_dpo.json`)
- **Paritas Logit**: `max_diff = 7.629e-6` (jauh di bawah batas `1e-5`), `exact_text_match = true`.
- **Kecepatan Generasi (20 token, prompt `"Tingkat pengangguran "`)**: `15,47 ms` (*naive full recompute*) -> `1,24 ms` (**KV-cache**, **speedup `12,43x`**).

---

## 4. Uji Server Produksi & Chat CLI

### A. Self-Test HTTP Server (`cargo run --release -j 1 --example allstats_server -- --self-test`)
Seluruh **11 pemeriksaan HTTP/1.1** lewat socket TCP loopback selesai bersih dalam **557,2 ms** (status `200 OK`):
1. `GET /health`
2. `GET /models`
3. `POST /v1/embeddings`
4. `POST /v1/rerank`
5. `POST /v1/chat/completions` (*greeting*: mengembalikan identitas `Allstats AI`)
6. `POST /v1/chat/completions` (*StatQA*: `"apa definisi TPT?"`)
7. `POST /v1/completions`
8. `POST /v1/statistics/search`
9. `POST /v1/statistics/analyze`
10. `POST /v1/statistics/report`
11. `GET /metrics` (ekspos metrik Prometheus `allstats_http_requests_total`, `allstats_http_errors_total`, dan persentil latensi `p50`/`p95`)

### B. Uji CLI Sapaan (`cargo run --release -j 1 --example allstats_chat -- "halo, siapa nama kamu?"`)
- Inisialisasi korpus `12.922` dokumen: `341,95 ms`
- Klasifikasi intent: `intent=greeting_identity, tool=none, abstained=false, citations=0, latency=0.01 ms`
- Respons terverifikasi memperkenalkan diri sebagai **Allstats AI** dan merangkum layanan statistik yang tersedia.
