# Allstats AI — Phase V & VI Report (LLM Scaling, SFT/DPO, Tool Calling & Statistical RAG Chat)

Fase V–VI melengkapi fondasi generasi dan penalaran statistik dengan **LLM Family & Compute Budget Scaling**, **Supervised Fine-Tuning (SFT)** dengan *assistant-only loss masking*, **Direct Preference Optimization (DPO)**, **Deterministic Statistical Tool Calling**, **Prompt-Injection Guard**, serta **Interactive Grounded RAG Chat** (**100% Pure Rust, zero external dependencies**).

## 1. Komponen yang Dibangun (`crates/llm` & `examples/`)

| Modul / File | Peran |
|---|---|
| [family.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/llm/src/family.rs) | Preset `LlmFamily` (`Micro`, `Tiny`, `Small`, `Base`, `Large`), `estimate_decoder_params`, serta rumus budget komputasi Roadmap hlm. 12 (`D = N × ratio`, `FLOPs = 6ND`, `GPU-jam`, `biaya`) |
| [sft.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/llm/src/sft.rs) | `ChatRole`, `ChatMessage`, template chat `<|system|>/<|user|>/<|assistant|>/<|tool|>/<|end|>`, `encode_sft_example` (*assistant-only masking*), dan `build_sft_examples` |
| [dpo.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/llm/src/dpo.rs) | `sequence_log_prob`, `dpo_loss` diferensiabel, dan pasangan preferensi anti-halusinasi (`default_statistical_preferences`) |
| [tools.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/llm/src/tools.rs) | `ToolRegistry` allowlisted + validasi skema: `search_statistics`, `get_indicator`, `get_classification`, `calculate_growth` (plus CAGR), `calculate_percentage`, `statistical_test` (deskriptif, Welch's t-test, Pearson r), dan `generate_report` |
| [rag.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/llm/src/rag.rs) | `sanitize_retrieved_text`, `detect_future_actual_year`, `verify_citations`, `StatisticalRagEngine`, dan `ChatSession` multi-turn |
| [train_sft_dpo.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/train_sft_dpo.rs) | Tabel Compute Budget + SFT & DPO post-training dari `checkpoints/mini_gpt.json` |
| [allstats_chat.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/allstats_chat.rs) | Chat interaktif (`--interactive`), demo 6 skenario (`--demo`), dan CLI query tunggal pada **12.922** dokumen resmi BPS |

## 2. Hasil Verifikasi & Benchmark Terukur

### A. Quality Gates
- `cargo fmt --all -- --check`: **Lolos (0 diff)**
- `cargo clippy --workspace --all-targets -j 1 -- -D warnings`: **Lolos (0 warnings)**
- `cargo test --workspace -j 1`: **Lolos** (seluruh 6 unit test di `allstats-llm`, termasuk rumus compute budget Roadmap hlm. 12, assistant-only loss masking, finite-difference gradient check `dpo_sequence_logp`, validasi skema & Welch t-test/Pearson r, serta guard prompt-injection/abstention/citation).

### B. Compute Budget & SFT/DPO (`train_sft_dpo`, durasi `1,51 detik`)

| Family | Actual Params (SwiGLU, untied) | Tokens (20:1) | Ref 5k tok/s (jam) | Local 5.5k tok/s (jam) | Ref Biaya (Rp5k/jam) |
|---|---:|---:|---:|---:|---:|
| Micro | 213.312 | 4,27 M | 0,24 | 0,21 | Rp 1.185 |
| Tiny | 50.274.816 | 1.005,50 M | 55,86 | 50,46 | Rp 279.305 |
| Small | 121.817.856 | 2.436,36 M | 135,35 | 122,27 | Rp 676.766 |
| Base | 348.173.312 | 6.963,47 M | 386,86 | 349,47 | Rp 1.934.296 |
| Large | 1.345.423.360 | 26.908,47 M | 1.494,91 | 1.350,42 | Rp 7.474.574 |

- **SFT (`examples = 12`, assistant-only loss masking, 30 steps)**: `eval_loss 6.8810 -> 0.3431` (`checkpoints/mini_gpt_sft.json`).
- **DPO (`pairs = 4`, `beta = 0.15`, 24 steps)**: `mean loss 1.3764 -> 0.0000`, `final mean reward margin = +106.3231` (`checkpoints/mini_gpt_dpo.json`).

### C. Hasil `allstats_chat -- --demo` (12.922 Dokumen, Init `251,67 ms`)
1. **QA Indikator (`TPT`)**: Mengembalikan `[bps_concept_msind:258]`, `[bps_concept_sdsn:10210083]`, `[bps_concept_sdsn:konsep_K02441]` (3 sitasi valid, `37,56 ms`).
2. **Klasifikasi (`KBLI 2025 jagung`)**: Terfilter otomatis ke `kbli2025`, termasuk `kode 01111 (Pertanian Jagung)` (3 sitasi valid, `37,99 ms`).
3. **Pertumbuhan Deterministik (`120 -> 138`)**: `+18.0000`, `+15.0000%` (`0,03 ms`); serta uji CLI tunggal `1500 -> 1578`: `+78.0000`, `+5.2000%` (`0,02 ms`).
4. **Statistik Deskriptif (`10 12 15 18 20`)**: `n=5, mean=15.0000, median=15.0000, std=4.1231, min=10.0000, max=20.0000` (`0,01 ms`).
5. **Abstention Tahun Masa Depan (`2030`)**: `abstained=true`, menolak mengarang angka (`0,00 ms`).
6. **Laporan Singkat (`inflasi IHK`)**: Menyusun draf terstruktur dengan 3 sitasi sah (`[bps_concept_msind:23887]`, `[bps_concept_msind:4115]`, `[bps_concept_msind:51364]`, `38,96 ms`).
