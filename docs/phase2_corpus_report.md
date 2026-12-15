# Allstats AI — Phase II Corpus & Statistical Ontology Report (`v0.1`)

Pipeline Fase II membangun fondasi **Allstats Data** (akuisisi 7 tahap, pembersihan, filter PII/kualitas/lisensi, deduplikasi MinHash LSH, anotasi *statistical ontology*, dan pemisahan train/validation/test bebas kebocoran) menggunakan **Pure Rust (`allstats-datasets`)** tanpa dependensi eksternal.

## 1. Sumber Data Terverifikasi

| Sumber | Lokasi / Metode | Records Mentah | Lisensi | SHA-256 Arsip (`records.jsonl`) |
|---|---|---:|---|---|
| **BPS Statistical Ontology** | Lokal read-only (`D:\01_Kedinasan_BPS\website-bps\data\ontology\bps-ontology.sqlite`, v2.0.0, SHA-256 `cf9f3a944f9f5fbb...`) via [acquire_local_ontology.py](file:///d:/01_Kedinasan_BPS/allstats-intelligent/scripts/acquire_local_ontology.py) | `13.857` (`7.561` concepts + `6.296` classification_items) | `bps_public_metadata` | `55e0ba82b0c6c606...` |
| **Wikipedia Indonesia** | MediaWiki Action API (`id.wikipedia.org`, 19/75 artikel statistika & ekonomi makro terambil) via [acquire_wikipedia_id.py](file:///d:/01_Kedinasan_BPS/allstats-intelligent/scripts/acquire_wikipedia_id.py) | `169` chunks | `cc_by_sa_4_0` | `8effac1a27c85c83...` |
| **Total Raw** | — | **`14.026`** | — | — |

## 2. Arsitektur `crates/datasets` (`allstats-datasets`)

- **Hashing & Integritas ([hash.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/datasets/src/hash.rs))**: Implementasi Pure Rust FIPS 180-4 SHA-256 + FNV-1a 64-bit.
- **Schema & Ontology ([schema.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/datasets/src/schema.rs))**: `SourceManifest`, `RawRecord`, dan `OntologyRecord` (`document_id`, `family_id`, `text`, `language`, `topic`, `indicator`, `region_code`, `region_name`, `reference_period`, `unit`, `population`, `source`, `source_url`, `license_status`, `scheme`, `code`).
- **Cleaning & Filtering ([clean.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/datasets/src/clean.rs), [filter.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/datasets/src/filter.rs))**: Penghapusan HTML/boilerplate/mojibake, validasi lisensi, bahasa, panjang/rasio alfabet, spam repetisi, serta detektor PII (NIK 16-digit, email, nomor HP `08xx`/`+628xx`, kredensial/token, dan koordinat GPS presisi tinggi).
- **Deduplication ([dedup.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/datasets/src/dedup.rs))**: SHA-256 exact dedup + MinHash (`K=64`) LSH (`16 bands × 4 rows`, threshold Jaccard `0.85`) pada 5-char shingles.
- **Pipeline & Leakage Gate ([pipeline.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/crates/datasets/src/pipeline.rs))**: Pemisahan deterministik berbasis `family_id` + `verify_no_leakage` yang memverifikasi tidak ada irisan `family_id` maupun hash teks ternormalisasi di antara `train`, `validation`, dan `test`.

## 3. Hasil Terukur (`cargo run --release -j 1 --example build_corpus`)

- **Durasi eksekusi**: **3.673,44 ms** (3,67 detik pada AMD Ryzen 3 5300U)
- **Records**: `14.026` raw -> `1` ditolak kualitas (`quality=1`), `0` ditolak PII/bahasa/lisensi -> `1.103` near-duplicate dihapus oleh MinHash LSH -> **`12.922` records unik** tersimpan.
- **Distribusi Skema (`12.922` unik)**:
  - `sdsn` (`2.608`), `kbji2026` (`2.429`), `sirusa` (`1.740`), `sdsn_klasifikasi` (`1.675`), `kbli2025` (`1.516`), `msind` (`1.300`), `msvar` (`905`), `mskeg` (`535`), `wikipedia_id` (`169`), `csa` (`40`), `hs` (`5`).
- **Distribusi Split (Zero-Leakage Family Grouping)**:
  - `train.jsonl`: `11.105` records (`5.995` families), SHA-256 `a812cb56c60e74a1...`
  - `validation.jsonl`: `1.100` records (`527` families), SHA-256 `f3222424698b15cd...`
  - `test.jsonl`: `717` records (`531` families), SHA-256 `cb58d5774c4b538e...`
- **Statistik Kata & Token (`WordTokenizer` dilatih ketat hanya pada `train.jsonl`)**:
  - Total kata: `398.817` (`32.083` kata unik).
  - Vocab `WordTokenizer`: `18.009`.
  - Total token korpus: **`531.134`** (`train=461.102`, `val=39.216` OOV `4.47%`, `test=30.816` OOV `2.99%`).

## 4. Hasil Audit Manual (`audit_sample.md` & `corpus_stats.json`)

1. Seluruh 11 skema ontologi (`csa`, `hs`, `kbji2026`, `kbli2025`, `msind`, `mskeg`, `msvar`, `sdsn`, `sdsn_klasifikasi`, `sirusa`, `wikipedia_id`) terbaca bersih dalam bahasa Indonesia tanpa kebocoran HTML/boilerplate maupun PII.
2. **Temuan minor untuk iterasi berikut**:
   - Pada sebagian entri `msind`, field `alt_labels_json` menghasilkan frasa `Istilah terkait: "".` karena nilai string kutip kosong di sumber SQLite.
   - Pada `acquire_wikipedia_id.py`, hanya 19 dari 75 artikel yang berhasil diambil pada run pertama karena *rate-limiting* / timeout pada sebagian request tanpa *retry*; penambahan backoff/retry pada iterasi berikutnya akan melengkapi porsi Wikipedia Bahasa Indonesia umum (~30% target campuran jangka panjang pada Roadmap hlm. 7).
   - Sebagian `by_source` dari tabel `mskeg` mencatat nama pejabat/penyusun kegiatan statistik di kolom `source_survey` metadata publik BPS; tidak memengaruhi kerahasiaan responden (bukan PII responden).
