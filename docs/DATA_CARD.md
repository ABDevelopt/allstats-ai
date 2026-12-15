# Data Card — Allstats Corpus (`allstats_v0.1`)

**`allstats_v0.1`** adalah korpus ontologi statistik dan klasifikasi resmi Indonesia berlisensi terbuka dan bebas PII yang dibangun oleh pipeline **Allstats Data (`crates/datasets`)** tanpa dependensi eksternal.

---

## 1. Sumber Data & Lisensi

| Sumber | Asal / Metode Akuisisi | Records Mentah | Lisensi | SHA-256 Arsip Sumber (`records.jsonl`) |
|---|---|---:|---|---|
| **BPS Statistical Ontology** | Database SQLite lokal read-only (`bps-ontology.sqlite`, v2.0.0, SHA-256 `cf9f3a944f9f5fbb...`) via [acquire_local_ontology.py](file:///d:/01_Kedinasan_BPS/allstats-intelligent/scripts/acquire_local_ontology.py) | `13.857` (`7.561` concepts + `6.296` classification_items) | `bps_public_metadata` (`12.753` kept) | `55e0ba82b0c6c606...` |
| **Wikipedia Indonesia** | MediaWiki Action API (`id.wikipedia.org`, 19/75 artikel statistika & ekonomi makro) via [acquire_wikipedia_id.py](file:///d:/01_Kedinasan_BPS/allstats-intelligent/scripts/acquire_wikipedia_id.py) | `169` chunks | `cc_by_sa_4_0` (`169` kept) | `8effac1a27c85c83...` |
| **Total Mentah** | — | **`14.026`** | — | — |

---

## 2. Pipeline Pembersihan, Deduplikasi & Split Bebas Kebocoran

Dieksekusi melalui [build_corpus.rs](file:///d:/01_Kedinasan_BPS/allstats-intelligent/examples/build_corpus.rs) (durasi `3.673,44 ms`):

1. **Normalisasi & Pembersihan Teks**: Penghapusan tag HTML, boilerplate, dan artefak encoding (*mojibake*).
2. **Filter Kualitas, Bahasa, Lisensi & PII**:
   - Ditolak kualitas: `1` record
   - Ditolak bahasa / lisensi / PII: `0` records (`0` kebocoran NIK 16-digit, nomor HP, email, kredensial, atau koordinat GPS presisi)
3. **Deduplikasi Dua Tahap**:
   - Exact SHA-256 dedup: `0` duplikat eksak dihapus
   - Near-duplicate MinHash (`K=64`, LSH `16 bands × 4 rows`, ambang Jaccard `0,85` pada 5-char shingles): **`1.103` near-duplicate dihapus**
4. **Total Records Bersih Tersimpan**: **`12.922` dokumen unik** (`398.817` total kata, `32.083` kata unik).

### Pembagian Split (`family_id` Zero-Leakage Grouping)

Pemisahan dikelompokkan berdasarkan `family_id` dengan verifikasi silang `verify_no_leakage` (nol irisan `family_id` maupun hash teks ternormalisasi antar-split):

| Split | File (`data/processed/allstats_v0.1/`) | Jumlah Records | Jumlah Families | SHA-256 Shard Lengkap |
|---|---|---:|---:|---|
| **Train** | `train.jsonl` | `11.105` | `5.995` | `a812cb56c60e74a155f6c2379581e7ac1f9dd69f2cd4a04fa5e074813f57d536` |
| **Validation** | `validation.jsonl` | `1.100` | `527` | `f3222424698b15cd03ee38c4a39496da9336569de9a2f99cf0ee6e69141346e5` |
| **Test (Held-Out)** | `test.jsonl` | `717` | `531` | `cb58d5774c4b538ec75e217b88443a9141a0f16c84f4246f8d9fa97b7b4a51fa` |
| **Total** | — | **`12.922`** | — | — |

---

## 3. Distribusi Skema Ontologi (`by_scheme`)

Berdasarkan [corpus_stats.json](file:///d:/01_Kedinasan_BPS/allstats-intelligent/data/processed/allstats_v0.1/corpus_stats.json):

| Skema | Jumlah Dokumen | Deskripsi Singkat |
|---|---:|---|
| `sdsn` | `2.608` | Standar Data Statistik Nasional (konsep & definisi resmi) |
| `kbji2026` | `2.429` | Klasifikasi Baku Jabatan Indonesia 2026 |
| `sirusa` | `1.740` | Sistem Informasi Rujukan Statistik (konsep & metode) |
| `sdsn_klasifikasi` | `1.675` | Klasifikasi statistik pada Standar Data Statistik Nasional |
| `kbli2025` | `1.516` | Klasifikasi Baku Lapangan Usaha Indonesia 2025 |
| `msind` | `1.300` | Metadata Statistik Indikator BPS |
| `msvar` | `905` | Metadata Statistik Variabel BPS |
| `mskeg` | `535` | Metadata Statistik Kegiatan Survei/Sensus BPS |
| `wikipedia_id` | `169` | Artikel statistika & ekonomi makro Wikipedia Indonesia (`CC-BY-SA 4.0`) |
| `csa` | `40` | Classification of Statistical Activities |
| `hs` | `5` | Harmonized System (kode klasifikasi komoditas perdagangan) |

---

## 4. Tata Kelola Privasi & Kepatuhan Regulasi

- **Kepatuhan UU No. 16 Tahun 1997 & UU No. 27 Tahun 2022 (UU PDP)**: Korpus `allstats_v0.1` hanya memuat *public statistical metadata* dan artikel ensiklopedis publik; tidak ada data mikro individu, rumah tangga, maupun perusahaan responden.
- **Isolasi Git (`gitignore`)**: Direktori `data/raw/`, `data/processed/`, `data/microdata/`, serta `checkpoints/` diabaikan dari repositori Git sehingga hanya kode pipeline, skema, audit ringkas, dan laporan agregat yang dilacak.
- **Catatan Audit Data (`audit_sample.md`)**: Sebagian entri `msind` mengandung frasa `Istilah terkait: "".` karena kutip kosong pada SQLite asal, dan cakupan Wikipedia ID (`169` chunks dari `19/75` artikel) masih bisa diperluas menggunakan retry/backoff HTTP pada iterasi data `v0.2`.
