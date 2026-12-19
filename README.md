# allstats-ai

Allstats AI menggabungkan pencarian dokumen statistik, kalkulasi deterministik, dan model bahasa. Workspace Rust menangani inferensi, pencarian dan evaluasi. Skrip Python dan notebook Colab menangani persiapan data serta pelatihan PyTorch.

## Menjalankan pemeriksaan

Gunakan Rust stable dengan rustfmt dan Clippy. Pengujian lokal menggunakan Python 3.10.11, NumPy, dan PyTorch 2.5.1 CPU. CI menggunakan Python 3.11 dan PyTorch CPU. Perintah berikut dijalankan dari akar proyek.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python -m unittest discover -s tests -v
```

Tes Python membuat artefak Micro sementara dan memanggil Cargo untuk memeriksa paritas. Tes sinkronisasi menggunakan repositori tiruan. Pengujian ini dapat dijalankan tanpa akun cloud, GPU, data BPS, atau checkpoint pribadi.

## Memilih korpus

Sediakan direktori yang berisi `train.jsonl` dan `validation.jsonl`. Benchmark juga memerlukan `test.jsonl`. Untuk membangun dari sumber lokal yang sudah diakuisisi, jalankan `cargo run --release --example build_corpus -- --out DIREKTORI_BARU`. Gunakan direktori baru agar hasil lama tetap tersedia.

```sh
cargo run --release --example allstats_chat -- --corpus-dir data/processed/allstats_v0.4 --mode rag --interactive
cargo run --release --example allstats_search -- --corpus-dir data/processed/allstats_v0.4 "pengangguran terbuka"
cargo run --release --example allstats_server -- --corpus-dir data/processed/allstats_v0.4 --self-test
cargo run --release --example run_benchmark -- --corpus-dir data/processed/allstats_v0.1
```

Keempat program memprioritaskan `--corpus-dir`, lalu `ALLSTATS_CORPUS_DIR`, lalu mencari versi lokal dari v0.4 sampai v0.1. Pilih direktori secara eksplisit untuk perbandingan. Server memerlukan model lokal untuk endpoint embedding dan generasi. Benchmark menulis ulang `checkpoints/allstats_bench_report.json`. Simpan laporan sebelumnya bila diperlukan.

## Data latih dan Colab

1. Pisahkan dokumen menurut keluarga. Jalankan `python scripts/sync_bps_corpus_hf.py --repo-id pemilik/korpus --corpus-version allstats_v0.4 --dry-run` untuk memeriksa rencana distribusi tanpa unggahan. Sinkronisasi aktual memerlukan `huggingface_hub` dan `HF_TOKEN`. Pengunggah membuat `split_manifest.json` dari ketiga split dan mengirimnya bersama data. Manifest memuat ID dan keluarga dokumen uji tanpa teks uji. Teks uji hanya disertakan bila menggunakan `--include-test`.
2. Pilih `CORPUS_VERSION` dan `EXPERIMENT_ID` yang sesuai di [notebook Colab](notebooks/allstats_colab_train.ipynb). Untuk transfer manual, sertakan manifest beserta semua berkas yang terdaftar di dalamnya, atau gunakan korpus lokal lengkap dengan ketiga split. Repositori korpus lama perlu diterbitkan ulang dengan manifest. Lakukan pengujian pada revisi yang dipercaya.
3. Jalankan tahap 1 sampai 4 dalam urutan notebook. Tahap 4 memverifikasi atau melatih BPE sebelum menyiapkan SFT dan DPO. Setelah persiapan `data_only`, jalankan kembali tahapan awal dalam mode `train_only` untuk memvalidasi cache. Perubahan tokenizer, pembagian, kode pembuat data atau kuota membatalkan cache yang terkait.
4. Tinjau `ready_for_training`, `missing_by_category`, `sft_written_unique` dan `dpo_written_unique`. Batas bawaan empat salinan termasuk contoh asli dan toleransi kekurangan 5% per kategori dapat diatur melalui `--max-copies` dan `--category-tolerance`. Campuran `--no-hf` ditandai `OFFLINE` untuk eksperimen. Lengkapi sumber yang kurang sebelum pelatihan penuh. Cache lama dan model lama perlu diaudit terpisah.

## Memulihkan pelatihan dan memeriksa model

Gunakan `--resume` hanya dengan paket terverifikasi dari sumber tepercaya. Langkah, hash bobot, hash tokenizer, mode, ukuran kosakata, keluarga dan panjang urutan harus sesuai. Pemuatan optimizer dibatasi dengan `weights_only=True`. Berkas status lama yang mengandung objek NumPy atau belum mengikat checksum tidak dapat dilanjutkan langsung. Simpan arsip lama. Untuk memulai fase baru dari bobot yang sesuai, gunakan `--init-from` dengan tokenizer asli dan direktori keluaran baru. Optimizer dan jadwal pelatihan dimulai ulang.

Sinkronisasi lintas akun menggunakan manifest model format 2. Pilih eksperimen baru untuk paket lama yang tidak kompatibel. Unduhan memeriksa satu revisi dan memvalidasi berkas sebelum penggantian. Unggahan menerbitkan satu commit dan menolak penimpaan langkah yang lebih baru. Hindari menjalankan dua penulis pada direktori Drive yang sama.

Untuk memeriksa paritas, buat fixture dengan `--export-parity-json` dari sesi pelatihan yang menghasilkan checkpoint tersebut. Fixture lama tanpa identitas model dan tokenizer akan ditolak.

```sh
cargo run --release --example verify_scaling_bridge -- model.safetensors model.parity.json bpe.json
```

## Membaca evaluasi

StatQA dan StatMethod memakai 11 pertanyaan acuan dengan ID sumber serta fakta yang diharapkan. Dokumen rujukan harus ada dalam split uji dan tetap tersedia di indeks pencarian. Skor memeriksa kecocokan frasa dalam kutipan sumber, sehingga belum mengukur seluruh mutu semantik jawaban. Bandingkan hasil dengan versi evaluator dan korpus yang sama. Lihat [hasil uji ulang](docs/review_regression.md).
