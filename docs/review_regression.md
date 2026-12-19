# Hasil uji ulang Allstats AI

Pemeriksaan menggunakan salinan kerja berbasis `b8a097f`, Rust 1.100.1 pada Windows dan Python 3.10.11 dengan PyTorch 2.5.1 CPU. Keluaran pelatihan dan benchmark dibuat di direktori sementara. Checkpoint maupun campuran lama tidak diperbarui.

## Akurasi dan evaluasi

| Pengujian | Hasil |
|---|---|
| Pertumbuhan dari 100 pada 2023 menjadi 120 pada 2024 | 20% melalui RAG dan HTTP |
| Pertanyaan pertumbuhan atau persentase yang hanya memuat tahun 2023 dan 2024 | Meminta rincian tanpa menjalankan kalkulator |
| Pertumbuhan dari 2000 menjadi 2400 | 20% |
| Sitasi hilang, sumber keliru atau angka salah dalam pengujian evaluator | Ditolak oleh pemeriksaan terkait |

| Korpus | Dokumen | Dokumen uji | Recall@10 | StatQA | StatMethod | Kategori lolos | HTTP |
|---|---:|---:|---:|---:|---:|---:|---:|
| v0.1 | 12.922 | 717 | 20/25 | 5/6 | 4/5 | 7/10 | 11/11 |
| v0.4 | 38.925 | 2.853 | 15/25 | 6/6 | 5/5 | 9/10 | 11/11 |

Kedua versi menggunakan encoder Micro, BPE v0.1 dan decoder Micro DPO lokal. Recall@10 belum mencapai target 90%. Sampel pencarian dipilih dari split masing-masing versi sehingga perbedaan skor tidak mengukur pengaruh penambahan dokumen secara terisolasi. Pada v0.1 dua jawaban lolos format tetapi kehilangan sumber acuan `bps_concept_msind:10040` dan `bps_concept_msind:282`. Angka lama 9/10 pada v0.1 memakai aturan skor yang berbeda. Skor QA dan metodologi berlaku untuk pertanyaan acuan yang terbatas.

## Pembagian dan komposisi v0.4

Pengujian pertama meniru transfer lama tanpa teks uji atau manifest. Irisan yang sebelumnya ditemukan pada 640 baris SFT dan 456 pasangan DPO menjadi nol setelah pembatasan sumber. Pengujian berikutnya memakai semua berkas pendukung, manifest pembagian tanpa teks uji, `--no-hf`, tokenizer `bpe_v0.3_code.json`, panjang 1.024 token dan seed 42. Pemeriksaan terpisah membandingkan ID sumber, ID pendukung dan keluarga terhadap test.jsonl asli.

| Keluaran | Jumlah | Unik | Irisan sumber uji |
|---|---:|---:|---:|
| SFT latih | 94.236 | 63.147 | 0 |
| SFT validasi | 5.290 | 5.290 | 0 |
| DPO latih | 11.668 | 3.938 | 0 |
| DPO validasi | 630 | 630 | 0 |

Dengan empat salinan maksimum per contoh, kekurangan terhadap kuota mencapai 5.921 contoh penalaran, 27.871 instruksi, 21.972 kode dan 3.332 pasangan DPO umum. Keluaran berstatus `OFFLINE`. Pemeriksaan identitas ini tidak menyingkirkan kemungkinan teks semakna dengan ID berbeda. Korpus lama juga mengandung ID bab tutorial yang berulang di keluarga dan split yang sama. Akuisisi berikutnya memberi identitas lebih spesifik pada tiap pelajaran.

## Pelatihan dan sinkronisasi

- Micro menjalani dua langkah pretraining lalu resume hingga langkah empat. Selisih maksimum logit PyTorch dan Rust FP32 sebesar 3,576 × 10⁻⁷. Kemiripan kosinus FP32 terhadap INT8 sebesar 0,999993. Hasil greedy 20 token identik. Peralihan ke SFT dan DPO masing-masing satu langkah berhasil.
- Berkas pembanding yang terpotong, BPE berbeda dengan jumlah token sama, serta ketidakcocokan langkah bobot, optimizer atau penanda selesai ditolak.
- Simulasi repositori dengan langkah 20 menghasilkan paket langkah 20 untuk direktori kosong dan lokal langkah 10. Lokal langkah 30 tetap pada langkah 30. Unduhan terputus serta checksum salah tidak mengganti paket lokal. Unggahan dari langkah yang tertinggal ditolak.
- Uji tahap tokenizer dan cache menjalankan kode notebook menggunakan data dan proses pembuatan tiruan. Peralihan `data_only` ke `train_only` memakai ulang campuran tervalidasi. Perubahan tokenizer memicu penolakan cache.

Layanan Hugging Face, Drive, sesi Colab, pelatihan GPU skala penuh dan uji beban produksi belum dijalankan. Pengujian ini belum mengukur kualitas model Base.
