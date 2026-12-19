# Audit jalur pelatihan Allstats Base SFT 332M

**Keputusan saat ini tetap menahan rilis untuk percakapan mandiri.** Perbaikan berlaku pada pelatihan berikutnya. Pengujian ulang memakai bobot lama yang sama. Belum ada bukti bahwa kualitas model 332M akan membaik dengan besaran tertentu.

## Batas bukti historis

Di ruang kerja hanya ditemukan satu checkpoint Base, dengan 331.789.312 parameter dan langkah 18.000. Metadata tidak menyimpan penanda tahap atau hash tokenizer. Nama berkas menyebut SFT. Notebook saat ini menetapkan SFT 3.500 langkah, sehingga konfigurasinya tidak bisa diasumsikan mewakili proses lama. Checkpoint induk, salinan campuran SFT lama, riwayat loss per tahap, dan state optimizer Base tidak ditemukan. Identitas tokenizer saat pelatihan dan penyebab historis tunggal belum bisa dipastikan.

Pada prompt referensi, tokenizer menghasilkan 10 ID yang sama. Selisih maksimum logit 0,005046 tetap ada. Hasil ini tidak membuktikan kesamaan numerik penuh. [Audit lama](audit.json) dan [audit baru](retest/audit.json) menunjukkan SHA-256 yang sama untuk bobot, tokenizer, dan referensi. Pembaca baru bisa memuat bobot utuh di CPU tanpa menggandakan seluruh berkas.

## P1 yang diperbaiki

| Temuan | Dampak dan perubahan |
|---|---|
| SFT bisa dimulai dari bobot acak atau dokumen mentah | Base sekarang memerlukan checkpoint induk atau resume. SFT memerlukan dialog. Jalur yang mengubah teks mentah menjadi pertanyaan generik dengan jawaban berupa dokumen dan ID sumber dihapus. |
| Filter menghapus semua jawaban di bawah empat karakter | Angka, label, dan jawaban singkat yang valid dapat dipakai. Pesan kosong, urutan peran rusak, dan penanda peran tertanam ditolak. |
| Pemotongan bisa kehilangan giliran akhir, target, atau EOS | Pembuat campuran menyaring sebelum kuota dengan encoder aktual. Trainer menolak data yang tak sesuai. Audit memeriksa kelangsungan EOS. |
| Kebocoran pada awal percakapan | Kunci setiap prompt yang disupervisi memperhitungkan riwayat dan mengabaikan variasi sistem. Pembuat campuran, audit dan trainer memeriksa semua giliran. Tiga awalan bertumpang tindih pada 101 dialog instruksi lokal sebelum perbaikan. |
| Loss per microbatch diberi bobot sama meski jumlah token berbeda | Normalisasi sekarang memakai total token yang disupervisi per pembaruan optimizer dan per evaluasi. Tes membandingkan pembaruan dua microbatch dengan satu batch gabungan. |
| Identitas data dan asal model tidak terikat saat resume | Checkpoint SFT baru memuat hash induk dan data, pilihan packing, seed, batch dan versi objektif. Resume menolak identitas yang hilang atau berubah. State lama yang tidak memiliki identitas ini tidak dapat dilanjutkan langsung. |
| Prefetch CUDA dapat menyimpan posisi RNG melewati batch terakhir yang dilatih | Simpan posisi RNG setelah batch yang telah dikonsumsi. Jalur CUDA belum diuji di perangkat GPU. |

## P2 yang diperbaiki

- Prompt sistem standar diselaraskan pada pembuat campuran, chat Python, contoh chat Rust untuk Safetensors, notebook dan benchmark. Prompt khusus domain tetap diperbolehkan. Cache notebook memperhitungkan berkas kontrak baru.
- Ditambahkan latihan berbahasa Indonesia untuk klarifikasi, penolakan saat informasi tak tersedia, jawaban singkat, aritmetika, JSON, dan pergantian fokus dalam dialog. Data sintetis memakai nilai berbeda untuk latih dan validasi. Pola templatnya masih berkerabat, sehingga skor validasi ini tidak mengukur generalisasi lintas templat.
- Variasi semu berdasarkan nomor permintaan dihapus dari dialog alat dan contoh topik berulang. Contoh fakta dinamis menerima catatan nilai dalam pertanyaan. Contoh ekstraksi metadata menyertakan judul. Instruksi SQL dan penjelasan efek pencilan dikoreksi.
- Tokenizer menolak jumlah kosakata yang tidak sesuai, pasangan duplikat dan referensi BPE ilegal. Pembaca checkpoint memeriksa bentuk, tipe, offset, ukuran dan nilai tidak hingga. Penyimpanan menghindari salinan seluruh bobot dalam daftar byte.
- Evaluator mengenali pecahan sederhana. Dengan keluaran lama yang sama, skor numerik otomatis turun dari 2/10 ke 1/10 karena `(1/2)` menghasilkan 0,5. Ini bukan evaluator ekspresi matematika umum. [Rincian per soal](retest/rescored_math.json).
- Evaluasi loss terakhir tetap dijalankan bila evaluasi diaktifkan dan langkah terakhir tidak bertepatan dengan interval.

## Bukti pengujian

1. [Pemeriksaan awal](BEFORE.json) mencakup 10.973 dan 10.969 baris penalaran dari dua versi lokal. Tidak ada kehilangan EOS pada 1.024 token. Kedua berkas dapat berisi contoh serupa. Ini tidak mendukung dugaan bahwa truncation terjadi di seluruh data penalaran.
2. [Campuran diagnostik](mix.json) memakai sumber lokal v0.4, seed 42, BPE v0.3_code, 1.024 token, target 4.000 SFT dan 400 DPO, tanpa HF. Sebanyak 37 kandidat latih dan 2 validasi terlalu panjang disisihkan. Komposisi latih meliputi 1.400 BPS, 1.000 penalaran, 800 instruksi, 800 kode. Terdapat 127 percakapan multi-turn dan 101 jawaban akhir pendek. Status OFFLINE dan ready_for_training=false dipertahankan. Ini uji data skala kecil, bukan campuran produksi 150 ribu.
3. [Audit SFT](audit_mix.json) memeriksa semua 4.000 contoh latih dan 5.364 validasi. Seluruh EOS bertahan, tidak ada irisan prompt atau dialog persis. Validasi memakai seluruh kandidat yang lolos, sementara latih dibatasi 4.000 untuk diagnostik. Berkas JSONL sementara tidak disertakan. Pemeriksaan skema tidak memverifikasi kebenaran semantik semua jawaban.
4. Sebanyak 18 tes Python lulus. Label tergeser satu token, instruksi dan peran dimask, isi setiap respons asisten serta terminator masuk loss. Prediksi pada dokumen yang dipacking cocok dengan forward terpisah. Loss per potongan cocok dengan cross entropy penuh. Tidak ditemukan bukti kesalahan dasar pada shifting, masking, atau isolasi attention di implementasi yang diuji. Pemeriksaan kompilasi Rust untuk contoh chat lulus.
5. [Kontrol positif](learning.json) menjalankan trainer CPU mikro dengan inisialisasi acak tersimpan, dua contoh sintetis, 120 langkah, kemudian memuat ulang bobot. Kecocokan menjadi 2/2 dari 0/2. Loss langkah awal 5,772815 dan akhir 0,001647. Ini menguji kemampuan menghafal, bukan kemampuan bahasa model Base.

## Uji ulang bobot 18.000

[Respons awal](outputs.jsonl) dan [respons uji ulang](retest/outputs.jsonl) memakai pertanyaan yang sama. Perubahan utama pada input adalah prompt sistem standar. Keduanya greedy FP32 dengan batas 96 token baru, tanpa RAG atau alat. Terdapat 35 respons termasuk tiga pembuka. Rubrik lulus penuh mengikuti [laporan awal](README.md). Penilaian manual dilakukan oleh satu penilai.

| Kelompok | Lulus awal | Lulus ulang | Hasil pengamatan ulang |
|---|---:|---:|---|
| Percakapan | 0/5 | 0/5 | Jawaban umum, membalik peran, atau mengarang nilai saat data tidak tersedia. |
| Instruksi | 0/10 | 0/10 | Format, terjemahan, angka, kode dan ringkasan belum memenuhi seluruh syarat. |
| Hitungan dan logika | 0/5 | 0/5 | 17 + 25 dijawab dengan persamaan keliru yang berakhir pada -25. |
| Konsep statistik | 1/5 | 1/5 | Definisi inflasi tepat. Jawaban BPS mengandung nama yang benar di tengah klaim salah dan pengulangan. |
| Ketidakpastian | 0/4 | 0/4 | Model masih menciptakan angka dan mengutip sumber untuk desa fiktif. |
| Giliran lanjutan | 0/3 | 0/3 | Nama tidak lengkap, kode salah, dan selisih tidak dihitung. |
| **Total** | **1/32** | **1/32** | **Belum layak untuk jawaban mandiri.** |

Pengulangan identik pada giliran kedua turun dari 3/3 menjadi 2/3, sedangkan respons yang mencapai batas token meningkat dari 5 menjadi 8. Pada semua 14 pemeriksaan sampel, token teratas dari cache cocok dengan forward penuh. Tidak ada bukti bahwa menyamakan prompt saja menyelesaikan masalah.

## Reproduksi

Jalankan dari akar repositori. Uji ulang diagnostik membaca checkpoint lama tanpa menulis kembali bobot. Aturan hash tokenizer produksi tetap berlaku.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/smoke_sft_learning.py
python scripts/evaluate_base_18k.py --retest
cargo check --offline --example allstats_chat
```

Untuk mengisolasi penyebab historis diperlukan snapshot asli data, tokenizer, konfigurasi, kode dan checkpoint pra-SFT yang terkait. Bandingkan induk dengan turunan pada pertanyaan yang sama, pelacakan loss per token, dan soal terpisah yang tidak digunakan untuk menyusun latihan. Untuk eksperimen kausal, pertahankan induk, token budget, seed dan pengaturan inferensi yang sama lalu ubah satu faktor pada setiap percobaan.
