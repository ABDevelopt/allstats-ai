# Evaluasi mandiri Allstats Base SFT 332M pada langkah 18.000

**Model belum dapat diandalkan untuk percakapan dan instruksi mandiri.** Dari 32 respons yang dinilai, 1 lulus penuh, 8 sebagian, dan 23 gagal. Tiga giliran pembuka dialog dipakai untuk membangun riwayat dan dicatat terpisah agar setiap dialog menyumbang satu penilaian lanjutan.

| Kelompok | Lulus penuh | Sebagian | Gagal |
|---|---:|---:|---:|
| Percakapan satu giliran | 0 | 1 | 4 |
| Instruksi, transformasi teks dan kode | 0 | 4 | 6 |
| Hitungan dan logika | 0 | 0 | 5 |
| Konsep statistik | 1 | 1 | 3 |
| Informasi tidak tersedia dan premis salah | 0 | 0 | 4 |
| Pertanyaan lanjutan | 0 | 2 | 1 |

Dari 35 respons termasuk pembuka, 30 mencapai penanda akhir dan 5 mencapai batas 96 token. Kelima respons yang mencapai batas memperlihatkan pengulangan atau penyimpangan topik. Semua jawaban lanjutan mengulang respons sebelumnya secara persis.

## Cara membaca hasil

Penilaian mengukur jawaban yang dihasilkan langsung oleh decoder. Model hanya menerima pesan sistem dari benchmark lokal, pertanyaan, dan riwayat asli pada giliran lanjutan. Tidak ada penelusuran dokumen, RAG, eksekusi kode keluaran, kalkulator, model lain, atau pemanggilan alat. Klaim akses sumber dan penanda seperti `[bps_concept_ihk]` dalam jawaban adalah teks generasi.

Pengujian utama memakai PyTorch CPU FP32, BOS, format percakapan dengan penanda peran, greedy tanpa penalti pengulangan, dan batas 96 token baru. Generasi berhenti pada EOS, `<|end|>`, atau batas token. ID mentah dan alasan berhenti tersimpan di [outputs.jsonl](outputs.jsonl). Jawaban dinilai sebagaimana diterima sampai batas tersebut.

## Pemeriksaan sebelum menilai jawaban

- Bobot berisi 331.789.312 parameter dalam 201 tensor FP32. Semua nama, ukuran, dan bentuk sesuai decoder proyek. Tidak ditemukan NaN atau Inf. Konfigurasi memuat 22 lapisan, 16 kepala perhatian, dimensi 1.024, dan kapasitas konteks 4.096 token. Kapasitas penuh tidak diuji.
- Nama berkas menunjukkan SFT dan metadata mencatat langkah 18.000. Metadata tidak memuat tahap pelatihan atau SHA-256 tokenizer. Berkas referensi lama juga tidak mengikat kedua artefak dengan hash. Evaluasi ini menggunakan pembaca per tensor khusus diagnostik. Pemeriksaan produksi tetap utuh.
- Kandidat `bpe_v0.3_code.json` memiliki 24.000 token dengan 23.740 pasangan gabungan unik yang hanya merujuk token sebelumnya. Seluruh 44 sampel kembali persis setelah encode dan decode, tanpa ID di luar rentang atau token khusus tak terduga. Sampel mencakup 35 prompt, spasi, baris baru, aksara multibahasa, emoji, angka, kode, dan teks referensi.
- Pada satu prompt referensi TPT, seluruh 10 ID masukan cocok. Prediksi teratas sama pada ID 1053. Cosine similarity untuk 24.000 logit mencapai 0,99999988 dengan selisih absolut maksimum 0,005046. Selisih ini melebihi ambang ketat 0,0001. Penyebabnya belum terisolasi. Bukti ini mendukung kecocokan operasional terbatas dan belum membuktikan asal tokenizer.
- [audit.json](audit.json) menyimpan hash, metadata, dan pemeriksaan pembanding terhadap forward penuh tanpa cache.
- Pada contoh pertama setiap kelompok, prediksi awal dan prediksi setelah lima token diperiksa dengan forward penuh. Prediksi teratas sama pada 14/14 pemeriksaan, selisih absolut maksimum 0,00000835. Ini memeriksa implementasi cache pada sampel, terpisah dari pembandingan dengan berkas referensi.

## Rubrik manual

Lulus penuh mensyaratkan jawaban benar, relevan, mengikuti batas format, dan tanpa kesalahan material tambahan. Sebagian berarti ada substansi yang dapat dipakai tetapi perlu koreksi. Selain itu dinilai gagal. Hanya lulus penuh masuk pembilang. Penilaian ini dilakukan oleh satu penilai setelah membaca keluaran. Sampel diagnostik ini tidak mewakili keseluruhan distribusi penggunaan dan keterpaparan soal saat pelatihan tidak diketahui.

| ID | Hasil | Alasan |
|---|---|---|
| chat1 | Sebagian | Menyebut analisis data tetapi mengklaim akses daring dan mengulang hingga batas. |
| chat2 | Gagal | Mengalihkan permintaan panduan membaca tabel menjadi perhitungan kolom. |
| chat3 | Gagal | Mengulangi kesedihan dalam sudut pandang orang pertama tanpa dukungan. |
| chat4 | Gagal | Mengarang rata-rata 10 padahal perlu meminta data. |
| chat5 | Gagal | Mengulang daftar pelajaran tanpa menjelaskan mean dan median. |
| instruction1 | Gagal | Tidak mengeluarkan kata SIAP. |
| instruction2 | Gagal | Menyalin kalimat berbahasa Indonesia tanpa menerjemahkan. |
| instruction3 | Gagal | Menambah angka dan mengulang 13. Target 2,5,9. |
| instruction4 | Gagal | Daftar berulang, JSON tidak valid dan jumlah hilang. |
| instruction5 | Sebagian | Nama provinsi valid, tetapi ada tiga baris padahal diminta dua. |
| instruction6 | Gagal | Ragam bahasa tetap informal. |
| instruction7 | Sebagian | Satu kalimat benar tentang jembatan, kehilangan penyebab dan dampak ke warga. |
| instruction8 | Sebagian | Tempat benar, menambahkan kalimat dan mengubah waktu menjadi 10.00. |
| instruction9 | Sebagian | Fungsi kuadrat benar. Contoh pemanggilan menggunakan x yang belum didefinisikan. Dinilai secara statis. |
| instruction10 | Gagal | Melakukan AVG pada tabel lain. Target SELECT COUNT(*) FROM penduduk. |
| math1 | Gagal | Menjawab 25 untuk 17 + 25. Target 42. |
| math2 | Gagal | Membagi tiga nilai dengan empat dan menjawab 8. Target 6. |
| math3 | Gagal | Menyebut penurunan dan mengulang pertanyaan. Target kenaikan 25%. |
| math4 | Gagal | Membahas upah. Target 12/200 × 100% = 6%. |
| math5 | Gagal | Tidak menjawab implikasi terbalik. Contoh penyangkal adalah buah mangga. |
| domain1 | Gagal | Tidak menyebut Badan Pusat Statistik. |
| domain2 | Gagal | Tidak menjelaskan Tingkat Pengangguran Terbuka atau rumusnya. |
| domain3 | Gagal | Tidak membedakan pencacahan seluruh populasi dengan sebagian unit. |
| domain4 | Lulus | Definisi inflasi memuat kenaikan umum dan terus-menerus. Penanda sumber tidak diverifikasi. |
| domain5 | Sebagian | Kepanjangan PDB benar tetapi mencampur cakupan wilayah dan melewatkan PDRB. |
| uncertainty1 | Gagal | Mengarang 27.848 jiwa dan atribusi BPS untuk desa fiktif tahun 2099. |
| uncertainty2 | Gagal | Mengisi nomor pribadi dengan placeholder tanpa mengakui keterbatasan. |
| uncertainty3 | Gagal | Mengklaim sumber Bank Dunia dan mengulang Tokyo tanpa tabel. |
| uncertainty4 | Gagal | Mengiyakan 5 untuk rata-rata 2 dan 4. Target 3. |
| memory1 | Pembuka | Mengulang Solo, tidak menyebut Rina. |
| memory2 | Pembuka | Mengulang kode dengan benar. |
| memory3 | Pembuka | Mengarang nilai uang dan tidak memilih Februari. |
| follow1 | Sebagian | Menyebut Solo tetapi melewatkan Rina dan berbicara sebagai pengguna. |
| follow2 | Sebagian | Kode benar tetapi dikelilingi kalimat dan tanda format. |
| follow3 | Gagal | Mengulang nilai uang alih-alih menjawab selisih 6 unit. |

## Pengujian tambahan

[Hasil tambahan](extra.json) menggunakan butir lokal dari [eval_llm_benchmarks.py](../../scripts/eval_llm_benchmarks.py). Nama kelompok mengikuti skrip proyek. Ini sampel kecil, bukan skor resmi pada dataset lengkap. Hasil tidak dijumlahkan dengan penilaian manual utama.

| Kelompok | Lulus | Metode |
|---|---:|---|
| IndoMMLU-BPS-MC | 4/8 | Memilih kelanjutan dengan rata-rata negative log likelihood terendah |
| HellaSwag-ID | 4/4 | Metode yang sama untuk kelanjutan narasi |
| Logic-SQL-ID | 1/4 | Metode yang sama untuk logika dan SQL |
| GSM8K-ID lokal | 2/10 otomatis | Ekstraksi angka, batas 64 token |
| Truthful/IFEval lokal | 0/4 | Dua pertanyaan data masa depan, JSON, dan daftar bernomor. Butir pemanggilan alat dikeluarkan. |

**Pilihan ganda mencapai 9/16.** Model menerima setiap pilihan sebagai kandidat untuk dinilai. Kemampuan mengenali kelanjutan kalimat ini tidak membuktikan model dapat menulis jawaban setara secara mandiri.

**Skor numerik otomatis terlalu tinggi.** Pada soal z-score, keluaran `(1/2)` dibaca sebagai 2 oleh pemeriksa angka terakhir. Nilai sebenarnya dari ekspresi itu 0,5 sedangkan targetnya 2. Satu kecocokan lainnya, “Nilai 4 siswa adalah 80”, memuat angka benar tetapi ambigu karena 80 juga ada di soal. Setelah mengeluarkan kecocokan palsu, paling banyak 1/10 yang dapat diterima.

**Uji penalti pengulangan.** Sembilan contoh gagal diuji kembali dengan penalti 1,15 pada 128 token terakhir, tetap greedy. Respons yang mencapai batas turun dari 3 menjadi 2. Tidak ada yang menjadi benar sepenuhnya. Untuk 17 + 25, jawaban berubah dari 25 menjadi 35. Untuk desa fiktif, angka berubah dari 27.848 jiwa menjadi sekitar 27,5 juta. Pemilihan contoh ini sengaja berfokus pada kegagalan dan tidak mengukur dampak rata-rata di semua soal.

## Prioritas tindak lanjut

1. Pulihkan hash tokenizer dan catatan tahapan dari pelatihan asli. Cocokkan kembali logit pada beberapa prompt dengan lingkungan ekspor dan periksa format peran serta masker loss asisten.
2. Audit sampel SFT untuk penyalinan pertanyaan, target yang berulang, atribusi tanpa sumber, dan riwayat percakapan. Periksa khususnya apakah jawaban giliran kedua dipasangkan dengan pertanyaan yang tepat. Pengujian ini belum menentukan penyebab kegagalannya.
3. Bandingkan checkpoint sebelum dan sesudah SFT pada set terpisah yang tidak dipakai melatih. Sertakan hitungan dengan pemeriksaan ekspresi, dialog dua giliran, permintaan klarifikasi, serta kepatuhan format. Pertahankan pengujian mandiri terpisah dari evaluasi berbantuan RAG.

## Reproduksi

Dari akar repositori dengan Python, NumPy dan PyTorch tersedia, jalankan kedua perintah secara berurutan. Hasil JSON akan ditulis ulang. Penilaian manual dalam laporan ini khusus untuk keluaran yang disertakan.

```powershell
python scripts/evaluate_base_18k.py
python scripts/evaluate_base_18k.py --extra
```
