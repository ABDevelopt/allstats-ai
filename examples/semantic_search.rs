use allstats_ai::embedding::{EmbeddingConfig, EmbeddingModel, SemanticIndex};
use allstats_ai::nn::{infonce_loss, Module};
use allstats_ai::optim::{AdamW, Optimizer};
use allstats_ai::tensor::SeededRng;
use allstats_ai::tokenizer::{Tokenizer, WordTokenizer};
use std::time::Instant;

struct ConceptPair {
    id: &'static str,
    topic: &'static str,
    train_query: &'static str,
    unseen_query: &'static str,
    document: &'static str,
}

fn dataset() -> Vec<ConceptPair> {
    vec![
        ConceptPair {
            id: "bps_01",
            topic: "ketenagakerjaan",
            train_query: "pengangguran terbuka angkatan kerja tpt",
            unseen_query: "persentase pencari kerja menganggur terhadap angkatan kerja",
            document: "tingkat pengangguran terbuka tpt persentase jumlah pengangguran terhadap total angkatan kerja sakernas",
        },
        ConceptPair {
            id: "bps_02",
            topic: "ketenagakerjaan",
            train_query: "partisipasi angkatan kerja tpak",
            unseen_query: "proporsi penduduk usia kerja yang aktif secara ekonomi",
            document: "tingkat partisipasi angkatan kerja tpak perbandingan angkatan kerja dengan penduduk usia kerja 15 tahun ke atas",
        },
        ConceptPair {
            id: "bps_03",
            topic: "kemiskinan",
            train_query: "persentase penduduk miskin p0",
            unseen_query: "proporsi warga dengan pengeluaran di bawah garis kemiskinan",
            document: "persentase penduduk miskin p0 bagian penduduk rata rata pengeluaran per kapita di bawah garis kemiskinan susenas",
        },
        ConceptPair {
            id: "bps_04",
            topic: "kemiskinan",
            train_query: "indeks kedalaman kemiskinan p1",
            unseen_query: "jarak rata rata pengeluaran penduduk miskin dari batas garis",
            document: "indeks kedalaman kemiskinan p1 ukuran rata rata kesenjangan pengeluaran masing masing penduduk miskin terhadap garis kemiskinan",
        },
        ConceptPair {
            id: "bps_05",
            topic: "inflasi",
            train_query: "inflasi indeks harga konsumen ihk",
            unseen_query: "kenaikan harga barang jasa konsumen rumah tangga bulanan",
            document: "inflasi perubahan persentase indeks harga konsumen ihk yang mencerminkan kenaikan harga barang jasa konsumsi rumah tangga",
        },
        ConceptPair {
            id: "bps_06",
            topic: "inflasi",
            train_query: "inflasi inti komponen makanan bergejolak",
            unseen_query: "inflasi persisten tanpa komponen harga pangan bergejolak energi",
            document: "inflasi inti komponen ihk yang bersifat persisten dipengaruhi faktor fundamental di luar gejolak pangan dan energi",
        },
        ConceptPair {
            id: "bps_07",
            topic: "ekonomi",
            train_query: "produk domestik regional bruto pdrb",
            unseen_query: "total nilai tambah bruto seluruh lapangan usaha provinsi",
            document: "produk domestik regional bruto pdrb jumlah nilai tambah bruto yang dihasilkan seluruh unit usaha wilayah provinsi kabupaten",
        },
        ConceptPair {
            id: "bps_08",
            topic: "ekonomi",
            train_query: "laju pertumbuhan ekonomi atas dasar harga konstan",
            unseen_query: "pertumbuhan ekonomi riil tahun ke tahun q to q y on y",
            document: "laju pertumbuhan ekonomi dihitung dari perubahan pdrb atas dasar harga konstan untuk mengukur pertumbuhan produksi riil",
        },
        ConceptPair {
            id: "bps_09",
            topic: "pembangunan_manusia",
            train_query: "indeks pembangunan manusia ipm",
            unseen_query: "indeks komposit umur panjang pengetahuan standar hidup layak",
            document: "indeks pembangunan manusia ipm ukuran capaian pembangunan berdasarkan umur harapan hidup harapan lama sekolah pengeluaran riil",
        },
        ConceptPair {
            id: "bps_10",
            topic: "ketimpangan",
            train_query: "rasio gini ketimpangan pengeluaran",
            unseen_query: "ukuran pemerataan distribusi pendapatan pengeluaran penduduk",
            document: "gini ratio indikator tingkat ketimpangan distribusi pengeluaran penduduk bernilai nol pemerataan sempurna hingga satu",
        },
        ConceptPair {
            id: "bps_11",
            topic: "pertanian",
            train_query: "nilai tukar petani ntp",
            unseen_query: "daya tukar harga hasil produksi pertanian terhadap biaya konsumsi",
            document: "nilai tukar petani ntp rasio indeks harga yang diterima petani dengan indeks harga yang dibayar petani",
        },
        ConceptPair {
            id: "bps_12",
            topic: "pertanian",
            train_query: "luas panen produksi padi gabah kering giling",
            unseen_query: "estimasi luas panen padi metode kerangka sampel area ksa",
            document: "luas panen dan produksi padi gkg dihitung melalui survei kerangka sampel area ksa dan ubinan produktivitas",
        },
        ConceptPair {
            id: "bps_13",
            topic: "pariwisata",
            train_query: "tingkat penghunian kamar tpk hotel",
            unseen_query: "persentase kamar hotel berbintang yang terisi malam tamu",
            document: "tingkat penghunian kamar tpk perbandingan jumlah malam kamar yang terpakai terhadap total malam kamar tersedia hotel",
        },
        ConceptPair {
            id: "bps_14",
            topic: "perdagangan",
            train_query: "neraca perdagangan ekspor impor",
            unseen_query: "selisih nilai ekspor barang dan impor luar negeri",
            document: "neraca perdagangan selisih antara nilai total ekspor barang dengan nilai impor barang suatu negara pada periode tertentu",
        },
        ConceptPair {
            id: "bps_15",
            topic: "kependudukan",
            train_query: "angka kelahiran total tfr sensus penduduk",
            unseen_query: "rata rata jumlah anak yang dilahirkan perempuan masa reproduksi",
            document: "total fertility rate tfr rata rata jumlah anak yang dilahirkan seorang wanita selama masa usia subur 15 hingga 49 tahun",
        },
        ConceptPair {
            id: "bps_16",
            topic: "industri",
            train_query: "indeks produksi industri manufaktur besar sedang",
            unseen_query: "pertumbuhan output sektor pengolahan industri ibs",
            document: "indeks produksi industri manufaktur besar dan sedang mengukur perkembangan volume produksi perusahaan industri pengolahan",
        },
    ]
}

fn evaluate_recall(
    pairs: &[ConceptPair],
    model: &EmbeddingModel,
    tokenizer: &WordTokenizer,
    index: &SemanticIndex,
) -> (f32, f32) {
    let mut top1 = 0usize;
    let mut top3 = 0usize;
    for p in pairs {
        let qv = model.encode_text(p.unseen_query, tokenizer).unwrap();
        let hits = index.search(&qv, 3);
        if hits.first().map(|h| h.id.as_str()) == Some(p.id) {
            top1 += 1;
        }
        if hits.iter().any(|h| h.id == p.id) {
            top3 += 1;
        }
    }
    let n = pairs.len() as f32;
    (top1 as f32 / n, top3 as f32 / n)
}

fn main() {
    let t0 = Instant::now();
    let pairs = dataset();

    let mut fit_texts = Vec::with_capacity(pairs.len() * 2);
    for p in &pairs {
        fit_texts.push(p.train_query);
        fit_texts.push(p.document);
    }

    let mut tokenizer = WordTokenizer::new();
    tokenizer.fit(&fit_texts);
    println!("WordTokenizer vocab size: {}", tokenizer.vocab_size());

    let seed = 42u64;
    let mut rng = SeededRng::seed_from_u64(seed);
    let model = EmbeddingModel::new(
        EmbeddingConfig {
            vocab_size: tokenizer.vocab_size(),
            embed_dim: 32,
            use_projection: true,
        },
        &mut rng,
    );

    let corpus_items: Vec<(&str, &str, &str)> =
        pairs.iter().map(|p| (p.id, p.topic, p.document)).collect();

    let mut index_before = SemanticIndex::new();
    index_before
        .index_corpus(&corpus_items, &model, &tokenizer)
        .unwrap();
    let (r1_before, r3_before) = evaluate_recall(&pairs, &model, &tokenizer, &index_before);
    println!(
        "Before training (random weights) unseen Recall@1 = {:.2}%, Recall@3 = {:.2}%",
        r1_before * 100.0,
        r3_before * 100.0
    );

    let mut opt = AdamW::new(model.parameters(), 0.02, 0.0);
    let train_queries: Vec<&str> = pairs.iter().map(|p| p.train_query).collect();
    let train_docs: Vec<&str> = pairs.iter().map(|p| p.document).collect();

    let epochs = 140usize;
    let mut first_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    for epoch in 0..epochs {
        opt.zero_grad();
        let qv = model.encode_batch(&train_queries, &tokenizer).unwrap();
        let dv = model.encode_batch(&train_docs, &tokenizer).unwrap();
        let loss = infonce_loss(&qv, &dv, 0.15).unwrap();
        let val = loss.data().item().unwrap();
        if epoch == 0 {
            first_loss = val;
        }
        if epoch % 35 == 0 || epoch == epochs - 1 {
            println!("  epoch {epoch:3}: infonce = {val:.4}");
        }
        final_loss = val;
        loss.backward();
        opt.step();
    }
    assert!(
        final_loss < first_loss * 0.25,
        "InfoNCE loss did not drop enough: {first_loss} -> {final_loss}"
    );

    let mut index_after = SemanticIndex::new();
    index_after
        .index_corpus(&corpus_items, &model, &tokenizer)
        .unwrap();
    let (r1_after, r3_after) = evaluate_recall(&pairs, &model, &tokenizer, &index_after);
    println!(
        "After training unseen Recall@1 = {:.2}%, Recall@3 = {:.2}%",
        r1_after * 100.0,
        r3_after * 100.0
    );
    assert!(
        r3_after > r3_before && r1_after > r1_before,
        "unseen retrieval recall did not improve"
    );

    // Partial OOV query + 100% OOV query verification
    for query in [
        "berapa kenaikan harga konsumen rumah tangga zzz_oov_2026?",
        "istilah_asing_oov_alpha istilah_asing_oov_beta",
    ] {
        let qv = model.encode_text(query, &tokenizer).unwrap();
        assert!(qv.iter().all(|v| v.is_finite()), "NaN/Inf in OOV vector");
        let hits = index_after.search(&qv, 3);
        println!("\nQuery (OOV test): \"{query}\"");
        for (rank, h) in hits.iter().enumerate() {
            assert!(h.score.is_finite());
            println!(
                "  #{}: [{}] ({}) score={:.4}",
                rank + 1,
                h.id,
                h.topic,
                h.score
            );
        }
    }

    let ckpt_path = "checkpoints/semantic_search.json";
    model.save_checkpoint(ckpt_path, epochs, seed).unwrap();
    let (reloaded, _) = EmbeddingModel::load_checkpoint(ckpt_path).unwrap();
    let orig_vec = model
        .encode_text("indeks harga konsumen inflasi bulanan", &tokenizer)
        .unwrap();
    let rel_vec = reloaded
        .encode_text("indeks harga konsumen inflasi bulanan", &tokenizer)
        .unwrap();
    let max_diff = orig_vec
        .iter()
        .zip(rel_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    println!("\nCheckpoint reload max embedding diff: {max_diff:.2e}");
    assert!(max_diff < 1e-6);

    println!(
        "Completed semantic_search in {:.2} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}
