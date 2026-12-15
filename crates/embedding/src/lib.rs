pub mod index;
pub mod model;

pub use index::{IndexedDocument, SearchHit, SemanticIndex};
pub use model::{EmbeddingConfig, EmbeddingModel};

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_nn::{infonce_loss, triplet_loss, Module};
    use allstats_optim::{AdamW, Optimizer};
    use allstats_tensor::SeededRng;
    use allstats_tokenizer::{Tokenizer, WordTokenizer};

    #[test]
    fn test_infonce_and_unseen_oov_retrieval() {
        let pairs = vec![
            (
                "pengangguran terbuka angkatan kerja",
                "tpt tingkat pengangguran terbuka proporsi angkatan kerja tidak bekerja",
            ),
            (
                "inflasi harga konsumen",
                "ihk indeks harga konsumen mengukur perubahan harga barang jasa rumah tangga",
            ),
            (
                "kemiskinan garis pengeluaran",
                "persentase penduduk miskin berada di bawah garis kemiskinan pengeluaran",
            ),
            (
                "pertumbuhan ekonomi produk domestik",
                "pdrb nilai tambah barang jasa wilayah periode tertentu",
            ),
        ];

        let mut corpus_texts = Vec::new();
        for (q, d) in &pairs {
            corpus_texts.push(*q);
            corpus_texts.push(*d);
        }
        let mut tok = WordTokenizer::new();
        tok.fit(&corpus_texts);

        let mut rng = SeededRng::seed_from_u64(42);
        let model = EmbeddingModel::new(
            EmbeddingConfig {
                vocab_size: tok.vocab_size(),
                embed_dim: 24,
                use_projection: true,
            },
            &mut rng,
        );
        let mut opt = AdamW::new(model.parameters(), 0.03, 0.0);

        let queries: Vec<&str> = pairs.iter().map(|(q, _)| *q).collect();
        let docs: Vec<&str> = pairs.iter().map(|(_, d)| *d).collect();

        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for step in 0..80 {
            opt.zero_grad();
            let qv = model.encode_batch(&queries, &tok).unwrap();
            let dv = model.encode_batch(&docs, &tok).unwrap();
            let loss = infonce_loss(&qv, &dv, 0.15).unwrap();
            let val = loss.data().item().unwrap();
            if step == 0 {
                first_loss = val;
            }
            last_loss = val;
            loss.backward();
            opt.step();
        }
        assert!(
            last_loss < first_loss * 0.5,
            "InfoNCE loss did not drop enough: {first_loss} -> {last_loss}"
        );

        let mut index = SemanticIndex::new();
        let doc_items: Vec<(&str, &str, &str)> = pairs
            .iter()
            .enumerate()
            .map(|(i, (_, d))| match i {
                0 => ("d0", "tpt", *d),
                1 => ("d1", "ihk", *d),
                2 => ("d2", "kemiskinan", *d),
                _ => ("d3", "pdrb", *d),
            })
            .collect();
        index.index_corpus(&doc_items, &model, &tok).unwrap();

        // Unseen query + OOV words (tests that OOV token does not break retrieval)
        let q_vec = model
            .encode_text("inflasi harga konsumen xyz_oov_term", &tok)
            .unwrap();
        assert!(q_vec.iter().all(|v| v.is_finite()));
        let hits = index.search(&q_vec, 2);
        assert_eq!(hits[0].topic, "ihk");

        // 100% OOV query must be safe and finite
        let oov_vec = model
            .encode_text("kata_asing_1 kata_asing_2", &tok)
            .unwrap();
        assert!(oov_vec.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_triplet_loss_reduces() {
        let mut tok = WordTokenizer::new();
        tok.fit(&[
            "tingkat pengangguran terbuka",
            "penduduk tidak bekerja angkatan kerja",
            "produksi padi sawah panen",
        ]);
        let mut rng = SeededRng::seed_from_u64(7);
        let model = EmbeddingModel::new(
            EmbeddingConfig {
                vocab_size: tok.vocab_size(),
                embed_dim: 16,
                use_projection: false,
            },
            &mut rng,
        );
        let mut opt = AdamW::new(model.parameters(), 0.05, 0.0);

        let mut first = 0.0;
        let mut last = 0.0;
        for step in 0..40 {
            opt.zero_grad();
            let a = model
                .encode_batch(&["tingkat pengangguran terbuka"], &tok)
                .unwrap();
            let p = model
                .encode_batch(&["penduduk tidak bekerja angkatan kerja"], &tok)
                .unwrap();
            let n = model
                .encode_batch(&["produksi padi sawah panen"], &tok)
                .unwrap();
            let loss = triplet_loss(&a, &p, &n, 0.4).unwrap();
            let v = loss.data().item().unwrap();
            if step == 0 {
                first = v;
            }
            last = v;
            loss.backward();
            opt.step();
        }
        assert!(
            last < first,
            "triplet loss failed to drop: {first} -> {last}"
        );
    }
}
