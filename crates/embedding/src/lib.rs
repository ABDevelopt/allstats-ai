pub mod family;
pub mod index;
pub mod mlm;
pub mod model;
pub mod retrieval;
pub mod scacl;

pub use family::{estimate_encoder_params, EmbeddingFamily};
pub use index::{IndexedDocument, SearchHit, SemanticIndex};
pub use mlm::{mask_batch, MlmModel};
pub use model::{EmbeddingConfig, EmbeddingModel};
pub use retrieval::{
    encode_texts_with_encoder, evaluate_retrieval, rrf_fuse, tokenize_padded, weighted_fuse,
    Bm25Index, ContextReranker, DenseRetriever, MetadataFilter, RankedHit, RerankedHit,
    RetrievalMetrics,
};
pub use scacl::{infonce_filtered_loss, scacl_graded_loss, scacl_non_graded_loss};

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_autograd::{check_gradients, Var};
    use allstats_datasets::OntologyRecord;
    use allstats_nn::{infonce_loss, triplet_loss, Module};
    use allstats_optim::{AdamW, Optimizer};
    use allstats_tensor::{SeededRng, Tensor};
    use allstats_tokenizer::{Tokenizer, WordTokenizer};
    use std::collections::HashMap;

    #[test]
    fn test_infonce_and_unseen_oov_retrieval() {
        let pairs = [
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

        let q_vec = model
            .encode_text("inflasi harga konsumen xyz_oov_term", &tok)
            .unwrap();
        assert!(q_vec.iter().all(|v| v.is_finite()));
        let hits = index.search(&q_vec, 2);
        assert_eq!(hits[0].topic, "ihk");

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

    #[test]
    fn test_embedding_families_param_counts() {
        let micro = estimate_encoder_params(&EmbeddingFamily::Micro.config(None));
        let tiny = estimate_encoder_params(&EmbeddingFamily::Tiny.config(None));
        let small = estimate_encoder_params(&EmbeddingFamily::Small.config(None));
        let base = estimate_encoder_params(&EmbeddingFamily::Base.config(None));

        assert!(micro < tiny && tiny < small && small < base);
        assert!(tiny > 5_000_000 && tiny < 12_000_000, "tiny={tiny}");
        assert!(small > 18_000_000 && small < 30_000_000, "small={small}");
        assert!(base > 100_000_000 && base < 150_000_000, "base={base}");
    }

    #[test]
    fn test_mlm_masking_and_loss_drop() {
        let mut rng = SeededRng::seed_from_u64(17);
        let cfg = EmbeddingFamily::Micro.config(Some(48));
        let mlm = MlmModel::new(cfg, &mut rng).unwrap();
        let mut opt = AdamW::new(mlm.parameters(), 0.03, 0.0);

        let seqs = vec![
            vec![4, 8, 12, 16, 20, 24, 28, 32],
            vec![5, 9, 13, 17, 21, 25, 29, 0],
        ];
        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..45 {
            opt.zero_grad();
            let (masked, targets) = mask_batch(&seqs, 48, 1, 0, 0.25, &mut rng);
            let (loss, _acc) = mlm.mlm_loss_and_acc(&masked, &targets, 0).unwrap();
            let val = loss.data().item().unwrap();
            if step == 0 {
                first_loss = val;
            }
            last_loss = val;
            loss.backward();
            opt.step();
        }
        assert!(
            last_loss < first_loss * 0.70,
            "MLM loss did not drop: {first_loss} -> {last_loss}"
        );
    }

    #[test]
    fn test_scacl_losses_grad_check() {
        let mut rng = SeededRng::seed_from_u64(29);
        let q = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.7, &mut rng));
        let d3 = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.7, &mut rng));
        let d2 = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.7, &mut rng));
        let d1 = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.7, &mut rng));
        let d0 = Var::param(Tensor::randn(vec![3, 4], 0.0, 0.7, &mut rng));
        let fams = ["fam_a", "fam_a", "fam_b"];

        let r1 = check_gradients(
            "infonce_filtered",
            &[&q, &d3],
            || infonce_filtered_loss(&q, &d3, &fams, 0.25).unwrap(),
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(r1.is_ok(), "{r1:?}");

        let r2 = check_gradients(
            "scacl_non_graded",
            &[&q, &d3, &d0],
            || scacl_non_graded_loss(&q, &d3, &d0, &fams, 0.25).unwrap(),
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(r2.is_ok(), "{r2:?}");

        let r3 = check_gradients(
            "scacl_graded",
            &[&q, &d3, &d2, &d1, &d0],
            || scacl_graded_loss(&q, &d3, &d2, &d1, &d0, &fams, 0.25, 0.4).unwrap(),
            1e-3,
            4e-3,
            3e-2,
        );
        assert!(r3.is_ok(), "{r3:?}");
    }

    #[test]
    fn test_bm25_metadata_filter_rrf_and_ndcg() {
        let make_rec =
            |id: &str, scheme: &str, code: Option<&str>, topic: &str, text: &str| OntologyRecord {
                document_id: id.to_string(),
                family_id: format!("fam_{id}"),
                text: text.to_string(),
                language: "id".to_string(),
                topic: topic.to_string(),
                indicator: None,
                region_code: None,
                region_name: None,
                reference_period: Some("2025".to_string()),
                unit: Some("persen".to_string()),
                population: None,
                source: format!("BPS {scheme}"),
                source_url: None,
                license_status: "bps_public_metadata".to_string(),
                scheme: scheme.to_string(),
                code: code.map(str::to_string),
            };

        let records = vec![
            make_rec(
                "d0",
                "kbli2025",
                Some("01111"),
                "klasifikasi_kbli2025",
                "Klasifikasi Baku Lapangan Usaha Indonesia KBLI 2025 kode 01111: Pertanian Jagung.",
            ),
            make_rec(
                "d1",
                "sdsn",
                Some("TPT"),
                "ketenagakerjaan",
                "Tingkat Pengangguran Terbuka persentase angkatan kerja tidak bekerja tahun 2025.",
            ),
            make_rec(
                "d2",
                "kbli2025",
                Some("01121"),
                "klasifikasi_kbli2025",
                "Klasifikasi Baku Lapangan Usaha Indonesia KBLI 2025 kode 01121: Pertanian Padi Hibrida.",
            ),
        ];

        let bm25 = Bm25Index::build(records.clone());
        let filter = MetadataFilter {
            scheme: Some("kbli2025".to_string()),
            ..Default::default()
        };
        let hits = bm25.search("pertanian jagung 01111", Some(&filter), 5);
        assert_eq!(hits[0].doc_idx, 0);

        let reranked = ContextReranker.rerank("01111 jagung", &hits, bm25.records(), 3);
        assert_eq!(reranked[0].document_id, "d0");

        let fused = rrf_fuse(&[(&hits, 1.0)], 60.0, 3);
        assert_eq!(fused[0].doc_idx, 0);

        let mut grades = HashMap::new();
        grades.insert(0usize, 3u8);
        grades.insert(2usize, 1u8);
        let eval_q = vec![("pertanian jagung 01111".to_string(), 0usize, grades)];
        let metrics = evaluate_retrieval(&eval_q, |q| bm25.search(q, Some(&filter), 10));
        assert!((metrics.recall_at_1 - 1.0).abs() < 1e-6);
        assert!((metrics.mrr_at_10 - 1.0).abs() < 1e-6);
        assert!((metrics.ndcg_at_10 - 1.0).abs() < 1e-6);
    }
}
