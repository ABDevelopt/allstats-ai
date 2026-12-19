pub mod bench;
pub mod metrics;

pub use bench::run_allstats_bench;
pub use metrics::{percentile_ms, wilson_ci_95, BenchmarkSuiteReport, CategoryResult};

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_datasets::OntologyRecord;
    use allstats_embedding::Bm25Index;

    #[test]
    fn test_wilson_ci_and_percentiles() {
        let (lo, hi) = wilson_ci_95(9, 10);
        assert!(lo > 0.5 && lo < 0.9 && hi > 0.9 && hi <= 1.0);
        assert_eq!(wilson_ci_95(0, 0), (0.0, 0.0));

        let lats = [10.0, 2.0, 5.0, 1.0, 8.0];
        assert!((percentile_ms(&lats, 50.0) - 5.0).abs() < 1e-6);
        assert!((percentile_ms(&lats, 95.0) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn test_allstats_bench_10_categories_end_to_end() {
        let recs = vec![
            OntologyRecord {
                document_id: "bps_concept_msind:258".to_string(),
                family_id: "concept:tpt".to_string(),
                text: "Tingkat Pengangguran Terbuka (TPT) adalah persentase jumlah pengangguran terhadap jumlah angkatan kerja sakernas.".to_string(),
                language: "id".to_string(),
                topic: "ketenagakerjaan".to_string(),
                indicator: Some("Tingkat Pengangguran Terbuka".to_string()),
                region_code: None,
                region_name: None,
                reference_period: None,
                unit: Some("persen".to_string()),
                population: Some("angkatan kerja".to_string()),
                source: "BPS MSIND (SAKERNAS)".to_string(),
                source_url: None,
                license_status: "bps_public_metadata".to_string(),
                scheme: "msind".to_string(),
                code: Some("258".to_string()),
            },
            OntologyRecord {
                document_id: "bps_concept_msind:23887".to_string(),
                family_id: "concept:inflasi".to_string(),
                text: "Laju Inflasi adalah persentase perubahan Indeks Harga Konsumen (IHK) barang dan jasa konsumsi rumah tangga bulanan.".to_string(),
                language: "id".to_string(),
                topic: "inflasi".to_string(),
                indicator: Some("Indeks Harga Konsumen Inflasi".to_string()),
                region_code: None,
                region_name: None,
                reference_period: None,
                unit: Some("persen".to_string()),
                population: None,
                source: "BPS MSIND (Survei Harga Konsumen)".to_string(),
                source_url: None,
                license_status: "bps_public_metadata".to_string(),
                scheme: "msind".to_string(),
                code: Some("23887".to_string()),
            },
            OntologyRecord {
                document_id: "bps_class_kbli2025:01111".to_string(),
                family_id: "class:kbli2025:01".to_string(),
                text: "Klasifikasi Baku Lapangan Usaha Indonesia (KBLI 2025) kode 01111 (kelompok): Pertanian Jagung.".to_string(),
                language: "id".to_string(),
                topic: "klasifikasi_kbli2025".to_string(),
                indicator: None,
                region_code: None,
                region_name: None,
                reference_period: Some("2025".to_string()),
                unit: None,
                population: None,
                source: "BPS KBLI2025".to_string(),
                source_url: None,
                license_status: "bps_public_metadata".to_string(),
                scheme: "kbli2025".to_string(),
                code: Some("01111".to_string()),
            },
            OntologyRecord {
                document_id: "bps_concept_sdsn:33110001".to_string(),
                family_id: "concept:ipm".to_string(),
                text: "Indeks Pembangunan Manusia (IPM) mengukur pembangunan manusia dari umur panjang pengetahuan dan standar hidup layak.".to_string(),
                language: "id".to_string(),
                topic: "3.3.1".to_string(),
                indicator: Some("Indeks Pembangunan Manusia".to_string()),
                region_code: None,
                region_name: None,
                reference_period: None,
                unit: None,
                population: None,
                source: "BPS SDSN".to_string(),
                source_url: None,
                license_status: "bps_public_metadata".to_string(),
                scheme: "sdsn".to_string(),
                code: Some("33110001".to_string()),
            },
            OntologyRecord {
                document_id: "bps_class_kbji2026:2120".to_string(),
                family_id: "class:kbji2026:21".to_string(),
                text: "Klasifikasi Baku Jabatan Indonesia (KBJI 2026) kode 2120: Ahli Matematika Aktuaris dan Statistisi.".to_string(),
                language: "id".to_string(),
                topic: "klasifikasi_kbji2026".to_string(),
                indicator: None,
                region_code: None,
                region_name: None,
                reference_period: Some("2026".to_string()),
                unit: None,
                population: None,
                source: "BPS KBJI2026".to_string(),
                source_url: None,
                license_status: "bps_public_metadata".to_string(),
                scheme: "kbji2026".to_string(),
                code: Some("2120".to_string()),
            },
        ];

        let bm25 = Bm25Index::build(recs.clone());
        let report = run_allstats_bench(&bm25, None, &recs);
        assert_eq!(report.categories.len(), 10);
        // The sample corpus has none of the independent QA/method gold IDs.
        for cat in &report.categories {
            if matches!(cat.category.as_str(), "StatQA-ID" | "StatMethod-ID") {
                assert_eq!(cat.score, 0.0);
                assert!(cat
                    .error_notes
                    .iter()
                    .all(|n| n.contains("Missing held-out")));
            }
        }
        assert!(report.summary_passed >= 7, "{}", report.to_markdown());
    }
}
