pub mod clean;
pub mod dedup;
pub mod filter;
pub mod hash;
pub mod pipeline;
pub mod schema;

pub use clean::{clean_text, normalize_for_hash};
pub use dedup::{DedupOutcome, Deduplicator};
pub use filter::{detect_pii, filter_record, FilterConfig, FilterRejection};
pub use hash::{fnv1a_64, sha256_bytes, sha256_file, sha256_hex};
pub use pipeline::{load_jsonl, run_pipeline, verify_no_leakage, CorpusReport, PipelineConfig};
pub use schema::{OntologyRecord, RawRecord, SourceManifest};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_clean_text_html_and_boilerplate() {
        let raw = "Halaman 1 dari 12\n<p>Tingkat&nbsp;pengangguran &amp; kemiskinan\u{FFFD}</p>\nwww.bps.go.id\n";
        let cleaned = clean_text(raw);
        assert_eq!(cleaned, "Tingkat pengangguran & kemiskinan");
    }

    #[test]
    fn test_pii_detection_and_clean_statistical_text() {
        assert_eq!(
            detect_pii("NIK warga 3273011204900001 terdaftar"),
            Some("nik_16_digit")
        );
        assert_eq!(
            detect_pii("hubungi email contoh@domain.go.id"),
            Some("email")
        );
        assert_eq!(
            detect_pii("kontak hp 081234567890 aktif"),
            Some("phone_mobile")
        );
        assert_eq!(
            detect_pii("Authorization: Bearer abcdef123456"),
            Some("credential")
        );
        assert_eq!(
            detect_pii("koordinat -6.20876, 106.84559 jakarta"),
            Some("gps_coords")
        );

        // Clean statistical descriptions must NOT trigger false positives
        let clean = "Tingkat Pengangguran Terbuka (TPT) Kalimantan Timur (kode 64) pada Agustus 2025 tercatat 4,85% berdasarkan Sakernas KBLI 2025.";
        assert_eq!(detect_pii(clean), None);
    }

    #[test]
    fn test_dedup_exact_and_near() {
        let mut d = Deduplicator::new(0.85);
        let a = "Tingkat pengangguran terbuka adalah persentase jumlah pengangguran terhadap total angkatan kerja nasional tahun 2025.";
        let b = "Tingkat pengangguran terbuka adalah persentase jumlah pengangguran terhadap total angkatan kerja nasional tahun 2025!";
        let c = "Tingkat pengangguran terbuka adalah persentase jumlah pengangguran terhadap total angkatan kerja nasional tahun 2024.";
        let diff = "Indeks Pembangunan Manusia mengukur capaian umur panjang, pendidikan, dan standar hidup layak masyarakat Indonesia.";

        assert_eq!(d.check_and_insert(a), DedupOutcome::Unique);
        assert_eq!(d.check_and_insert(b), DedupOutcome::ExactDuplicate);
        assert_eq!(d.check_and_insert(c), DedupOutcome::NearDuplicate);
        assert_eq!(d.check_and_insert(diff), DedupOutcome::Unique);
    }

    #[test]
    fn test_pipeline_end_to_end_and_zero_leakage() {
        let tmp = std::env::temp_dir().join("allstats_datasets_e2e_test");
        let _ = fs::remove_dir_all(&tmp);
        let raw_dir = tmp.join("raw_src");
        let out_dir = tmp.join("out");
        fs::create_dir_all(&raw_dir).unwrap();

        let records = [
            r#"{"document_id":"d1","family_id":"fam_a","text":"Tingkat pengangguran terbuka mengukur persentase angkatan kerja yang tidak bekerja pada 2025.","language":"id","topic":"ketenagakerjaan","source":"BPS","license_status":"bps_public_metadata","scheme":"sdsn"}"#,
            r#"{"document_id":"d2","family_id":"fam_a","text":"Partisipasi angkatan kerja menunjukkan proporsi penduduk usia kerja yang aktif secara ekonomi.","language":"id","topic":"ketenagakerjaan","source":"BPS","license_status":"bps_public_metadata","scheme":"sdsn"}"#,
            r#"{"document_id":"d3","family_id":"fam_b","text":"Inflasi dihitung dari indeks harga konsumen untuk memantau perubahan harga barang dan jasa.","language":"id","topic":"inflasi","source":"BPS","license_status":"bps_public_metadata","scheme":"msind"}"#,
            r#"{"document_id":"d4","family_id":"fam_c","text":"Produk domestik regional bruto mencerminkan nilai tambah bruto seluruh sektor lapangan usaha.","language":"id","topic":"ekonomi","source":"BPS","license_status":"bps_public_metadata","scheme":"sirusa"}"#,
            r#"{"document_id":"d5_dup","family_id":"fam_d","text":"Produk domestik regional bruto mencerminkan nilai tambah bruto seluruh sektor lapangan usaha.","language":"id","topic":"ekonomi","source":"BPS","license_status":"bps_public_metadata","scheme":"sirusa"}"#,
            r#"{"document_id":"d6_pii","family_id":"fam_e","text":"Responden dengan NIK 3273011204900001 memiliki pendapatan tertentu di survei.","language":"id","topic":"pii","source":"BPS","license_status":"bps_public_metadata","scheme":"sdsn"}"#,
        ];
        let jsonl = records.join("\n") + "\n";
        let records_path = raw_dir.join("records.jsonl");
        fs::write(&records_path, &jsonl).unwrap();
        let sha = sha256_file(&records_path).unwrap();

        let manifest = SourceManifest {
            source_id: "test_src".to_string(),
            source_name: "Test Source".to_string(),
            source_kind: "synthetic".to_string(),
            download_date: "2026-12-15T00:00:00Z".to_string(),
            version: "1.0".to_string(),
            sha256: sha,
            license_status: "bps_public_metadata".to_string(),
            source_url: None,
            processing_status: "acquired".to_string(),
            record_count: records.len(),
        };
        manifest
            .save_to_file(raw_dir.join("source_manifest.json"))
            .unwrap();

        let report = run_pipeline(&[raw_dir], &out_dir, &PipelineConfig::default()).unwrap();
        assert_eq!(report.raw_records, 6);
        assert_eq!(report.rejected_pii, 1);
        assert_eq!(report.exact_dups_removed, 1);
        assert_eq!(report.kept_records, 4);
        assert_eq!(
            report.train_records + report.val_records + report.test_records,
            4
        );
        assert!(out_dir.join("corpus_stats.json").exists());
        assert!(out_dir.join("audit_sample.md").exists());

        let _ = fs::remove_dir_all(&tmp);
    }
}
