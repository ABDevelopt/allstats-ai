pub mod bpe;
pub mod char;
pub mod word;

pub use bpe::{
    pre_tokenize, BpeStats, BpeTokenizer, BPE_BASE_VOCAB, BPE_BOS_ID, BPE_EOS_ID, BPE_PAD_ID,
    BPE_UNK_ID,
};
pub use char::{CharTokenizer, CHAR_BOS_ID, CHAR_EOS_ID, CHAR_PAD_ID, CHAR_UNK_ID};
pub use word::{WordTokenizer, WORD_PAD_ID, WORD_UNK_ID};

/// Common tokenizer interface.
pub trait Tokenizer {
    fn encode(&self, text: &str) -> Vec<usize>;
    fn decode(&self, ids: &[usize]) -> String;
    fn vocab_size(&self) -> usize;
    fn pad_id(&self) -> usize;
    fn unk_id(&self) -> usize;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_word_tokenizer_numbers_and_oov() {
        let mut tok = WordTokenizer::new();
        tok.fit(&["Tingkat kemiskinan tercatat 12,5% pada tahun 2025."]);
        let tokens = WordTokenizer::tokenize("Tingkat kemiskinan tercatat 12,5% pada tahun 2025.");
        assert!(tokens.contains(&"12,5".to_string()));
        assert!(tokens.contains(&"2025".to_string()));

        let ids = tok.encode("Tingkat pengangguran zzzunknown 2025");
        assert_eq!(ids[1], WORD_UNK_ID);
        assert_eq!(ids[2], WORD_UNK_ID);
        assert_ne!(ids[0], WORD_UNK_ID);
        assert_ne!(ids[3], WORD_UNK_ID);
    }

    #[test]
    fn test_char_tokenizer_unicode_roundtrip() {
        let mut tok = CharTokenizer::new();
        let sample = "Indeks Harga Konsumen (IHK) naik 2,4% — BPS 2025.";
        tok.fit(&[sample]);
        let ids = tok.encode(sample);
        assert_eq!(tok.decode(&ids), sample);
    }

    #[test]
    fn test_bpe_lossless_roundtrip_compression_and_json() {
        let corpus = [
            "Tingkat Pengangguran Terbuka (TPT) Kalimantan Timur pada 2025-08 sebesar 5,32%.",
            "Indeks Harga Konsumen (IHK) dan inflasi inti diukur setiap bulan oleh BPS.",
            "Klasifikasi Baku Lapangan Usaha Indonesia (KBLI 2025) kode 01111: Pertanian Jagung.",
            "Produk Domestik Regional Bruto (PDRB) atas dasar harga konstan 2010=100.",
        ];
        let tok = BpeTokenizer::train(&corpus, 340, 2);
        assert!(tok.vocab_size() > BPE_BASE_VOCAB);

        let unseen = "Survei Sakernas 2025-08 mencatat TPT sebesar 12,5% — kata_unik_xyz €100.";
        assert_eq!(pre_tokenize(unseen).concat(), unseen);
        let ids = tok.encode(unseen);
        assert!(!ids.contains(&BPE_UNK_ID));
        assert_eq!(tok.decode(&ids), unseen);

        let stats = tok.evaluate(&corpus);
        assert_eq!(stats.unk_count, 0);
        assert!(
            stats.compression_ratio > 1.2,
            "expected compression > 1.2, got {}",
            stats.compression_ratio
        );

        let reloaded = BpeTokenizer::from_json(&tok.to_json()).unwrap();
        assert_eq!(reloaded.encode(unseen), ids);
        assert_eq!(reloaded.decode(&ids), unseen);
    }
}
