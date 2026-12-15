pub mod char;
pub mod word;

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
}
