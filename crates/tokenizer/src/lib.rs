pub mod bpe;
pub mod char;
pub mod gguf_bpe;
pub mod word;

pub use bpe::{
    pre_tokenize, BpeStats, BpeTokenizer, BPE_BASE_VOCAB, BPE_BOS_ID, BPE_EOS_ID, BPE_PAD_ID,
    BPE_UNK_ID,
};
pub use char::{CharTokenizer, CHAR_BOS_ID, CHAR_EOS_ID, CHAR_PAD_ID, CHAR_UNK_ID};
pub use gguf_bpe::{GgufTokenizer, GgufVocabKind};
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

    #[test]
    fn test_gguf_gpt2_byte_bpe_special_tokens_and_roundtrip() {
        let tokens = vec![
            "<|endoftext|>".to_string(),
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
            "h".to_string(),
            "a".to_string(),
            "l".to_string(),
            "o".to_string(),
            "Ġ".to_string(),
            "Ċ".to_string(),
            "u".to_string(),
            "s".to_string(),
            "e".to_string(),
            "r".to_string(),
            "1".to_string(),
            "2".to_string(),
            "ha".to_string(),
            "lo".to_string(),
            "halo".to_string(),
            "Ġha".to_string(),
            "Ġhalo".to_string(),
            "us".to_string(),
            "er".to_string(),
            "user".to_string(),
        ];
        let token_types = tokens
            .iter()
            .map(|t| if t.starts_with("<|") { 3 } else { 1 })
            .collect::<Vec<i32>>();
        let merges = vec![
            "h a".to_string(),
            "l o".to_string(),
            "ha lo".to_string(),
            "Ġ halo".to_string(),
            "u s".to_string(),
            "e r".to_string(),
            "us er".to_string(),
        ];
        let tok = GgufTokenizer::from_gguf_metadata(
            "gpt2".to_string(),
            "qwen2".to_string(),
            tokens,
            vec![],
            token_types,
            merges,
            None,
            Some(2),
            Some(0),
            Some(0),
            Some(false),
            Some(false),
            None,
        )
        .unwrap();

        let prompt = "<|im_start|>user\nhalo halo 12<|im_end|>";
        let ids = tok.encode(prompt);
        assert_eq!(ids[0], 1); // <|im_start|>
        assert_eq!(*ids.last().unwrap(), 2); // <|im_end|>
        assert!(ids.contains(&17)); // "halo"
        assert!(ids.contains(&19)); // "Ġhalo"
                                    // qwen2 pre-tokenizer splits numbers into single digits ("1", "2")
        assert!(ids.contains(&13));
        assert!(ids.contains(&14));

        assert_eq!(tok.decode_with_options(&ids, false), prompt);
        assert_eq!(tok.decode(&ids), "user\nhalo halo 12");
    }

    #[test]
    fn test_gguf_sentencepiece_scores_and_byte_fallback() {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
            "\u{2581}".to_string(),
            "h".to_string(),
            "i".to_string(),
            "\u{2581}h".to_string(),
            "\u{2581}hi".to_string(),
        ];
        let mut scores = vec![0.0, 0.0, 0.0, -1.0, -5.0, -5.0, -0.5, -0.1];
        let mut token_types = vec![2, 3, 3, 1, 1, 1, 1, 1];
        for b in 0u16..=255u16 {
            tokens.push(format!("<0x{b:02X}>"));
            scores.push(-10.0);
            token_types.push(6);
        }

        let tok = GgufTokenizer::from_gguf_metadata(
            "llama".to_string(),
            "default".to_string(),
            tokens,
            scores,
            token_types,
            vec![],
            Some(1),
            Some(2),
            Some(0),
            Some(0),
            Some(true),
            Some(false),
            Some(true),
        )
        .unwrap();

        let ids = tok.encode("hi €");
        assert_eq!(ids[0], 1); // BOS <s>
        assert!(ids.contains(&7)); // ▁hi merged by highest score (-0.1)
        let decoded = tok.decode(&ids);
        assert_eq!(decoded.trim_start(), "hi €");
    }
}
