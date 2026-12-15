use crate::Tokenizer;
use allstats_tensor::JsonValue;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const BPE_PAD_ID: usize = 0;
pub const BPE_UNK_ID: usize = 1;
pub const BPE_BOS_ID: usize = 2;
pub const BPE_EOS_ID: usize = 3;
pub const BPE_BYTE_OFFSET: usize = 4;
pub const BPE_BASE_VOCAB: usize = 260; // 4 specials + 256 bytes

/// Evaluation metrics for BPE tokenization quality.
#[derive(Debug, Clone)]
pub struct BpeStats {
    pub total_chars: usize,
    pub total_bytes: usize,
    pub total_words: usize,
    pub total_tokens: usize,
    pub unk_count: usize,
    pub fertility: f64,
    pub compression_ratio: f64,
}

/// Lossless statistical-aware pre-tokenizer (`pre_tokenize(text).concat() == text`).
/// Keeps an optional single leading `' '` attached to alphabetic words or statistical numbers
/// (e.g. `" pengangguran"`, `" 12,5"`, `" 2025-08"`, `" 64"`).
pub fn pre_tokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < n {
        let mut piece = String::new();
        let has_leading_space = chars[i] == ' '
            && i + 1 < n
            && (chars[i + 1].is_alphabetic() || chars[i + 1].is_ascii_digit());
        if has_leading_space {
            piece.push(' ');
            i += 1;
        }

        if chars[i].is_alphabetic() {
            while i < n && chars[i].is_alphabetic() {
                piece.push(chars[i]);
                i += 1;
            }
            out.push(piece);
        } else if chars[i].is_ascii_digit() {
            while i < n {
                let c = chars[i];
                let is_num_sep = (c == '.' || c == ',' || c == '-')
                    && i + 1 < n
                    && chars[i + 1].is_ascii_digit();
                if c.is_ascii_digit() || is_num_sep {
                    piece.push(c);
                    i += 1;
                } else {
                    break;
                }
            }
            out.push(piece);
        } else {
            piece.push(chars[i]);
            i += 1;
            out.push(piece);
        }
    }
    out
}

/// Byte-level Byte Pair Encoding (BPE) tokenizer with guaranteed UTF-8 byte fallback.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    vocab_bytes: Vec<Vec<u8>>,
    merges: Vec<(usize, usize)>,
    merge_ranks: HashMap<(usize, usize), usize>,
}

impl Default for BpeTokenizer {
    fn default() -> Self {
        Self::new_base()
    }
}

impl BpeTokenizer {
    /// Creates an untrained base byte-level tokenizer (`vocab_size = 260`).
    pub fn new_base() -> Self {
        let mut vocab_bytes = Vec::with_capacity(BPE_BASE_VOCAB);
        vocab_bytes.push(b"<pad>".to_vec());
        vocab_bytes.push(b"<unk>".to_vec());
        vocab_bytes.push(b"<bos>".to_vec());
        vocab_bytes.push(b"<eos>".to_vec());
        for b in 0u8..=255u8 {
            vocab_bytes.push(vec![b]);
        }
        Self {
            vocab_bytes,
            merges: Vec::new(),
            merge_ranks: HashMap::new(),
        }
    }

    /// Trains BPE merges from `corpus` up to `target_vocab_size` stopping if max pair freq < `min_freq`.
    pub fn train(corpus: &[&str], target_vocab_size: usize, min_freq: usize) -> Self {
        let mut tok = Self::new_base();
        let target = target_vocab_size.max(BPE_BASE_VOCAB);

        let mut piece_counts: HashMap<String, usize> = HashMap::new();
        for &doc in corpus {
            for piece in pre_tokenize(doc) {
                *piece_counts.entry(piece).or_insert(0) += 1;
            }
        }

        let mut word_freqs: Vec<(Vec<usize>, usize)> = piece_counts
            .into_iter()
            .map(|(piece, freq)| {
                let ids = piece
                    .as_bytes()
                    .iter()
                    .map(|&b| BPE_BYTE_OFFSET + (b as usize))
                    .collect();
                (ids, freq)
            })
            .collect();

        while tok.vocab_bytes.len() < target {
            let mut pair_counts: HashMap<(usize, usize), usize> = HashMap::new();
            for (ids, freq) in &word_freqs {
                for w in ids.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *freq;
                }
            }

            let best = pair_counts
                .into_iter()
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));

            let Some((best_pair, best_count)) = best else {
                break;
            };
            if best_count < min_freq.max(1) {
                break;
            }

            let new_id = tok.vocab_bytes.len();
            let mut merged_bytes = tok.vocab_bytes[best_pair.0].clone();
            merged_bytes.extend_from_slice(&tok.vocab_bytes[best_pair.1]);
            tok.vocab_bytes.push(merged_bytes);

            let rank = tok.merges.len();
            tok.merges.push(best_pair);
            tok.merge_ranks.insert(best_pair, rank);

            for (ids, _) in &mut word_freqs {
                if ids.len() >= 2 {
                    apply_merge_in_place(ids, best_pair, new_id);
                }
            }
        }

        tok
    }

    pub fn bos_id(&self) -> usize {
        BPE_BOS_ID
    }

    pub fn eos_id(&self) -> usize {
        BPE_EOS_ID
    }

    pub fn num_merges(&self) -> usize {
        self.merges.len()
    }

    pub fn encode_with_special(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if add_bos {
            out.push(BPE_BOS_ID);
        }
        for piece in pre_tokenize(text) {
            let mut ids: Vec<usize> = piece
                .as_bytes()
                .iter()
                .map(|&b| BPE_BYTE_OFFSET + (b as usize))
                .collect();
            while ids.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_pair = None;
                for w in ids.windows(2) {
                    let pair = (w[0], w[1]);
                    if let Some(&rank) = self.merge_ranks.get(&pair) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_pair = Some(pair);
                        }
                    }
                }
                let Some(pair) = best_pair else {
                    break;
                };
                let new_id = BPE_BASE_VOCAB + best_rank;
                apply_merge_in_place(&mut ids, pair, new_id);
            }
            out.extend(ids);
        }
        if add_eos {
            out.push(BPE_EOS_ID);
        }
        out
    }

    /// Evaluates token fertility and byte compression ratio on a slice of texts.
    pub fn evaluate(&self, texts: &[&str]) -> BpeStats {
        let mut total_chars = 0usize;
        let mut total_bytes = 0usize;
        let mut total_words = 0usize;
        let mut total_tokens = 0usize;
        let mut unk_count = 0usize;

        for &t in texts {
            total_chars += t.chars().count();
            total_bytes += t.len();
            total_words += t.split_whitespace().count();
            let ids = self.encode(t);
            total_tokens += ids.len();
            unk_count += ids.iter().filter(|&&id| id == BPE_UNK_ID).count();
        }
        let fertility = (total_tokens as f64) / (total_words.max(1) as f64);
        let compression_ratio = (total_bytes as f64) / (total_tokens.max(1) as f64);
        BpeStats {
            total_chars,
            total_bytes,
            total_words,
            total_tokens,
            unk_count,
            fertility,
            compression_ratio,
        }
    }

    pub fn to_json(&self) -> JsonValue {
        let merges_arr = self
            .merges
            .iter()
            .map(|&(a, b)| {
                JsonValue::Array(vec![
                    JsonValue::Number(a as f64),
                    JsonValue::Number(b as f64),
                ])
            })
            .collect();
        JsonValue::object(vec![
            (
                "vocab_size",
                JsonValue::Number(self.vocab_bytes.len() as f64),
            ),
            ("merges", JsonValue::Array(merges_arr)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let merges_arr = v
            .get("merges")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "BpeTokenizer json missing 'merges'".to_string())?;
        let mut tok = Self::new_base();
        for (rank, entry) in merges_arr.iter().enumerate() {
            let pair_arr = entry
                .as_array()
                .ok_or_else(|| "BpeTokenizer merge entry must be array".to_string())?;
            if pair_arr.len() != 2 {
                return Err("BpeTokenizer merge pair must have len 2".to_string());
            }
            let a = pair_arr[0]
                .as_usize()
                .ok_or_else(|| "invalid merge id[0]".to_string())?;
            let b = pair_arr[1]
                .as_usize()
                .ok_or_else(|| "invalid merge id[1]".to_string())?;
            if a >= tok.vocab_bytes.len() || b >= tok.vocab_bytes.len() {
                return Err(format!("merge ids ({a}, {b}) out of bounds"));
            }
            let mut merged = tok.vocab_bytes[a].clone();
            merged.extend_from_slice(&tok.vocab_bytes[b]);
            tok.vocab_bytes.push(merged);
            tok.merges.push((a, b));
            tok.merge_ranks.insert((a, b), rank);
        }
        Ok(tok)
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create tokenizer dir: {e}"))?;
            }
        }
        fs::write(path_ref, self.to_json().to_string_pretty())
            .map_err(|e| format!("failed to write BpeTokenizer: {e}"))
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read BpeTokenizer: {e}"))?;
        let v = JsonValue::parse(&raw)?;
        Self::from_json(&v)
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        self.encode_with_special(text, false, false)
    }

    fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id == BPE_PAD_ID || id == BPE_BOS_ID || id == BPE_EOS_ID {
                continue;
            }
            if id == BPE_UNK_ID {
                bytes.extend_from_slice("\u{FFFD}".as_bytes());
            } else if let Some(tok_bytes) = self.vocab_bytes.get(id) {
                bytes.extend_from_slice(tok_bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn vocab_size(&self) -> usize {
        self.vocab_bytes.len()
    }

    fn pad_id(&self) -> usize {
        BPE_PAD_ID
    }

    fn unk_id(&self) -> usize {
        BPE_UNK_ID
    }
}

fn apply_merge_in_place(ids: &mut Vec<usize>, pair: (usize, usize), new_id: usize) {
    let mut i = 0usize;
    let mut write = 0usize;
    let len = ids.len();
    while i < len {
        if i + 1 < len && ids[i] == pair.0 && ids[i + 1] == pair.1 {
            ids[write] = new_id;
            i += 2;
        } else {
            ids[write] = ids[i];
            i += 1;
        }
        write += 1;
    }
    ids.truncate(write);
}
