use crate::Tokenizer;
use allstats_tensor::JsonValue;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

pub const WORD_PAD_ID: usize = 0;
pub const WORD_UNK_ID: usize = 1;

/// Whitespace + punctuation-aware word-level tokenizer preserving numbers/decimals/years.
#[derive(Debug, Clone)]
pub struct WordTokenizer {
    token_to_id: HashMap<String, usize>,
    id_to_token: Vec<String>,
}

impl Default for WordTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl WordTokenizer {
    pub fn new() -> Self {
        let mut token_to_id = HashMap::new();
        token_to_id.insert("<pad>".to_string(), WORD_PAD_ID);
        token_to_id.insert("<unk>".to_string(), WORD_UNK_ID);
        let id_to_token = vec!["<pad>".to_string(), "<unk>".to_string()];
        Self {
            token_to_id,
            id_to_token,
        }
    }

    /// Splits text into lowercase tokens, keeping decimals/codes like `12,5` or `2025-08` intact.
    pub fn tokenize(text: &str) -> Vec<String> {
        let lower = text.to_lowercase();
        let chars: Vec<char> = lower.chars().collect();
        let mut tokens = Vec::new();
        let mut cur = String::new();

        for i in 0..chars.len() {
            let c = chars[i];
            let is_numeric_sep = (c == '.' || c == ',' || c == '-')
                && i > 0
                && i + 1 < chars.len()
                && chars[i - 1].is_ascii_digit()
                && chars[i + 1].is_ascii_digit();
            if c.is_alphanumeric() || is_numeric_sep {
                cur.push(c);
            } else {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
                if !c.is_whitespace() {
                    tokens.push(c.to_string());
                }
            }
        }
        if !cur.is_empty() {
            tokens.push(cur);
        }
        tokens
    }

    /// Builds vocabulary deterministically from a corpus slice.
    pub fn fit(&mut self, corpus: &[&str]) {
        let mut vocab_set = BTreeSet::new();
        for text in corpus {
            for tok in Self::tokenize(text) {
                vocab_set.insert(tok);
            }
        }
        for tok in vocab_set {
            if !self.token_to_id.contains_key(&tok) {
                let id = self.id_to_token.len();
                self.id_to_token.push(tok.clone());
                self.token_to_id.insert(tok, id);
            }
        }
    }

    pub fn token_id(&self, token: &str) -> usize {
        *self.token_to_id.get(token).unwrap_or(&WORD_UNK_ID)
    }

    pub fn to_json(&self) -> JsonValue {
        let arr = self
            .id_to_token
            .iter()
            .map(|t| JsonValue::Str(t.clone()))
            .collect();
        JsonValue::object(vec![("id_to_token", JsonValue::Array(arr))])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let arr = v
            .get("id_to_token")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "WordTokenizer json missing 'id_to_token'".to_string())?;
        let mut id_to_token = Vec::with_capacity(arr.len());
        let mut token_to_id = HashMap::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let s = item
                .as_str()
                .ok_or_else(|| "WordTokenizer vocab entry must be string".to_string())?
                .to_string();
            token_to_id.insert(s.clone(), idx);
            id_to_token.push(s);
        }
        Ok(Self {
            token_to_id,
            id_to_token,
        })
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        fs::write(path.as_ref(), self.to_json().to_string_pretty())
            .map_err(|e| format!("failed to write tokenizer: {e}"))
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read tokenizer: {e}"))?;
        let v = JsonValue::parse(&raw)?;
        Self::from_json(&v)
    }
}

impl Tokenizer for WordTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        let toks = Self::tokenize(text);
        if toks.is_empty() {
            return vec![WORD_UNK_ID];
        }
        toks.into_iter().map(|t| self.token_id(&t)).collect()
    }

    fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .filter(|&&id| id != WORD_PAD_ID)
            .map(|&id| {
                self.id_to_token
                    .get(id)
                    .map(String::as_str)
                    .unwrap_or("<unk>")
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    fn pad_id(&self) -> usize {
        WORD_PAD_ID
    }

    fn unk_id(&self) -> usize {
        WORD_UNK_ID
    }
}
