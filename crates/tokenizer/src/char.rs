use crate::Tokenizer;
use allstats_tensor::JsonValue;
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

pub const CHAR_PAD_ID: usize = 0;
pub const CHAR_UNK_ID: usize = 1;
pub const CHAR_BOS_ID: usize = 2;
pub const CHAR_EOS_ID: usize = 3;

/// Unicode character-level tokenizer with special tokens `<pad>`, `<unk>`, `<bos>`, `<eos>`.
#[derive(Debug, Clone)]
pub struct CharTokenizer {
    char_to_id: HashMap<char, usize>,
    id_to_char: Vec<String>,
}

impl Default for CharTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl CharTokenizer {
    pub fn new() -> Self {
        Self {
            char_to_id: HashMap::new(),
            id_to_char: vec![
                "<pad>".to_string(),
                "<unk>".to_string(),
                "<bos>".to_string(),
                "<eos>".to_string(),
            ],
        }
    }

    pub fn fit(&mut self, corpus: &[&str]) {
        let mut chars = BTreeSet::new();
        for text in corpus {
            for c in text.chars() {
                chars.insert(c);
            }
        }
        for c in chars {
            if !self.char_to_id.contains_key(&c) {
                let id = self.id_to_char.len();
                self.char_to_id.insert(c, id);
                self.id_to_char.push(c.to_string());
            }
        }
    }

    pub fn encode_with_special(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<usize> {
        let mut ids = Vec::with_capacity(text.chars().count() + 2);
        if add_bos {
            ids.push(CHAR_BOS_ID);
        }
        for c in text.chars() {
            ids.push(*self.char_to_id.get(&c).unwrap_or(&CHAR_UNK_ID));
        }
        if add_eos {
            ids.push(CHAR_EOS_ID);
        }
        ids
    }

    pub fn bos_id(&self) -> usize {
        CHAR_BOS_ID
    }

    pub fn eos_id(&self) -> usize {
        CHAR_EOS_ID
    }

    pub fn to_json(&self) -> JsonValue {
        let arr = self
            .id_to_char
            .iter()
            .map(|c| JsonValue::Str(c.clone()))
            .collect();
        JsonValue::object(vec![("id_to_char", JsonValue::Array(arr))])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let arr = v
            .get("id_to_char")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| "CharTokenizer json missing 'id_to_char'".to_string())?;
        let mut id_to_char = Vec::with_capacity(arr.len());
        let mut char_to_id = HashMap::new();
        for (idx, item) in arr.iter().enumerate() {
            let s = item
                .as_str()
                .ok_or_else(|| "CharTokenizer vocab entry must be string".to_string())?
                .to_string();
            if idx >= 4 {
                let mut chars = s.chars();
                let ch = chars
                    .next()
                    .ok_or_else(|| "CharTokenizer entry cannot be empty".to_string())?;
                if chars.next().is_some() {
                    return Err("CharTokenizer entry must be a single char".to_string());
                }
                char_to_id.insert(ch, idx);
            }
            id_to_char.push(s);
        }
        Ok(Self {
            char_to_id,
            id_to_char,
        })
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        fs::write(path.as_ref(), self.to_json().to_string_pretty())
            .map_err(|e| format!("failed to write CharTokenizer: {e}"))
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read CharTokenizer: {e}"))?;
        let v = JsonValue::parse(&raw)?;
        Self::from_json(&v)
    }
}

impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        self.encode_with_special(text, false, false)
    }

    fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &id in ids {
            if id == CHAR_PAD_ID || id == CHAR_BOS_ID || id == CHAR_EOS_ID {
                continue;
            }
            if id == CHAR_UNK_ID {
                out.push('\u{FFFD}');
            } else if let Some(s) = self.id_to_char.get(id) {
                out.push_str(s);
            }
        }
        out
    }

    fn vocab_size(&self) -> usize {
        self.id_to_char.len()
    }

    fn pad_id(&self) -> usize {
        CHAR_PAD_ID
    }

    fn unk_id(&self) -> usize {
        CHAR_UNK_ID
    }
}
