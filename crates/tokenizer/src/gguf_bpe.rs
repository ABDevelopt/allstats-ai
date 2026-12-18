use std::collections::HashMap;

use crate::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufVocabKind {
    Gpt2ByteBpe,
    SentencePiece,
}

/// Native tokenizer built directly from GGUF `tokenizer.ggml.*` metadata.
///
/// Supports GPT-2 / Qwen2 / Llama-3 byte-level BPE (`tokenizer.ggml.model == "gpt2"`)
/// and SentencePiece BPE (`tokenizer.ggml.model == "llama"`) without external crates.
#[derive(Debug, Clone)]
pub struct GgufTokenizer {
    pub kind: GgufVocabKind,
    pub model_name: String,
    pub pre_tokenizer: String,
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub bos_id: Option<usize>,
    pub eos_id: Option<usize>,
    pub unk_id: usize,
    pub pad_id: usize,
    pub add_bos: bool,
    pub add_eos: bool,
    pub add_space_prefix: bool,
    token_to_id: HashMap<String, usize>,
    is_special: Vec<bool>,
    special_by_first_byte: HashMap<u8, Vec<(String, usize)>>,
    // GPT-2 byte-level BPE tables: (left_id, right_id) -> (rank, merged_id)
    pair_ranks: HashMap<(usize, usize), (usize, usize)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    byte_fallback_ids: [Option<usize>; 256],
}

impl GgufTokenizer {
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_metadata(
        model_name: String,
        pre_tokenizer: String,
        tokens: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<i32>,
        merges: Vec<String>,
        bos_id: Option<usize>,
        eos_id: Option<usize>,
        unk_id: Option<usize>,
        pad_id: Option<usize>,
        add_bos: Option<bool>,
        add_eos: Option<bool>,
        add_space_prefix: Option<bool>,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("GGUF metadata missing tokenizer.ggml.tokens".to_string());
        }
        let vocab_len = tokens.len();
        let kind = match model_name.as_str() {
            "gpt2" | "bpe" | "qwen2" => GgufVocabKind::Gpt2ByteBpe,
            "llama" | "spm" => GgufVocabKind::SentencePiece,
            _ => {
                if !merges.is_empty() {
                    GgufVocabKind::Gpt2ByteBpe
                } else {
                    GgufVocabKind::SentencePiece
                }
            }
        };

        let mut token_to_id = HashMap::with_capacity(vocab_len);
        for (idx, tok) in tokens.iter().enumerate() {
            token_to_id.entry(tok.clone()).or_insert(idx);
        }

        let mut is_special = vec![false; vocab_len];
        let mut special_tokens: Vec<(String, usize)> = Vec::new();
        let has_types = token_types.len() == vocab_len;
        for (idx, tok) in tokens.iter().enumerate() {
            let mark_special = if has_types {
                matches!(token_types[idx], 3 | 4)
            } else {
                is_bracketed_special(tok)
            };
            let is_bos_eos = bos_id == Some(idx) || eos_id == Some(idx);
            if (mark_special || is_bos_eos) && !tok.is_empty() {
                is_special[idx] = true;
                special_tokens.push((tok.clone(), idx));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        let mut special_by_first_byte: HashMap<u8, Vec<(String, usize)>> = HashMap::new();
        for (tok, idx) in special_tokens {
            if let Some(&first) = tok.as_bytes().first() {
                special_by_first_byte
                    .entry(first)
                    .or_default()
                    .push((tok, idx));
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let mut pair_ranks = HashMap::new();
        if kind == GgufVocabKind::Gpt2ByteBpe {
            pair_ranks.reserve(merges.len());
            for (rank, line) in merges.iter().enumerate() {
                let Some((left, right)) = line.split_once(' ') else {
                    continue;
                };
                if let (Some(&lid), Some(&rid)) = (token_to_id.get(left), token_to_id.get(right)) {
                    let mut merged = String::with_capacity(left.len() + right.len());
                    merged.push_str(left);
                    merged.push_str(right);
                    if let Some(&mid) = token_to_id.get(&merged) {
                        pair_ranks.entry((lid, rid)).or_insert((rank, mid));
                    }
                }
            }
        }

        let mut byte_fallback_ids = [None; 256];
        for (b, slot) in byte_fallback_ids.iter_mut().enumerate() {
            let key = format!("<0x{b:02X}>");
            if let Some(&id) = token_to_id.get(&key) {
                *slot = Some(id);
            }
        }

        let resolved_unk = unk_id
            .filter(|&id| id < vocab_len)
            .or_else(|| token_to_id.get("<unk>").copied())
            .or(eos_id)
            .unwrap_or(0);
        let resolved_pad = pad_id
            .filter(|&id| id < vocab_len)
            .or(eos_id)
            .unwrap_or(resolved_unk);
        let default_add_bos = matches!(kind, GgufVocabKind::SentencePiece);
        let default_space_prefix = matches!(kind, GgufVocabKind::SentencePiece);

        Ok(Self {
            kind,
            model_name,
            pre_tokenizer,
            tokens,
            scores,
            token_types,
            bos_id: bos_id.filter(|&id| id < vocab_len),
            eos_id: eos_id.filter(|&id| id < vocab_len),
            unk_id: resolved_unk,
            pad_id: resolved_pad,
            add_bos: add_bos.unwrap_or(default_add_bos),
            add_eos: add_eos.unwrap_or(false),
            add_space_prefix: add_space_prefix.unwrap_or(default_space_prefix),
            token_to_id,
            is_special,
            special_by_first_byte,
            pair_ranks,
            byte_to_char,
            char_to_byte,
            byte_fallback_ids,
        })
    }

    pub fn token_id(&self, token: &str) -> Option<usize> {
        self.token_to_id.get(token).copied()
    }

    pub fn is_special_token(&self, id: usize) -> bool {
        self.is_special.get(id).copied().unwrap_or(false)
    }

    /// Encode `text` while honoring special tokens, optionally prepending BOS / appending EOS.
    pub fn encode_with_options(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<usize> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        let segments = self.split_special_segments(text);
        let mut at_start = true;
        for seg in segments {
            match seg {
                TextSegment::Special(id) => {
                    out.push(id);
                    at_start = false;
                }
                TextSegment::Plain(slice) => {
                    if slice.is_empty() {
                        continue;
                    }
                    match self.kind {
                        GgufVocabKind::Gpt2ByteBpe => self.encode_gpt2_plain(slice, &mut out),
                        GgufVocabKind::SentencePiece => self.encode_spm_plain(
                            slice,
                            at_start && self.add_space_prefix,
                            &mut out,
                        ),
                    }
                    at_start = false;
                }
            }
        }
        if add_eos {
            if let Some(eos) = self.eos_id {
                out.push(eos);
            }
        }
        out
    }

    /// Decode token IDs into UTF-8 text; skips special/control tokens when `skip_special` is true.
    pub fn decode_with_options(&self, ids: &[usize], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let Some(tok) = self.tokens.get(id) else {
                continue;
            };
            if self.is_special_token(id) {
                if !skip_special {
                    bytes.extend_from_slice(tok.as_bytes());
                }
                continue;
            }
            match self.kind {
                GgufVocabKind::Gpt2ByteBpe => {
                    for ch in tok.chars() {
                        if let Some(&b) = self.char_to_byte.get(&ch) {
                            bytes.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
                GgufVocabKind::SentencePiece => {
                    let is_byte_tok = self.token_types.get(id).copied() == Some(6)
                        || (tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>'));
                    if is_byte_tok {
                        if let Some(b) = parse_hex_byte_token(tok) {
                            bytes.push(b);
                            continue;
                        }
                    }
                    for ch in tok.chars() {
                        if ch == '\u{2581}' {
                            bytes.push(b' ');
                        } else {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn split_special_segments<'a>(&self, text: &'a str) -> Vec<TextSegment<'a>> {
        if self.special_by_first_byte.is_empty() {
            return vec![TextSegment::Plain(text)];
        }
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut pos = 0usize;
        let mut plain_start = 0usize;

        while pos < bytes.len() {
            let mut matched = None;
            if let Some(candidates) = self.special_by_first_byte.get(&bytes[pos]) {
                let rest = &text[pos..];
                for (tok, id) in candidates {
                    if rest.starts_with(tok) {
                        matched = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((len, id)) = matched {
                if pos > plain_start {
                    out.push(TextSegment::Plain(&text[plain_start..pos]));
                }
                out.push(TextSegment::Special(id));
                pos += len;
                plain_start = pos;
            } else {
                let ch_len = text[pos..].chars().next().map_or(1, char::len_utf8);
                pos += ch_len;
            }
        }
        if plain_start < text.len() {
            out.push(TextSegment::Plain(&text[plain_start..]));
        }
        out
    }

    fn encode_gpt2_plain(&self, text: &str, out: &mut Vec<usize>) {
        let single_digit_mode = self.pre_tokenizer.contains("qwen");
        for chunk in pre_tokenize_gpt2(text, single_digit_mode) {
            let mut ids = Vec::with_capacity(chunk.len());
            for &b in chunk.as_bytes() {
                let mut key_buf = [0u8; 4];
                let key = self.byte_to_char[b as usize].encode_utf8(&mut key_buf);
                if let Some(&id) = self.token_to_id.get(key) {
                    ids.push(id);
                } else {
                    ids.push(self.unk_id);
                }
            }
            if ids.len() >= 2 && !self.pair_ranks.is_empty() {
                apply_ranked_bpe_merges(&mut ids, &self.pair_ranks);
            }
            out.extend_from_slice(&ids);
        }
    }

    fn encode_spm_plain(&self, text: &str, prepend_space: bool, out: &mut Vec<usize>) {
        let mut norm = String::with_capacity(text.len() + 4);
        if prepend_space && !text.starts_with(' ') && !text.starts_with('\n') {
            norm.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(ch);
            }
        }

        let mut sym: Vec<usize> = Vec::with_capacity(norm.len());
        let mut char_buf = [0u8; 4];
        for ch in norm.chars() {
            let s = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(s) {
                sym.push(id);
            } else {
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_fallback_ids[b as usize] {
                        sym.push(bid);
                    } else {
                        sym.push(self.unk_id);
                    }
                }
            }
        }

        if sym.len() >= 2 {
            let mut merged = String::new();
            loop {
                let mut best: Option<(f32, usize, usize)> = None;
                for i in 0..sym.len() - 1 {
                    let left = &self.tokens[sym[i]];
                    let right = &self.tokens[sym[i + 1]];
                    merged.clear();
                    merged.push_str(left);
                    merged.push_str(right);
                    if let Some(&mid) = self.token_to_id.get(&merged) {
                        let score = self.scores.get(mid).copied().unwrap_or(0.0);
                        let better = match best {
                            None => true,
                            Some((best_score, _, _)) => score > best_score,
                        };
                        if better {
                            best = Some((score, i, mid));
                        }
                    }
                }
                let Some((_, pos, mid)) = best else {
                    break;
                };
                sym[pos] = mid;
                sym.remove(pos + 1);
                if sym.len() < 2 {
                    break;
                }
            }
        }
        out.extend_from_slice(&sym);
    }
}

impl Tokenizer for GgufTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        self.encode_with_options(text, self.add_bos, self.add_eos)
    }

    fn decode(&self, ids: &[usize]) -> String {
        self.decode_with_options(ids, true)
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    fn pad_id(&self) -> usize {
        self.pad_id
    }

    fn unk_id(&self) -> usize {
        self.unk_id
    }
}

enum TextSegment<'a> {
    Plain(&'a str),
    Special(usize),
}

fn is_bracketed_special(tok: &str) -> bool {
    (tok.starts_with("<|") && tok.ends_with("|>"))
        || (tok.starts_with("<｜") && tok.ends_with("｜>"))
        || matches!(
            tok,
            "<s>" | "</s>" | "<unk>" | "<pad>" | "[INST]" | "[/INST]"
        )
}

fn parse_hex_byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    let mut next_extra = 256u32;

    for b in 0u16..=255u16 {
        let is_direct = matches!(b, 33..=126 | 161..=172 | 174..=255);
        let code = if is_direct {
            b as u32
        } else {
            let c = next_extra;
            next_extra += 1;
            c
        };
        let ch = char::from_u32(code).expect("valid GPT-2 unicode scalar");
        b2c[b as usize] = ch;
        c2b.insert(ch, b as u8);
    }
    (b2c, c2b)
}

fn apply_ranked_bpe_merges(
    ids: &mut Vec<usize>,
    pair_ranks: &HashMap<(usize, usize), (usize, usize)>,
) {
    loop {
        let mut best: Option<(usize, usize, usize)> = None; // (rank, pair_idx, merged_id)
        for i in 0..ids.len().saturating_sub(1) {
            if let Some(&(rank, mid)) = pair_ranks.get(&(ids[i], ids[i + 1])) {
                let better = match best {
                    None => true,
                    Some((best_rank, _, _)) => rank < best_rank,
                };
                if better {
                    best = Some((rank, i, mid));
                }
            }
        }
        let Some((best_rank, _, _)) = best else {
            break;
        };
        let mut i = 0usize;
        let mut write = 0usize;
        while i < ids.len() {
            if i + 1 < ids.len() {
                if let Some(&(rank, mid)) = pair_ranks.get(&(ids[i], ids[i + 1])) {
                    if rank == best_rank {
                        ids[write] = mid;
                        write += 1;
                        i += 2;
                        continue;
                    }
                }
            }
            ids[write] = ids[i];
            write += 1;
            i += 1;
        }
        ids.truncate(write);
        if ids.len() < 2 {
            break;
        }
    }
}

/// Regex-free GPT-2 / Llama-3 / Qwen2 style lossless pre-tokenizer.
fn pre_tokenize_gpt2(text: &str, single_digit_mode: bool) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let max_digits = if single_digit_mode { 1 } else { 3 };

    while i < bytes.len() {
        // English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if bytes[i] == b'\'' {
            if let Some(clen) = match_ascii_contraction(&text[i..]) {
                chunks.push(&text[i..i + clen]);
                i += clen;
                continue;
            }
        }

        let ch = text[i..].chars().next().expect("valid utf8 boundary");
        let ch_len = ch.len_utf8();

        // Newlines (with optional trailing consecutive newlines)
        if ch == '\r' || ch == '\n' {
            let start = i;
            i += ch_len;
            while i < bytes.len() && matches!(bytes[i], b'\r' | b'\n') {
                i += 1;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Single space prefix attached to a letter or punctuation run
        if ch == ' ' && i + 1 < bytes.len() {
            let next_ch = text[i + 1..].chars().next().expect("valid utf8 boundary");
            if next_ch.is_alphabetic() {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    let c = text[i..].chars().next().expect("valid utf8 boundary");
                    if !c.is_alphabetic() {
                        break;
                    }
                    i += c.len_utf8();
                }
                chunks.push(&text[start..i]);
                continue;
            }
            if !next_ch.is_whitespace() && !next_ch.is_alphanumeric() {
                let start = i;
                i += 1;
                while i < bytes.len() {
                    let c = text[i..].chars().next().expect("valid utf8 boundary");
                    if c.is_whitespace() || c.is_alphanumeric() {
                        break;
                    }
                    i += c.len_utf8();
                }
                while i < bytes.len() && matches!(bytes[i], b'\r' | b'\n') {
                    i += 1;
                }
                chunks.push(&text[start..i]);
                continue;
            }
        }

        // Bare alphabetic word
        if ch.is_alphabetic() {
            let start = i;
            i += ch_len;
            while i < bytes.len() {
                let c = text[i..].chars().next().expect("valid utf8 boundary");
                if !c.is_alphabetic() {
                    break;
                }
                i += c.len_utf8();
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Numeric digits (1 digit for Qwen2, up to 3 for GPT-2 / Llama-3)
        if ch.is_numeric() {
            let start = i;
            i += ch_len;
            let mut count = 1usize;
            while i < bytes.len() && count < max_digits {
                let c = text[i..].chars().next().expect("valid utf8 boundary");
                if !c.is_numeric() {
                    break;
                }
                i += c.len_utf8();
                count += 1;
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Whitespace run
        if ch.is_whitespace() {
            let start = i;
            i += ch_len;
            while i < bytes.len() {
                let c = text[i..].chars().next().expect("valid utf8 boundary");
                if !c.is_whitespace() || c == '\r' || c == '\n' {
                    break;
                }
                // Stop one space before a non-whitespace token so `' word` attaches its leading space
                if c == ' ' && i + 1 < bytes.len() {
                    let after = text[i + 1..].chars().next().expect("valid utf8 boundary");
                    if !after.is_whitespace() && !after.is_numeric() {
                        break;
                    }
                }
                i += c.len_utf8();
            }
            // Attach trailing \r\n if pure whitespace ended at newline
            if bytes[start..i].iter().all(|&b| b == b' ' || b == b'\t') {
                while i < bytes.len() && matches!(bytes[i], b'\r' | b'\n') {
                    i += 1;
                }
            }
            chunks.push(&text[start..i]);
            continue;
        }

        // Punctuation / symbols
        let start = i;
        i += ch_len;
        while i < bytes.len() {
            let c = text[i..].chars().next().expect("valid utf8 boundary");
            if c.is_whitespace() || c.is_alphanumeric() {
                break;
            }
            if c == '\'' && match_ascii_contraction(&text[i..]).is_some() {
                break;
            }
            i += c.len_utf8();
        }
        while i < bytes.len() && matches!(bytes[i], b'\r' | b'\n') {
            i += 1;
        }
        chunks.push(&text[start..i]);
    }
    chunks
}

fn match_ascii_contraction(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() >= 3 {
        let two = [b[1].to_ascii_lowercase(), b[2].to_ascii_lowercase()];
        if matches!(&two, b"re" | b"ve" | b"ll") {
            return Some(3);
        }
    }
    if b.len() >= 2 && matches!(b[1].to_ascii_lowercase(), b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    None
}
