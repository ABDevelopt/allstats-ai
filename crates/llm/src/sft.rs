use allstats_datasets::OntologyRecord;
use allstats_tokenizer::{BpeTokenizer, Tokenizer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub fn tag(&self) -> &'static str {
        match self {
            Self::System => "<|system|>",
            Self::User => "<|user|>",
            Self::Assistant => "<|assistant|>",
            Self::Tool => "<|tool|>",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

/// Formats multi-turn chat messages into the canonical Allstats AI chat template.
pub fn format_chat_messages(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for msg in messages {
        out.push_str(msg.role.tag());
        out.push('\n');
        out.push_str(msg.content.trim());
        out.push_str("\n<|end|>\n");
    }
    out
}

/// Encodes an SFT conversation into `(input_ids, target_ids)` of equal length (`<= max_seq_len`),
/// masking all non-assistant target positions with `tokenizer.pad_id()` (`ignore_index`).
pub fn encode_sft_example(
    messages: &[ChatMessage],
    tokenizer: &BpeTokenizer,
    max_seq_len: usize,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let pad_id = tokenizer.pad_id();
    let mut tokens: Vec<usize> = vec![tokenizer.bos_id()];
    let mut is_assistant: Vec<bool> = vec![false];

    for msg in messages {
        let header = format!("{}\n", msg.role.tag());
        let body = format!("{}\n<|end|>\n", msg.content.trim());

        let h_ids = tokenizer.encode(&header);
        tokens.extend_from_slice(&h_ids);
        is_assistant.extend(std::iter::repeat_n(false, h_ids.len()));

        let b_ids = tokenizer.encode(&body);
        let train_flag = msg.role == ChatRole::Assistant;
        tokens.extend_from_slice(&b_ids);
        is_assistant.extend(std::iter::repeat_n(train_flag, b_ids.len()));
    }

    if tokens.len() < 2 {
        return None;
    }

    // Truncate so `input_ids` and `target_ids` stay <= max_seq_len.
    let usable = tokens.len().min(max_seq_len + 1);
    tokens.truncate(usable);
    is_assistant.truncate(usable);

    let input_ids = tokens[..usable - 1].to_vec();
    let mut target_ids = Vec::with_capacity(usable - 1);
    let mut active_targets = 0usize;
    for t in 1..usable {
        if is_assistant[t] {
            target_ids.push(tokens[t]);
            active_targets += 1;
        } else {
            target_ids.push(pad_id);
        }
    }

    if active_targets == 0 {
        return None;
    }
    Some((input_ids, target_ids))
}

/// Builds clean Indonesian statistical SFT conversations from `OntologyRecord`s
/// covering definitions, classifications, deterministic tool calls, and abstention.
pub fn build_sft_examples(records: &[OntologyRecord], limit: usize) -> Vec<Vec<ChatMessage>> {
    let sys = ChatMessage::new(ChatRole::System, "Asisten statistik BPS.");
    let mut out = Vec::new();
    let stride = (records.len() / limit.max(1)).max(1);

    for rec in records.iter().step_by(stride).take(limit) {
        let label: String = rec
            .indicator
            .as_deref()
            .unwrap_or_else(|| rec.text.split('.').next().unwrap_or(&rec.text))
            .chars()
            .take(45)
            .collect();
        let q = if let Some(ref code) = rec.code {
            format!("Arti {label} ({code})?")
        } else {
            format!("Arti {label}?")
        };
        let preview: String = rec.text.chars().take(100).collect();
        let a = format!("[{}] {preview}", rec.document_id);
        out.push(vec![
            sys.clone(),
            ChatMessage::new(ChatRole::User, q),
            ChatMessage::new(ChatRole::Assistant, a),
        ]);
    }

    // Add explicit tool-calling & abstention examples (Roadmap p. 13)
    out.push(vec![
        sys.clone(),
        ChatMessage::new(ChatRole::User, "Pertumbuhan 100 ke 112?"),
        ChatMessage::new(ChatRole::Tool, r#"{"tool":"calculate_growth","pct":12.0}"#),
        ChatMessage::new(ChatRole::Assistant, "Perubahan +12, pertumbuhan 12,00%."),
    ]);

    out.push(vec![
        sys,
        ChatMessage::new(ChatRole::User, "Kemiskinan aktual 2030?"),
        ChatMessage::new(ChatRole::Assistant, "Data aktual 2030 belum tersedia."),
    ]);

    out
}
