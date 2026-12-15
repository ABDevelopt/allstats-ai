/// Stage 3 text cleaning: strips HTML tags/entities, mojibake, control chars,
/// and common boilerplate header/footer lines, then normalizes whitespace.
pub fn clean_text(raw: &str) -> String {
    let no_html = strip_html_tags(raw);
    let decoded = decode_common_entities(&no_html);

    let mut kept_lines = Vec::new();
    for line in decoded.lines() {
        let cleaned_line: String = line
            .chars()
            .filter(|&c| c != '\u{FFFD}' && (!c.is_control() || c == '\t'))
            .map(|c| if c == '\t' { ' ' } else { c })
            .collect();
        let trimmed = collapse_spaces(&cleaned_line);
        if trimmed.is_empty() || is_boilerplate_line(&trimmed) {
            continue;
        }
        kept_lines.push(trimmed);
    }

    kept_lines.join(" ")
}

/// Normalizes text for collision-free exact hashing and MinHash shingling:
/// lowercase ASCII/Unicode alphanumerics separated by single spaces.
pub fn normalize_for_hash(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => {
                in_tag = true;
                out.push(' ');
            }
            '>' if in_tag => {
                in_tag = false;
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn decode_common_entities(input: &str) -> String {
    input
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&rsquo;", "'")
        .replace("&ldquo;", "\"")
        .replace("&rdquo;", "\"")
        .replace("&ndash;", "-")
        .replace("&mdash;", "—")
}

fn collapse_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_boilerplate_line(line: &str) -> bool {
    let low = line.to_lowercase();
    if low.starts_with("halaman ") && low.contains(" dari ") && line.len() < 40 {
        return true;
    }
    if low == "badan pusat statistik" || low == "www.bps.go.id" || low == "https://www.bps.go.id" {
        return true;
    }
    if low.starts_with("copyright ©") || low.starts_with("hak cipta ©") {
        return true;
    }
    false
}
