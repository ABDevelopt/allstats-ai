use crate::schema::OntologyRecord;

/// Stage 4 filtering configuration.
#[derive(Debug, Clone)]
pub struct FilterConfig {
    pub min_chars: usize,
    pub max_chars: usize,
    pub min_alpha_ratio: f32,
    pub allow_unverified_license: bool,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            min_chars: 25,
            max_chars: 16_000,
            min_alpha_ratio: 0.45,
            allow_unverified_license: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterRejection {
    TooShort,
    TooLong,
    LowAlphaRatio,
    SpamRepetition,
    WrongLanguage,
    SensitivePii(&'static str),
    DisallowedLicense,
}

const ALLOWED_LICENSES: &[&str] = &[
    "bps_public_metadata",
    "bps_open_data",
    "cc_by_sa_4_0",
    "cc_by_4_0",
    "public_domain",
    "mit",
    "apache_2_0",
    "open_government",
];

/// Runs Stage 4 quality, language, PII/credential, and license checks.
pub fn filter_record(
    record: &OntologyRecord,
    config: &FilterConfig,
) -> Result<(), FilterRejection> {
    if !config.allow_unverified_license {
        let lic = record.license_status.to_lowercase();
        if !ALLOWED_LICENSES.contains(&lic.as_str()) {
            return Err(FilterRejection::DisallowedLicense);
        }
    }

    if let Some(pii_kind) = detect_pii(&record.text) {
        return Err(FilterRejection::SensitivePii(pii_kind));
    }

    let char_count = record.text.chars().count();
    if char_count < config.min_chars {
        return Err(FilterRejection::TooShort);
    }
    if char_count > config.max_chars {
        return Err(FilterRejection::TooLong);
    }

    let alpha_count = record.text.chars().filter(|c| c.is_alphabetic()).count();
    let ratio = (alpha_count as f32) / (char_count as f32);
    if ratio < config.min_alpha_ratio {
        return Err(FilterRejection::LowAlphaRatio);
    }

    if is_spam_repetition(&record.text) {
        return Err(FilterRejection::SpamRepetition);
    }

    let lang = record.language.to_lowercase();
    if lang != "id" && lang != "en" {
        return Err(FilterRejection::WrongLanguage);
    }

    Ok(())
}

/// Scans text for PII or credentials: 16-digit NIK, email, Indonesian mobile phone,
/// credential tokens/keys, and high-precision GPS coordinates.
pub fn detect_pii(text: &str) -> Option<&'static str> {
    // 1. Secret / credential markers
    const SECRET_MARKERS: &[&str] = &[
        "Bearer ",
        "api_key=",
        "API_KEY=",
        "password=",
        "PASSWORD=",
        "-----BEGIN PRIVATE KEY-----",
        "ghp_",
        "AKIA",
    ];
    for marker in SECRET_MARKERS {
        if text.contains(marker) {
            return Some("credential");
        }
    }

    // 2. Exact 16-digit NIK bounded by non-digits
    if has_exact_digit_run(text, 16) {
        return Some("nik_16_digit");
    }

    // 3. Email address heuristic (<local>@<domain>.<tld>)
    for tok in text.split_whitespace() {
        let clean_tok = tok.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '@' && c != '.' && c != '-' && c != '_'
        });
        if let Some((local, domain)) = clean_tok.split_once('@') {
            if !local.is_empty()
                && !domain.is_empty()
                && !domain.contains('@')
                && domain.contains('.')
                && !domain.starts_with('.')
                && !domain.ends_with('.')
            {
                return Some("email");
            }
        }
    }

    // 4. Indonesian mobile phone (+628... or 08... with 10-13 digits)
    if has_id_mobile_number(text) {
        return Some("phone_mobile");
    }

    // 5. High-precision GPS coordinates (5+ decimal digits separated by comma)
    if has_gps_coords(text) {
        return Some("gps_coords");
    }

    None
}

fn has_exact_digit_run(text: &str, target_len: usize) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i - start == target_len {
                let prev_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
                let next_ok = i == bytes.len() || !bytes[i].is_ascii_alphanumeric();
                if prev_ok && next_ok {
                    return true;
                }
            }
        } else {
            i += 1;
        }
    }
    false
}

fn has_id_mobile_number(text: &str) -> bool {
    for raw_tok in text.split_whitespace() {
        let cleaned: String = raw_tok
            .chars()
            .filter(|c| c.is_ascii_digit() || *c == '+')
            .collect();
        if let Some(rest) = cleaned.strip_prefix("+628") {
            let digits = 2 + rest.len(); // "628..." -> check total local/intl length
            if (10..=14).contains(&digits) && rest.chars().all(|c| c.is_ascii_digit()) {
                return true;
            }
        } else if let Some(rest) = cleaned.strip_prefix("08") {
            let digits = 2 + rest.len();
            if (10..=13).contains(&digits) && rest.chars().all(|c| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

fn has_gps_coords(text: &str) -> bool {
    // Look for pattern: <signed 1-2 digits>.<5+ digits> followed closely by ',' and <signed 1-3 digits>.<5+ digits>
    let bytes = text.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b',' && idx > 7 && idx + 7 < bytes.len() {
            let left_end = idx;
            let mut l = left_end;
            while l > 0
                && (bytes[l - 1].is_ascii_digit() || bytes[l - 1] == b'.' || bytes[l - 1] == b'-')
            {
                l -= 1;
            }
            let left = std::str::from_utf8(&bytes[l..left_end]).unwrap_or("");

            let mut r = idx + 1;
            while r < bytes.len() && bytes[r] == b' ' {
                r += 1;
            }
            let right_start = r;
            while r < bytes.len()
                && (bytes[r].is_ascii_digit() || bytes[r] == b'.' || bytes[r] == b'-')
            {
                r += 1;
            }
            let right = std::str::from_utf8(&bytes[right_start..r]).unwrap_or("");

            if is_high_prec_coord(left, 2) && is_high_prec_coord(right, 3) {
                return true;
            }
        }
    }
    false
}

fn is_high_prec_coord(s: &str, max_int_digits: usize) -> bool {
    let s = s.strip_prefix('-').unwrap_or(s);
    let Some((int_part, frac_part)) = s.split_once('.') else {
        return false;
    };
    !int_part.is_empty()
        && int_part.len() <= max_int_digits
        && int_part.chars().all(|c| c.is_ascii_digit())
        && frac_part.len() >= 5
        && frac_part.chars().all(|c| c.is_ascii_digit())
}

fn is_spam_repetition(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 12 {
        return false;
    }
    let mut uniq = std::collections::HashSet::with_capacity(words.len());
    for w in &words {
        uniq.insert(*w);
    }
    let unique_ratio = (uniq.len() as f32) / (words.len() as f32);
    unique_ratio < 0.15
}
