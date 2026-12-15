use allstats_tensor::JsonValue;
use std::fs;
use std::path::Path;

/// Source acquisition manifest matching Roadmap Stage 1 requirements.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceManifest {
    pub source_id: String,
    pub source_name: String,
    pub source_kind: String,
    pub download_date: String,
    pub version: String,
    pub sha256: String,
    pub license_status: String,
    pub source_url: Option<String>,
    pub processing_status: String,
    pub record_count: usize,
}

impl SourceManifest {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("source_id", JsonValue::Str(self.source_id.clone())),
            ("source_name", JsonValue::Str(self.source_name.clone())),
            ("source_kind", JsonValue::Str(self.source_kind.clone())),
            ("download_date", JsonValue::Str(self.download_date.clone())),
            ("version", JsonValue::Str(self.version.clone())),
            ("sha256", JsonValue::Str(self.sha256.clone())),
            (
                "license_status",
                JsonValue::Str(self.license_status.clone()),
            ),
            ("source_url", opt_str_json(&self.source_url)),
            (
                "processing_status",
                JsonValue::Str(self.processing_status.clone()),
            ),
            ("record_count", JsonValue::Number(self.record_count as f64)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        Ok(Self {
            source_id: req_str(v, "source_id")?,
            source_name: req_str(v, "source_name")?,
            source_kind: req_str(v, "source_kind")?,
            download_date: req_str(v, "download_date")?,
            version: req_str(v, "version")?,
            sha256: req_str(v, "sha256")?,
            license_status: req_str(v, "license_status")?,
            source_url: opt_str(v, "source_url"),
            processing_status: req_str(v, "processing_status")?,
            record_count: v
                .get("record_count")
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| "SourceManifest missing record_count".to_string())?,
        })
    }

    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
        let parsed = JsonValue::parse(&raw)?;
        Self::from_json(&parsed)
    }

    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        fs::write(path.as_ref(), self.to_json().to_string_pretty())
            .map_err(|e| format!("failed to write {}: {e}", path.as_ref().display()))
    }
}

/// Raw acquired record before cleaning/filtering/dedup.
#[derive(Debug, Clone, PartialEq)]
pub struct RawRecord {
    pub document_id: String,
    pub family_id: String,
    pub text: String,
    pub language: String,
    pub topic: String,
    pub indicator: Option<String>,
    pub region_code: Option<String>,
    pub region_name: Option<String>,
    pub reference_period: Option<String>,
    pub unit: Option<String>,
    pub population: Option<String>,
    pub source: String,
    pub source_url: Option<String>,
    pub license_status: String,
    pub scheme: String,
    pub code: Option<String>,
}

impl RawRecord {
    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        Ok(Self {
            document_id: req_str(v, "document_id")?,
            family_id: opt_str(v, "family_id").unwrap_or_else(|| "unknown".to_string()),
            text: req_str(v, "text")?,
            language: opt_str(v, "language").unwrap_or_else(|| "id".to_string()),
            topic: opt_str(v, "topic").unwrap_or_else(|| "umum".to_string()),
            indicator: opt_str(v, "indicator"),
            region_code: opt_str(v, "region_code"),
            region_name: opt_str(v, "region_name"),
            reference_period: opt_str(v, "reference_period"),
            unit: opt_str(v, "unit"),
            population: opt_str(v, "population"),
            source: req_str(v, "source")?,
            source_url: opt_str(v, "source_url"),
            license_status: opt_str(v, "license_status")
                .unwrap_or_else(|| "unverified".to_string()),
            scheme: opt_str(v, "scheme").unwrap_or_else(|| "general".to_string()),
            code: opt_str(v, "code"),
        })
    }
}

/// Processed statistical ontology record matching Roadmap p. 7 schema.
#[derive(Debug, Clone, PartialEq)]
pub struct OntologyRecord {
    pub document_id: String,
    pub family_id: String,
    pub text: String,
    pub language: String,
    pub topic: String,
    pub indicator: Option<String>,
    pub region_code: Option<String>,
    pub region_name: Option<String>,
    pub reference_period: Option<String>,
    pub unit: Option<String>,
    pub population: Option<String>,
    pub source: String,
    pub source_url: Option<String>,
    pub license_status: String,
    pub scheme: String,
    pub code: Option<String>,
}

impl OntologyRecord {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("document_id", JsonValue::Str(self.document_id.clone())),
            ("family_id", JsonValue::Str(self.family_id.clone())),
            ("text", JsonValue::Str(self.text.clone())),
            ("language", JsonValue::Str(self.language.clone())),
            ("topic", JsonValue::Str(self.topic.clone())),
            ("indicator", opt_str_json(&self.indicator)),
            ("region_code", opt_str_json(&self.region_code)),
            ("region_name", opt_str_json(&self.region_name)),
            ("reference_period", opt_str_json(&self.reference_period)),
            ("unit", opt_str_json(&self.unit)),
            ("population", opt_str_json(&self.population)),
            ("source", JsonValue::Str(self.source.clone())),
            ("source_url", opt_str_json(&self.source_url)),
            (
                "license_status",
                JsonValue::Str(self.license_status.clone()),
            ),
            ("scheme", JsonValue::Str(self.scheme.clone())),
            ("code", opt_str_json(&self.code)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Result<Self, String> {
        let raw = RawRecord::from_json(v)?;
        Ok(Self {
            document_id: raw.document_id,
            family_id: raw.family_id,
            text: raw.text,
            language: raw.language,
            topic: raw.topic,
            indicator: raw.indicator,
            region_code: raw.region_code,
            region_name: raw.region_name,
            reference_period: raw.reference_period,
            unit: raw.unit,
            population: raw.population,
            source: raw.source,
            source_url: raw.source_url,
            license_status: raw.license_status,
            scheme: raw.scheme,
            code: raw.code,
        })
    }
}

fn req_str(v: &JsonValue, key: &str) -> Result<String, String> {
    v.get(key)
        .and_then(JsonValue::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing string field '{key}'"))
}

fn opt_str(v: &JsonValue, key: &str) -> Option<String> {
    v.get(key).and_then(|val| match val {
        JsonValue::Null => None,
        JsonValue::Str(s) if !s.trim().is_empty() => Some(s.clone()),
        _ => None,
    })
}

fn opt_str_json(opt: &Option<String>) -> JsonValue {
    match opt {
        Some(s) => JsonValue::Str(s.clone()),
        None => JsonValue::Null,
    }
}
