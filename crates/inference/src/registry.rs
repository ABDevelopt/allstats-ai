use allstats_tensor::JsonValue;

#[derive(Debug, Clone, PartialEq)]
pub struct ModelEntry {
    pub id: String,
    pub version: String,
    pub kind: String,
    pub checkpoint_path: String,
    pub sha256: String,
    pub active: bool,
    pub metadata: JsonValue,
}

impl ModelEntry {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("id", JsonValue::Str(self.id.clone())),
            ("version", JsonValue::Str(self.version.clone())),
            ("kind", JsonValue::Str(self.kind.clone())),
            (
                "checkpoint_path",
                JsonValue::Str(self.checkpoint_path.clone()),
            ),
            ("sha256", JsonValue::Str(self.sha256.clone())),
            ("active", JsonValue::Bool(self.active)),
            ("metadata", self.metadata.clone()),
        ])
    }
}

/// Versioned model registry supporting atomic activation and rollback per model family `id`.
#[derive(Debug, Default, Clone)]
pub struct ModelRegistry {
    entries: Vec<ModelEntry>,
    active_history: Vec<(String, String)>, // stack of (id, version)
}

impl ModelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, mut entry: ModelEntry) {
        if entry.active {
            for e in &mut self.entries {
                if e.id == entry.id && e.active {
                    e.active = false;
                    self.active_history.push((e.id.clone(), e.version.clone()));
                }
            }
        }
        // Replace existing (id, version) if re-registered
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.id == entry.id && e.version == entry.version)
        {
            self.entries[pos] = entry;
        } else {
            if !self.entries.iter().any(|e| e.id == entry.id && e.active) {
                entry.active = true;
            }
            self.entries.push(entry);
        }
    }

    pub fn set_active(&mut self, id: &str, version: &str) -> Result<(), String> {
        let target_exists = self
            .entries
            .iter()
            .any(|e| e.id == id && e.version == version);
        if !target_exists {
            return Err(format!("model '{id}' version '{version}' not registered"));
        }
        for e in &mut self.entries {
            if e.id == id && e.active && e.version != version {
                self.active_history.push((e.id.clone(), e.version.clone()));
                e.active = false;
            }
        }
        for e in &mut self.entries {
            if e.id == id && e.version == version {
                e.active = true;
            }
        }
        Ok(())
    }

    /// Rolls back `id` to the most recently active previous version.
    pub fn rollback(&mut self, id: &str) -> Result<String, String> {
        let pos = self
            .active_history
            .iter()
            .rposition(|(eid, _)| eid == id)
            .ok_or_else(|| format!("no previous active version recorded for '{id}'"))?;
        let (_, prev_ver) = self.active_history.remove(pos);
        for e in &mut self.entries {
            if e.id == id {
                e.active = e.version == prev_ver;
            }
        }
        Ok(prev_ver)
    }

    pub fn get_active(&self, id: &str) -> Option<&ModelEntry> {
        self.entries.iter().find(|e| e.id == id && e.active)
    }

    pub fn list(&self) -> &[ModelEntry] {
        &self.entries
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![(
            "data",
            JsonValue::Array(self.entries.iter().map(ModelEntry::to_json).collect()),
        )])
    }
}
