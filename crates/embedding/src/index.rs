use crate::model::EmbeddingModel;
use allstats_tensor::TensorError;
use allstats_tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct IndexedDocument {
    pub id: String,
    pub topic: String,
    pub text: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub id: String,
    pub topic: String,
    pub text: String,
    pub score: f32,
}

/// In-memory cosine-similarity vector index.
#[derive(Debug, Default, Clone)]
pub struct SemanticIndex {
    docs: Vec<IndexedDocument>,
}

impl SemanticIndex {
    pub fn new() -> Self {
        Self { docs: Vec::new() }
    }

    pub fn add_document(&mut self, id: String, topic: String, text: String, vector: Vec<f32>) {
        self.docs.push(IndexedDocument {
            id,
            topic,
            text,
            vector,
        });
    }

    pub fn index_corpus(
        &mut self,
        items: &[(&str, &str, &str)],
        model: &EmbeddingModel,
        tokenizer: &dyn Tokenizer,
    ) -> Result<(), TensorError> {
        self.docs.clear();
        for &(id, topic, text) in items {
            let vec = model.encode_text(text, tokenizer)?;
            self.add_document(id.to_string(), topic.to_string(), text.to_string(), vec);
        }
        Ok(())
    }

    pub fn search(&self, query_vec: &[f32], top_k: usize) -> Vec<SearchHit> {
        let mut hits: Vec<SearchHit> = self
            .docs
            .iter()
            .map(|d| SearchHit {
                id: d.id.clone(),
                topic: d.topic.clone(),
                text: d.text.clone(),
                score: cosine_dot(query_vec, &d.vector),
            })
            .collect();
        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(top_k);
        hits
    }
}

fn cosine_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}
