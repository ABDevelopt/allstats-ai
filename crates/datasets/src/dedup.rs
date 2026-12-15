use crate::clean::normalize_for_hash;
use crate::hash::{fnv1a_64, sha256_bytes};
use std::collections::{HashMap, HashSet};

const NUM_HASHES: usize = 64;
const NUM_BANDS: usize = 16;
const ROWS_PER_BAND: usize = 4; // 16 * 4 == 64
const SHINGLE_LEN: usize = 5;
const MIN_NEAR_DEDUP_CHARS: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedupOutcome {
    Unique,
    ExactDuplicate,
    NearDuplicate,
}

/// Exact SHA-256 + MinHash LSH (64 hashes, 16x4 bands) deduplicator.
pub struct Deduplicator {
    near_threshold: f32,
    exact_hashes: HashSet<[u8; 32]>,
    signatures: Vec<[u64; NUM_HASHES]>,
    bands: Vec<HashMap<u64, Vec<usize>>>,
    seeds: [u64; NUM_HASHES],
}

impl Deduplicator {
    pub fn new(near_threshold: f32) -> Self {
        let mut seeds = [0u64; NUM_HASHES];
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        for s in &mut seeds {
            x = splitmix64(x);
            *s = x;
        }
        let bands = (0..NUM_BANDS).map(|_| HashMap::new()).collect();
        Self {
            near_threshold,
            exact_hashes: HashSet::new(),
            signatures: Vec::new(),
            bands,
            seeds,
        }
    }

    pub fn check_and_insert(&mut self, text: &str) -> DedupOutcome {
        let norm = normalize_for_hash(text);
        let exact = sha256_bytes(norm.as_bytes());
        if !self.exact_hashes.insert(exact) {
            return DedupOutcome::ExactDuplicate;
        }

        if norm.chars().count() < MIN_NEAR_DEDUP_CHARS {
            return DedupOutcome::Unique;
        }

        let sig = self.compute_minhash(&norm);
        let mut checked_candidates: HashSet<usize> = HashSet::new();

        for (b_idx, band_map) in self.bands.iter().enumerate() {
            let band_key = band_hash(&sig[b_idx * ROWS_PER_BAND..(b_idx + 1) * ROWS_PER_BAND]);
            if let Some(cands) = band_map.get(&band_key) {
                for &cand_idx in cands {
                    if !checked_candidates.insert(cand_idx) {
                        continue;
                    }
                    let sim = jaccard_from_signatures(&sig, &self.signatures[cand_idx]);
                    if sim >= self.near_threshold {
                        return DedupOutcome::NearDuplicate;
                    }
                }
            }
        }

        let doc_idx = self.signatures.len();
        self.signatures.push(sig);
        for (b_idx, band_map) in self.bands.iter_mut().enumerate() {
            let band_key = band_hash(&sig[b_idx * ROWS_PER_BAND..(b_idx + 1) * ROWS_PER_BAND]);
            band_map.entry(band_key).or_default().push(doc_idx);
        }

        DedupOutcome::Unique
    }

    fn compute_minhash(&self, normalized: &str) -> [u64; NUM_HASHES] {
        let chars: Vec<char> = normalized.chars().collect();
        let mut sig = [u64::MAX; NUM_HASHES];
        let mut buf = [0u8; 24];

        for window in chars.windows(SHINGLE_LEN) {
            let mut len = 0usize;
            for &ch in window {
                let mut tmp = [0u8; 4];
                let enc = ch.encode_utf8(&mut tmp);
                let b = enc.as_bytes();
                if len + b.len() <= buf.len() {
                    buf[len..len + b.len()].copy_from_slice(b);
                    len += b.len();
                }
            }
            let base = fnv1a_64(&buf[..len]);
            for (i, &seed) in self.seeds.iter().enumerate() {
                let h = splitmix64(base ^ seed);
                if h < sig[i] {
                    sig[i] = h;
                }
            }
        }
        sig
    }
}

fn band_hash(slice: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &v in slice {
        h ^= v;
        h = splitmix64(h);
    }
    h
}

fn jaccard_from_signatures(a: &[u64; NUM_HASHES], b: &[u64; NUM_HASHES]) -> f32 {
    let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    (matches as f32) / (NUM_HASHES as f32)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
