//! Phase VIII Pure Rust Production Inference API Server.
//!
//! Usage:
//!   cargo run --release -j 1 --example allstats_server -- --self-test
//!   cargo run --release -j 1 --example allstats_server -- --bind 127.0.0.1:8080

use allstats_ai::datasets::{load_jsonl, sha256_file, OntologyRecord};
use allstats_ai::embedding::Bm25Index;
use allstats_ai::inference::{
    serve_listener, InferenceService, ModelEntry, ModelRegistry, ServerConfig,
};
use allstats_ai::tensor::JsonValue;
use allstats_ai::tokenizer::BpeTokenizer;
use allstats_ai::transformer::{TransformerDecoder, TransformerEncoder};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

fn load_split(path: &str, out: &mut Vec<OntologyRecord>) {
    if Path::new(path).exists() {
        if let Ok(recs) = load_jsonl(path) {
            out.extend(recs);
        }
    }
}

fn first_existing<'a>(candidates: &[&'a str]) -> Option<&'a str> {
    candidates.iter().copied().find(|p| Path::new(p).exists())
}

fn build_service(config: ServerConfig) -> Result<InferenceService, String> {
    let mut all_records = Vec::new();
    load_split("data/processed/allstats_v0.1/train.jsonl", &mut all_records);
    load_split(
        "data/processed/allstats_v0.1/validation.jsonl",
        &mut all_records,
    );
    load_split("data/processed/allstats_v0.1/test.jsonl", &mut all_records);

    if all_records.is_empty() {
        return Err("Corpus data/processed/allstats_v0.1/*.jsonl tidak ditemukan.".to_string());
    }

    let bm25 = Bm25Index::build(all_records);
    let mut registry = ModelRegistry::new();

    let tokenizer = if Path::new("checkpoints/bpe_v0.1.json").exists() {
        let tok = BpeTokenizer::load_from_file("checkpoints/bpe_v0.1.json")?;
        let sha = sha256_file("checkpoints/bpe_v0.1.json")?;
        registry.register(ModelEntry {
            id: "allstats-bpe".to_string(),
            version: "0.1.0".to_string(),
            kind: "tokenizer".to_string(),
            checkpoint_path: "checkpoints/bpe_v0.1.json".to_string(),
            sha256: sha,
            active: true,
            metadata: JsonValue::Null,
        });
        Some(tok)
    } else {
        None
    };

    let encoder = if let Some(path) = first_existing(&[
        "checkpoints/allstats_embed_micro.json",
        "checkpoints/encoder_mlm.json",
    ]) {
        let (enc, _) = TransformerEncoder::load_checkpoint(path)?;
        let sha = sha256_file(path)?;
        registry.register(ModelEntry {
            id: "allstats-embed".to_string(),
            version: "0.1.0".to_string(),
            kind: "encoder".to_string(),
            checkpoint_path: path.to_string(),
            sha256: sha,
            active: true,
            metadata: JsonValue::Null,
        });
        Some(enc)
    } else {
        None
    };

    let decoder = if let Some(path) = first_existing(&[
        "checkpoints/mini_gpt_dpo.json",
        "checkpoints/mini_gpt_sft.json",
        "checkpoints/mini_gpt.json",
    ]) {
        let (dec, _) = TransformerDecoder::load_checkpoint(path)?;
        let sha = sha256_file(path)?;
        registry.register(ModelEntry {
            id: "allstats-mini-gpt".to_string(),
            version: "0.1.0".to_string(),
            kind: "decoder".to_string(),
            checkpoint_path: path.to_string(),
            sha256: sha,
            active: true,
            metadata: JsonValue::Null,
        });
        Some(dec)
    } else {
        None
    };

    Ok(InferenceService::new(
        bm25, encoder, decoder, tokenizer, registry, config,
    ))
}

fn send_raw_http(addr: &str, req: &str) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    stream.flush().map_err(|e| format!("flush: {e}"))?;
    let mut resp = String::new();
    stream
        .read_to_string(&mut resp)
        .map_err(|e| format!("read: {e}"))?;
    let status_line = resp.lines().next().unwrap_or("");
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body = resp.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    Ok((code, body))
}

fn run_self_test() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Allstats AI Production HTTP Server Self-Test ===");
    let t0 = Instant::now();
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?.to_string();
    let shutdown = Arc::new(AtomicBool::new(false));
    let shut_clone = Arc::clone(&shutdown);

    let handle = std::thread::spawn(move || {
        let cfg = ServerConfig {
            bind_addr: "127.0.0.1:0".to_string(),
            api_key: Some("allstats-selftest-key".to_string()),
            rate_limit_per_min: 100,
            max_body_bytes: 1024 * 1024,
        };
        let svc = build_service(cfg).expect("build InferenceService");
        serve_listener(&svc, listener, shut_clone).expect("serve_listener");
    });

    let get_open = |path: &str| -> Result<(u16, String), String> {
        let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        send_raw_http(&addr, &req)
    };
    let post_auth = |path: &str, json_body: &str| -> Result<(u16, String), String> {
        let req = format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer allstats-selftest-key\r\nContent-Length: {}\r\n\r\n{}",
            json_body.len(),
            json_body
        );
        send_raw_http(&addr, &req)
    };

    let (c_health, b_health) = get_open("/health")?;
    assert_eq!(c_health, 200, "/health failed: {b_health}");
    assert!(b_health.contains("\"status\": \"ok\""));
    println!("[PASS] GET  /health -> {c_health}");

    let (c_models, b_models) = get_open("/models")?;
    assert_eq!(c_models, 200, "/models failed: {b_models}");
    println!("[PASS] GET  /models -> {c_models}");

    let (c_emb, b_emb) = post_auth("/v1/embeddings", r#"{"input":["tingkat pengangguran"]}"#)?;
    assert_eq!(c_emb, 200, "/v1/embeddings failed: {b_emb}");
    println!("[PASS] POST /v1/embeddings -> {c_emb}");

    let (c_rerank, b_rerank) = post_auth(
        "/v1/rerank",
        r#"{"query":"TPT","documents":["Tingkat Pengangguran Terbuka","Produksi padi tahunan"]}"#,
    )?;
    assert_eq!(c_rerank, 200, "/v1/rerank failed: {b_rerank}");
    println!("[PASS] POST /v1/rerank -> {c_rerank}");

    let (c_greet, b_greet) = post_auth(
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"halo, siapa nama kamu?"}]}"#,
    )?;
    assert_eq!(
        c_greet, 200,
        "/v1/chat/completions greeting failed: {b_greet}"
    );
    assert!(b_greet.contains("Allstats AI"));
    println!("[PASS] POST /v1/chat/completions (greeting) -> {c_greet}");

    let (c_chat, b_chat) = post_auth(
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"apa definisi TPT?"}]}"#,
    )?;
    assert_eq!(c_chat, 200, "/v1/chat/completions TPT failed: {b_chat}");
    println!("[PASS] POST /v1/chat/completions (StatQA) -> {c_chat}");

    let (c_comp, b_comp) = post_auth("/v1/completions", r#"{"prompt":"Tingkat ","max_tokens":8}"#)?;
    assert_eq!(c_comp, 200, "/v1/completions failed: {b_comp}");
    println!("[PASS] POST /v1/completions -> {c_comp}");

    let (c_search, b_search) = post_auth("/v1/statistics/search", r#"{"query":"TPT","top_k":3}"#)?;
    assert_eq!(c_search, 200, "/v1/statistics/search failed: {b_search}");
    println!("[PASS] POST /v1/statistics/search -> {c_search}");

    let (c_analyze, b_analyze) = post_auth(
        "/v1/statistics/analyze",
        r#"{"operation":"calculate_growth","previous":100,"current":120}"#,
    )?;
    assert_eq!(c_analyze, 200, "/v1/statistics/analyze failed: {b_analyze}");
    assert!(b_analyze.contains("20.0"));
    println!("[PASS] POST /v1/statistics/analyze -> {c_analyze}");

    let (c_report, b_report) = post_auth("/v1/statistics/report", r#"{"topic":"pengangguran"}"#)?;
    assert_eq!(c_report, 200, "/v1/statistics/report failed: {b_report}");
    println!("[PASS] POST /v1/statistics/report -> {c_report}");

    let (c_metrics, b_metrics) = get_open("/metrics")?;
    assert_eq!(c_metrics, 200, "/metrics failed: {b_metrics}");
    assert!(b_metrics.contains("allstats_http_requests_total"));
    println!("[PASS] GET  /metrics -> {c_metrics}");

    shutdown.store(true, Ordering::Relaxed);
    let _ = handle.join();

    println!(
        "Self-test passed all 11 HTTP checks cleanly in {:.1} ms.",
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "--self-test") {
        return run_self_test();
    }

    let mut bind_addr = "127.0.0.1:8080".to_string();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--bind" && i + 1 < args.len() {
            bind_addr = args[i + 1].clone();
            i += 2;
        } else {
            i += 1;
        }
    }

    let api_key = std::env::var("ALLSTATS_API_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let cfg = ServerConfig {
        bind_addr: bind_addr.clone(),
        api_key,
        rate_limit_per_min: 120,
        max_body_bytes: 1024 * 1024,
    };

    let svc = build_service(cfg)?;
    let listener = TcpListener::bind(&bind_addr)?;
    let shutdown = Arc::new(AtomicBool::new(false));
    println!(
        "Allstats AI Inference Server listening on http://{bind_addr} (docs={}, routes: /health, /models, /metrics, /v1/*)",
        svc.bm25.len()
    );
    serve_listener(&svc, listener, shutdown)?;
    Ok(())
}
