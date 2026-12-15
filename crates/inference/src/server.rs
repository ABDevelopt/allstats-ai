use crate::kv_cache::CachedDecoder;
use crate::registry::ModelRegistry;
use allstats_autograd::no_grad;
use allstats_embedding::{
    encode_texts_with_encoder, rrf_fuse, Bm25Index, ContextReranker, DenseRetriever, MetadataFilter,
};
use allstats_llm::{StatisticalRagEngine, ToolCall, ToolRegistry};
use allstats_tensor::{JsonValue, SeededRng};
use allstats_tokenizer::BpeTokenizer;
use allstats_transformer::{TransformerDecoder, TransformerEncoder};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub api_key: Option<String>,
    pub rate_limit_per_min: usize,
    pub max_body_bytes: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8080".to_string(),
            api_key: None,
            rate_limit_per_min: 120,
            max_body_bytes: 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub content_type: &'static str,
    pub body: String,
}

impl HttpResponse {
    pub fn json(status: u16, val: JsonValue) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: val.to_string_pretty(),
        }
    }

    pub fn error(status: u16, message: &str) -> Self {
        Self::json(
            status,
            JsonValue::object(vec![(
                "error",
                JsonValue::object(vec![
                    ("code", JsonValue::Number(status as f64)),
                    ("message", JsonValue::Str(message.to_string())),
                ]),
            )]),
        )
    }

    pub fn text(status: u16, content_type: &'static str, body: String) -> Self {
        Self {
            status,
            content_type,
            body,
        }
    }
}

#[derive(Default)]
pub struct MetricsTracker {
    requests_by_route: BTreeMap<String, usize>,
    errors_total: usize,
    latencies_ms: VecDeque<f64>,
}

impl MetricsTracker {
    pub fn record(&mut self, route: &str, status: u16, latency_ms: f64) {
        *self.requests_by_route.entry(route.to_string()).or_insert(0) += 1;
        if status >= 400 {
            self.errors_total += 1;
        }
        if self.latencies_ms.len() >= 1024 {
            self.latencies_ms.pop_front();
        }
        self.latencies_ms.push_back(latency_ms);
    }

    pub fn to_prometheus(&self) -> String {
        let mut out = String::new();
        out.push_str("# HELP allstats_http_requests_total Total HTTP requests by route.\n");
        out.push_str("# TYPE allstats_http_requests_total counter\n");
        for (route, cnt) in &self.requests_by_route {
            out.push_str(&format!(
                "allstats_http_requests_total{{route=\"{route}\"}} {cnt}\n"
            ));
        }
        out.push_str("# HELP allstats_http_errors_total Total HTTP 4xx/5xx responses.\n");
        out.push_str("# TYPE allstats_http_errors_total counter\n");
        out.push_str(&format!(
            "allstats_http_errors_total {}\n",
            self.errors_total
        ));

        let (p50, p95) = if self.latencies_ms.is_empty() {
            (0.0, 0.0)
        } else {
            let mut sorted: Vec<f64> = self.latencies_ms.iter().copied().collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let i50 = ((0.50 * ((sorted.len() - 1) as f64)).round() as usize).min(sorted.len() - 1);
            let i95 = ((0.95 * ((sorted.len() - 1) as f64)).round() as usize).min(sorted.len() - 1);
            (sorted[i50], sorted[i95])
        };
        out.push_str("# HELP allstats_http_latency_ms Request latency percentiles in ms.\n");
        out.push_str("# TYPE allstats_http_latency_ms gauge\n");
        out.push_str(&format!(
            "allstats_http_latency_ms{{quantile=\"0.50\"}} {p50:.3}\n"
        ));
        out.push_str(&format!(
            "allstats_http_latency_ms{{quantile=\"0.95\"}} {p95:.3}\n"
        ));
        out
    }
}

pub struct RateLimiter {
    limit_per_min: usize,
    buckets: HashMap<String, VecDeque<Instant>>,
}

impl RateLimiter {
    pub fn new(limit_per_min: usize) -> Self {
        Self {
            limit_per_min,
            buckets: HashMap::new(),
        }
    }

    pub fn allow(&mut self, key: &str) -> bool {
        if self.limit_per_min == 0 {
            return true;
        }
        let now = Instant::now();
        let window = Duration::from_secs(60);
        let q = self.buckets.entry(key.to_string()).or_default();
        while let Some(&front) = q.front() {
            if now.duration_since(front) >= window {
                q.pop_front();
            } else {
                break;
            }
        }
        if q.len() >= self.limit_per_min {
            return false;
        }
        q.push_back(now);
        true
    }
}

/// Pure Rust HTTP inference service exposing all Roadmap p. 15 routes.
pub struct InferenceService {
    pub bm25: Bm25Index,
    pub encoder: Option<TransformerEncoder>,
    pub decoder: Option<TransformerDecoder>,
    pub tokenizer: Option<BpeTokenizer>,
    pub registry: Mutex<ModelRegistry>,
    pub metrics: Mutex<MetricsTracker>,
    pub limiter: Mutex<RateLimiter>,
    pub config: ServerConfig,
}

impl InferenceService {
    pub fn new(
        bm25: Bm25Index,
        encoder: Option<TransformerEncoder>,
        decoder: Option<TransformerDecoder>,
        tokenizer: Option<BpeTokenizer>,
        registry: ModelRegistry,
        config: ServerConfig,
    ) -> Self {
        let rate_limit = config.rate_limit_per_min;
        Self {
            bm25,
            encoder,
            decoder,
            tokenizer,
            registry: Mutex::new(registry),
            metrics: Mutex::new(MetricsTracker::default()),
            limiter: Mutex::new(RateLimiter::new(rate_limit)),
            config,
        }
    }

    pub fn handle_request(
        &self,
        method: &str,
        raw_path: &str,
        headers: &HashMap<String, String>,
        body: &str,
        client_id: &str,
    ) -> HttpResponse {
        let t0 = Instant::now();
        let path = raw_path.split('?').next().unwrap_or(raw_path);
        let route_key = format!("{method} {path}");

        let resp = self.dispatch(method, path, headers, body, client_id);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Ok(mut m) = self.metrics.lock() {
            m.record(&route_key, resp.status, elapsed_ms);
        }
        resp
    }

    fn dispatch(
        &self,
        method: &str,
        path: &str,
        headers: &HashMap<String, String>,
        body: &str,
        client_id: &str,
    ) -> HttpResponse {
        // /health and /metrics stay open for liveness/prometheus scraping; all /v1/* check auth + rate limit.
        if path.starts_with("/v1/") {
            if let Some(ref expected_key) = self.config.api_key {
                let auth = headers
                    .get("authorization")
                    .map(String::as_str)
                    .unwrap_or("");
                let expected_header = format!("Bearer {expected_key}");
                if auth != expected_header {
                    return HttpResponse::error(
                        401,
                        "Unauthorized: invalid or missing Bearer token",
                    );
                }
            }
            if let Ok(mut lim) = self.limiter.lock() {
                if !lim.allow(client_id) {
                    return HttpResponse::error(429, "Too Many Requests: rate limit exceeded");
                }
            }
        }

        match (method, path) {
            ("GET", "/health") => HttpResponse::json(
                200,
                JsonValue::object(vec![
                    ("status", JsonValue::Str("ok".to_string())),
                    ("documents", JsonValue::Number(self.bm25.len() as f64)),
                    (
                        "dense_enabled",
                        JsonValue::Bool(self.encoder.is_some() && self.tokenizer.is_some()),
                    ),
                    (
                        "decoder_enabled",
                        JsonValue::Bool(self.decoder.is_some() && self.tokenizer.is_some()),
                    ),
                ]),
            ),
            ("GET", "/models") => {
                let reg = self.registry.lock().unwrap();
                HttpResponse::json(200, reg.to_json())
            }
            ("GET", "/metrics") => {
                let text = self.metrics.lock().unwrap().to_prometheus();
                HttpResponse::text(200, "text/plain; version=0.0.4", text)
            }
            ("POST", "/v1/embeddings") => self.route_embeddings(body),
            ("POST", "/v1/rerank") => self.route_rerank(body),
            ("POST", "/v1/chat/completions") => self.route_chat_completions(body),
            ("POST", "/v1/completions") => self.route_completions(body),
            ("POST", "/v1/statistics/search") => self.route_statistics_search(body),
            ("POST", "/v1/statistics/analyze") => self.route_statistics_analyze(body),
            ("POST", "/v1/statistics/report") => self.route_statistics_report(body),
            _ => HttpResponse::error(404, "Endpoint not found"),
        }
    }

    fn parse_json_body(body: &str) -> Result<JsonValue, HttpResponse> {
        JsonValue::parse(body).map_err(|e| HttpResponse::error(400, &format!("Invalid JSON: {e}")))
    }

    fn dense_tuple(&self) -> Option<(&TransformerEncoder, &BpeTokenizer)> {
        match (&self.encoder, &self.tokenizer) {
            (Some(e), Some(t)) => Some((e, t)),
            _ => None,
        }
    }

    fn route_embeddings(&self, body: &str) -> HttpResponse {
        let json = match Self::parse_json_body(body) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let Some((enc, tok)) = self.dense_tuple() else {
            return HttpResponse::error(503, "Embedding encoder checkpoint not loaded");
        };

        let texts: Vec<String> = if let Some(s) = json.get("input").and_then(JsonValue::as_str) {
            vec![s.to_string()]
        } else if let Some(arr) = json.get("input").and_then(JsonValue::as_array) {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_string)
                .collect()
        } else {
            return HttpResponse::error(400, "Missing 'input' string or array of strings");
        };
        if texts.is_empty() {
            return HttpResponse::error(400, "'input' must not be empty");
        }

        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
        let emb = match no_grad(|| encode_texts_with_encoder(enc, tok, &refs).map(|v| v.data())) {
            Ok(t) => t,
            Err(e) => return HttpResponse::error(500, &e.to_string()),
        };

        let dim = enc.config.d_model;
        let data_arr = (0..texts.len())
            .map(|i| {
                let vec_json = emb.data[i * dim..(i + 1) * dim]
                    .iter()
                    .map(|&x| JsonValue::Number(x as f64))
                    .collect();
                JsonValue::object(vec![
                    ("object", JsonValue::Str("embedding".to_string())),
                    ("index", JsonValue::Number(i as f64)),
                    ("embedding", JsonValue::Array(vec_json)),
                ])
            })
            .collect();

        HttpResponse::json(
            200,
            JsonValue::object(vec![("data", JsonValue::Array(data_arr))]),
        )
    }

    fn route_rerank(&self, body: &str) -> HttpResponse {
        let json = match Self::parse_json_body(body) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let Some(query) = json.get("query").and_then(JsonValue::as_str) else {
            return HttpResponse::error(400, "Missing 'query'");
        };
        let Some(docs_arr) = json.get("documents").and_then(JsonValue::as_array) else {
            return HttpResponse::error(400, "Missing 'documents' array");
        };
        let docs: Vec<String> = docs_arr
            .iter()
            .filter_map(JsonValue::as_str)
            .map(str::to_string)
            .collect();
        if docs.is_empty() {
            return HttpResponse::error(400, "'documents' array must not be empty");
        }
        let top_k = json
            .get("top_n")
            .and_then(JsonValue::as_usize)
            .unwrap_or(docs.len())
            .min(docs.len());

        // Score documents via dense cosine similarity when encoder is loaded, else BM25 term overlap
        let mut scored: Vec<(usize, f32)> = if let Some((enc, tok)) = self.dense_tuple() {
            no_grad(|| {
                let mut all_texts = Vec::with_capacity(docs.len() + 1);
                all_texts.push(query);
                for d in &docs {
                    all_texts.push(d.as_str());
                }
                let emb = encode_texts_with_encoder(enc, tok, &all_texts)
                    .unwrap()
                    .data();
                let dim = enc.config.d_model;
                let q_vec = &emb.data[0..dim];
                (0..docs.len())
                    .map(|i| {
                        let d_vec = &emb.data[(i + 1) * dim..(i + 2) * dim];
                        let s: f32 = q_vec.iter().zip(d_vec.iter()).map(|(a, b)| a * b).sum();
                        (i, s)
                    })
                    .collect()
            })
        } else {
            let q_toks: std::collections::HashSet<String> =
                allstats_tokenizer::WordTokenizer::tokenize(query)
                    .into_iter()
                    .collect();
            docs.iter()
                .enumerate()
                .map(|(i, d)| {
                    let d_toks: std::collections::HashSet<String> =
                        allstats_tokenizer::WordTokenizer::tokenize(d)
                            .into_iter()
                            .collect();
                    let inter = q_toks.intersection(&d_toks).count() as f32;
                    let union = q_toks.union(&d_toks).count().max(1) as f32;
                    (i, inter / union)
                })
                .collect()
        };

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);

        let results = scored
            .into_iter()
            .map(|(idx, score)| {
                JsonValue::object(vec![
                    ("index", JsonValue::Number(idx as f64)),
                    ("relevance_score", JsonValue::Number(score as f64)),
                    ("document", JsonValue::Str(docs[idx].clone())),
                ])
            })
            .collect();
        HttpResponse::json(
            200,
            JsonValue::object(vec![("results", JsonValue::Array(results))]),
        )
    }

    fn route_chat_completions(&self, body: &str) -> HttpResponse {
        let json = match Self::parse_json_body(body) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let query = if let Some(msgs) = json.get("messages").and_then(JsonValue::as_array) {
            msgs.iter()
                .rev()
                .find(|m| m.get("role").and_then(JsonValue::as_str) == Some("user"))
                .and_then(|m| m.get("content").and_then(JsonValue::as_str))
                .unwrap_or("")
                .to_string()
        } else if let Some(q) = json.get("prompt").and_then(JsonValue::as_str) {
            q.to_string()
        } else {
            return HttpResponse::error(400, "Missing 'messages' array or 'prompt'");
        };

        let filter = parse_filter(&json);
        let engine = StatisticalRagEngine::new(&self.bm25, self.dense_tuple(), 2026);
        let resp = engine.answer(&query, filter.as_ref());

        let cites = resp
            .citations
            .iter()
            .map(|c| JsonValue::Str(c.clone()))
            .collect();

        HttpResponse::json(
            200,
            JsonValue::object(vec![
                ("object", JsonValue::Str("chat.completion".to_string())),
                (
                    "choices",
                    JsonValue::Array(vec![JsonValue::object(vec![
                        ("index", JsonValue::Number(0.0)),
                        (
                            "message",
                            JsonValue::object(vec![
                                ("role", JsonValue::Str("assistant".to_string())),
                                ("content", JsonValue::Str(resp.answer)),
                            ]),
                        ),
                    ])]),
                ),
                ("intent", JsonValue::Str(resp.intent)),
                ("abstained", JsonValue::Bool(resp.abstained)),
                ("citations", JsonValue::Array(cites)),
            ]),
        )
    }

    fn route_completions(&self, body: &str) -> HttpResponse {
        let json = match Self::parse_json_body(body) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let Some(dec) = &self.decoder else {
            return HttpResponse::error(503, "Decoder checkpoint not loaded");
        };
        let Some(tok) = &self.tokenizer else {
            return HttpResponse::error(503, "Tokenizer not loaded");
        };
        let Some(prompt) = json.get("prompt").and_then(JsonValue::as_str) else {
            return HttpResponse::error(400, "Missing 'prompt' string");
        };
        let max_tokens = json
            .get("max_tokens")
            .and_then(JsonValue::as_usize)
            .unwrap_or(16)
            .clamp(1, 64);
        let temperature = json
            .get("temperature")
            .and_then(JsonValue::as_f32)
            .unwrap_or(0.8);
        let seed = json.get("seed").and_then(JsonValue::as_u64).unwrap_or(42);
        let mut rng = SeededRng::seed_from_u64(seed);

        let cached = CachedDecoder::new(dec);
        match cached.generate_cached(tok, prompt, max_tokens, temperature, Some(16), &mut rng) {
            Ok(text) => HttpResponse::json(
                200,
                JsonValue::object(vec![
                    ("object", JsonValue::Str("text_completion".to_string())),
                    (
                        "choices",
                        JsonValue::Array(vec![JsonValue::object(vec![
                            ("index", JsonValue::Number(0.0)),
                            ("text", JsonValue::Str(text)),
                        ])]),
                    ),
                ]),
            ),
            Err(e) => HttpResponse::error(500, &e.to_string()),
        }
    }

    fn route_statistics_search(&self, body: &str) -> HttpResponse {
        let json = match Self::parse_json_body(body) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let Some(query) = json.get("query").and_then(JsonValue::as_str) else {
            return HttpResponse::error(400, "Missing 'query'");
        };
        let top_k = json
            .get("top_k")
            .and_then(JsonValue::as_usize)
            .unwrap_or(5)
            .clamp(1, 20);
        let filter = parse_filter(&json);

        let sparse = self.bm25.search(query, filter.as_ref(), 32);
        let cands = if let Some((enc, tok)) = self.dense_tuple() {
            let ids: Vec<usize> = sparse.iter().map(|h| h.doc_idx).collect();
            let dense_hits =
                DenseRetriever::score_candidates(enc, tok, query, &ids, self.bm25.records())
                    .unwrap_or_default();
            rrf_fuse(&[(&sparse, 1.0), (&dense_hits, 0.7)], 60.0, 20)
        } else {
            sparse
        };
        let hits = ContextReranker.rerank(query, &cands, self.bm25.records(), top_k);
        let items = hits
            .into_iter()
            .map(|h| {
                JsonValue::object(vec![
                    ("document_id", JsonValue::Str(h.document_id)),
                    ("score", JsonValue::Number(h.score as f64)),
                    ("scheme", JsonValue::Str(h.scheme)),
                    (
                        "code",
                        h.code.map(JsonValue::Str).unwrap_or(JsonValue::Null),
                    ),
                    ("topic", JsonValue::Str(h.topic)),
                    ("source", JsonValue::Str(h.source)),
                    ("text_preview", JsonValue::Str(h.text_preview)),
                ])
            })
            .collect();

        HttpResponse::json(
            200,
            JsonValue::object(vec![("hits", JsonValue::Array(items))]),
        )
    }

    fn route_statistics_analyze(&self, body: &str) -> HttpResponse {
        let json = match Self::parse_json_body(body) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let Some(tool) = json.get("operation").and_then(JsonValue::as_str) else {
            return HttpResponse::error(
                400,
                "Missing 'operation' (calculate_growth | calculate_percentage | statistical_test)",
            );
        };
        let args = json.get("args").cloned().unwrap_or_else(|| json.clone());
        let reg = ToolRegistry::new(&self.bm25, self.dense_tuple());
        let res = reg.execute(&ToolCall {
            tool: tool.to_string(),
            args,
        });
        let status = if res.ok { 200 } else { 400 };
        HttpResponse::json(
            status,
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(res.ok)),
                ("operation", JsonValue::Str(res.tool)),
                ("summary", JsonValue::Str(res.summary)),
                ("data", res.data),
            ]),
        )
    }

    fn route_statistics_report(&self, body: &str) -> HttpResponse {
        let json = match Self::parse_json_body(body) {
            Ok(v) => v,
            Err(r) => return r,
        };
        let Some(topic) = json.get("topic").and_then(JsonValue::as_str) else {
            return HttpResponse::error(400, "Missing 'topic'");
        };
        let reg = ToolRegistry::new(&self.bm25, self.dense_tuple());
        let res = reg.execute(&ToolCall {
            tool: "generate_report".to_string(),
            args: JsonValue::object(vec![("topic", JsonValue::Str(topic.to_string()))]),
        });
        let cites = res.citations.into_iter().map(JsonValue::Str).collect();
        HttpResponse::json(
            if res.ok { 200 } else { 400 },
            JsonValue::object(vec![
                ("ok", JsonValue::Bool(res.ok)),
                ("report", JsonValue::Str(res.summary)),
                ("citations", JsonValue::Array(cites)),
            ]),
        )
    }
}

fn parse_filter(json: &JsonValue) -> Option<MetadataFilter> {
    let scheme = json
        .get("scheme")
        .and_then(JsonValue::as_str)
        .map(str::to_string);
    let topic = json
        .get("topic")
        .and_then(JsonValue::as_str)
        .map(str::to_string);
    let code_prefix = json
        .get("code_prefix")
        .and_then(JsonValue::as_str)
        .map(str::to_string);
    if scheme.is_some() || topic.is_some() || code_prefix.is_some() {
        Some(MetadataFilter {
            scheme,
            topic,
            code_prefix,
            license_status: None,
        })
    } else {
        None
    }
}

/// Serves HTTP/1.1 requests sequentially from `listener` until `shutdown` becomes `true`.
pub fn serve_listener(
    service: &InferenceService,
    listener: TcpListener,
    shutdown: Arc<AtomicBool>,
) -> Result<(), String> {
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to set nonblocking listener: {e}"))?;

    while !shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, addr)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                let client_id = addr.ip().to_string();
                handle_tcp_connection(service, &mut stream, &client_id);
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("accept failed: {e}")),
        }
    }
    Ok(())
}

fn handle_tcp_connection(service: &InferenceService, stream: &mut TcpStream, client_id: &str) {
    let mut raw = Vec::new();
    let mut buf = [0u8; 4096];
    let header_end;
    loop {
        match stream.read(&mut buf) {
            Ok(0) => return,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if let Some(pos) = find_header_end(&raw) {
                    header_end = pos;
                    break;
                }
                if raw.len() > 64 * 1024 {
                    write_http_response(
                        stream,
                        &HttpResponse::error(431, "Request headers too large"),
                    );
                    return;
                }
            }
            Err(_) => return,
        }
    }

    let (method, path, headers, content_len) = {
        let head_str = String::from_utf8_lossy(&raw[..header_end]);
        let mut lines = head_str.lines();
        let Some(req_line) = lines.next() else {
            write_http_response(stream, &HttpResponse::error(400, "Empty HTTP request"));
            return;
        };
        let mut parts = req_line.split_whitespace();
        let (Some(m), Some(p)) = (parts.next(), parts.next()) else {
            write_http_response(stream, &HttpResponse::error(400, "Malformed request line"));
            return;
        };

        let mut headers = HashMap::new();
        let mut content_len = 0usize;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_lowercase();
                let vt = v.trim().to_string();
                if kl == "content-length" {
                    content_len = vt.parse::<usize>().unwrap_or(0);
                }
                headers.insert(kl, vt);
            }
        }
        (m.to_string(), p.to_string(), headers, content_len)
    };

    if content_len > service.config.max_body_bytes {
        write_http_response(stream, &HttpResponse::error(413, "Payload Too Large"));
        return;
    }

    let body_start = header_end + 4;
    while raw.len() < body_start + content_len {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(_) => break,
        }
    }
    let body_end = (body_start + content_len).min(raw.len());
    let body = String::from_utf8_lossy(&raw[body_start..body_end]);

    let resp = service.handle_request(&method, &path, &headers, &body, client_id);
    write_http_response(stream, &resp);
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn write_http_response(stream: &mut TcpStream, resp: &HttpResponse) {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        resp.status,
        status_reason(resp.status),
        resp.content_type,
        resp.body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(resp.body.as_bytes());
    let _ = stream.flush();
}
