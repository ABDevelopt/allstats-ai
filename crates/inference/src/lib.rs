pub mod kv_cache;
pub mod pool;
pub mod quant;
pub mod quant_decoder;
pub mod registry;
pub mod server;

pub use kv_cache::{CachedDecoder, KvCache, LayerKvCache};
pub use quant::{quantization_error, QuantizedLinear, QuantizedMatrixInt8};
pub use quant_decoder::{QuantizedBlock, QuantizedDecoder};
pub use registry::{ModelEntry, ModelRegistry};
pub use server::{serve_listener, HttpResponse, InferenceService, ServerConfig};

#[cfg(test)]
mod tests {
    use super::*;
    use allstats_autograd::no_grad;
    use allstats_datasets::OntologyRecord;
    use allstats_embedding::Bm25Index;
    use allstats_nn::Linear;
    use allstats_tensor::{JsonValue, SeededRng, Tensor};
    use allstats_tokenizer::{BpeTokenizer, Tokenizer};
    use allstats_transformer::{TransformerConfig, TransformerDecoder, TransformerEncoder};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    #[test]
    fn test_int8_quantization_accuracy_and_compression() {
        let mut rng = SeededRng::seed_from_u64(42);
        let lin = Linear::new(64, 128, true, &mut rng);
        let q_lin = QuantizedLinear::from_linear(&lin).unwrap();

        let ratio = q_lin.weight.compression_ratio();
        assert!(ratio > 3.5, "compression ratio too low: {ratio}");

        let x = Tensor::randn(vec![4, 64], 0.0, 1.0, &mut rng);
        let y_f32 = no_grad(|| {
            lin.forward(&allstats_autograd::Var::constant(x.clone()))
                .unwrap()
                .data()
        });
        let y_int8 = q_lin.forward_2d(&x).unwrap();
        let (_mse, max_abs, cos) = quantization_error(&y_f32, &y_int8);
        assert!(cos > 0.999, "cosine similarity too low: {cos}");
        assert!(max_abs < 0.05, "max abs error too large: {max_abs}");
    }

    #[test]
    fn test_kv_cache_exact_parity_with_full_decoder() {
        let mut rng = SeededRng::seed_from_u64(77);
        let cfg = TransformerConfig {
            vocab_size: 64,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
        };
        let dec = TransformerDecoder::new(cfg.clone(), &mut rng).unwrap();
        let tokens = [2usize, 10, 21, 5, 33, 47, 12, 8];

        let full_logits = no_grad(|| dec.forward_logits(&[tokens.to_vec()]).unwrap().data());

        let cached = CachedDecoder::new(&dec);
        let mut cache = KvCache::for_decoder(&dec);

        // Prefill first 4 tokens, then step token-by-token for the remaining 4
        let prefill = cached.forward_step(&tokens[..4], &mut cache).unwrap();
        let mut step_logits = prefill.data;
        for &tok in &tokens[4..] {
            let l = cached.forward_step(&[tok], &mut cache).unwrap();
            step_logits.extend_from_slice(&l.data);
        }

        assert_eq!(full_logits.data.len(), step_logits.len());
        let max_diff = full_logits
            .data
            .iter()
            .zip(step_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "KV-cache parity failed: max_diff={max_diff}"
        );
    }

    #[test]
    fn test_model_registry_and_rollback() {
        let mut reg = ModelRegistry::new();
        reg.register(ModelEntry {
            id: "allstats-llm".to_string(),
            version: "0.1.0".to_string(),
            kind: "decoder".to_string(),
            checkpoint_path: "checkpoints/mini_gpt_sft.json".to_string(),
            sha256: "aaa".to_string(),
            active: true,
            metadata: JsonValue::Null,
        });
        reg.register(ModelEntry {
            id: "allstats-llm".to_string(),
            version: "0.2.0".to_string(),
            kind: "decoder".to_string(),
            checkpoint_path: "checkpoints/mini_gpt_dpo.json".to_string(),
            sha256: "bbb".to_string(),
            active: true,
            metadata: JsonValue::Null,
        });
        assert_eq!(reg.get_active("allstats-llm").unwrap().version, "0.2.0");

        let rolled = reg.rollback("allstats-llm").unwrap();
        assert_eq!(rolled, "0.1.0");
        assert_eq!(reg.get_active("allstats-llm").unwrap().version, "0.1.0");
    }

    fn send_raw_http(addr: &str, req: &str) -> (u16, String) {
        let mut stream = TcpStream::connect(addr).expect("connect to loopback");
        stream.write_all(req.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut resp = String::new();
        stream.read_to_string(&mut resp).unwrap();
        let status_line = resp.lines().next().unwrap_or("");
        let code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let body = resp.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
        (code, body)
    }

    #[test]
    fn test_http_server_all_endpoints_auth_and_rate_limit() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shut_clone = Arc::clone(&shutdown);

        let handle = std::thread::spawn(move || {
            let mut rng = SeededRng::seed_from_u64(99);
            let tok = BpeTokenizer::train(
                &["Tingkat pengangguran terbuka TPT adalah persentase pengangguran angkatan kerja."],
                280,
                1,
            );
            let cfg = TransformerConfig {
                vocab_size: tok.vocab_size(),
                d_model: 16,
                n_layers: 1,
                n_heads: 2,
                ffn_dim: 32,
                max_seq_len: 32,
                rope_base: 10_000.0,
                rms_eps: 1e-5,
            };
            let enc = TransformerEncoder::new(cfg.clone(), &mut rng).unwrap();
            let dec = TransformerDecoder::new(cfg, &mut rng).unwrap();

            let bm25 = Bm25Index::build(vec![OntologyRecord {
                document_id: "bps_concept_msind:258".to_string(),
                family_id: "concept:tpt".to_string(),
                text: "Tingkat Pengangguran Terbuka (TPT) adalah persentase jumlah pengangguran terhadap jumlah angkatan kerja.".to_string(),
                language: "id".to_string(),
                topic: "ketenagakerjaan".to_string(),
                indicator: Some("TPT".to_string()),
                region_code: None,
                region_name: None,
                reference_period: None,
                unit: Some("persen".to_string()),
                population: None,
                source: "BPS MSIND".to_string(),
                source_url: None,
                license_status: "bps_public_metadata".to_string(),
                scheme: "msind".to_string(),
                code: Some("258".to_string()),
            }]);

            let mut reg = ModelRegistry::new();
            reg.register(ModelEntry {
                id: "allstats-embed".to_string(),
                version: "0.1.0".to_string(),
                kind: "encoder".to_string(),
                checkpoint_path: "checkpoints/allstats_embed_micro.json".to_string(),
                sha256: "test".to_string(),
                active: true,
                metadata: JsonValue::Null,
            });

            let server_cfg = ServerConfig {
                bind_addr: "127.0.0.1:0".to_string(),
                api_key: Some("secret-test-key".to_string()),
                rate_limit_per_min: 15,
                max_body_bytes: 65_536,
            };
            let svc = InferenceService::new(bm25, Some(enc), Some(dec), Some(tok), reg, server_cfg);
            serve_listener(&svc, listener, shut_clone).unwrap();
        });

        // 1. Open health & models endpoints
        let (code, body) = send_raw_http(&addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 200);
        assert!(body.contains("\"status\": \"ok\""));

        let (code, _) = send_raw_http(&addr, "GET /models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 200);

        // 2. Auth enforcement (401 without Bearer token)
        let body_search = r#"{"query":"TPT"}"#;
        let unauth_req = format!(
            "POST /v1/statistics/search HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body_search.len(),
            body_search
        );
        let (code, _) = send_raw_http(&addr, &unauth_req);
        assert_eq!(code, 401);

        // 3. Authenticated routes across all /v1/* endpoints
        let post_auth = |path: &str, json_body: &str| -> (u16, String) {
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-test-key\r\nContent-Length: {}\r\n\r\n{}",
                json_body.len(),
                json_body
            );
            send_raw_http(&addr, &req)
        };

        let (code, body) = post_auth("/v1/embeddings", r#"{"input":["tingkat pengangguran"]}"#);
        assert_eq!(code, 200);
        assert!(body.contains("embedding"));

        let (code, body) = post_auth(
            "/v1/rerank",
            r#"{"query":"TPT","documents":["Tingkat pengangguran","Produksi padi"]}"#,
        );
        assert_eq!(code, 200);
        assert!(body.contains("relevance_score"));

        let (code, body) = post_auth(
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"apa definisi TPT?"}]}"#,
        );
        assert_eq!(code, 200);
        assert!(body.contains("bps_concept_msind:258"));

        let (code, body) = post_auth("/v1/completions", r#"{"prompt":"Tingkat ","max_tokens":4}"#);
        assert_eq!(code, 200);
        assert!(body.contains("text_completion"));

        let (code, body) = post_auth("/v1/statistics/search", r#"{"query":"TPT","top_k":2}"#);
        assert_eq!(code, 200);
        assert!(body.contains("bps_concept_msind:258"));

        let (code, body) = post_auth(
            "/v1/statistics/analyze",
            r#"{"operation":"calculate_growth","previous":100,"current":120}"#,
        );
        assert_eq!(code, 200);
        assert!(body.contains("20.0"));

        let (code, body) = post_auth("/v1/statistics/report", r#"{"topic":"pengangguran"}"#);
        assert_eq!(code, 200);
        assert!(body.contains("bps_concept_msind:258"));

        // 4. Metrics endpoint
        let (code, body) = send_raw_http(&addr, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert_eq!(code, 200);
        assert!(body.contains("allstats_http_requests_total"));

        // 5. Rate limit enforcement (429 after exhausting remaining quota)
        let mut saw_429 = false;
        for _ in 0..20 {
            let (c, _) = post_auth("/v1/statistics/search", r#"{"query":"TPT"}"#);
            if c == 429 {
                saw_429 = true;
                break;
            }
        }
        assert!(saw_429, "expected 429 rate limit response");

        shutdown.store(true, Ordering::Relaxed);
        let _ = handle.join();
    }

    #[test]
    fn test_quantized_decoder_send_sync_and_parity() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<QuantizedDecoder>();

        let mut rng = SeededRng::seed_from_u64(55);
        let cfg = TransformerConfig {
            vocab_size: 40,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            ffn_dim: 64,
            max_seq_len: 32,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
        };
        let dec = TransformerDecoder::new(cfg, &mut rng).unwrap();
        let st_path = std::env::temp_dir().join("allstats_test_quant_dec.safetensors");
        dec.save_safetensors(&st_path, 5, 55).unwrap();

        let qdec = QuantizedDecoder::load_safetensors(&st_path).unwrap();
        assert!(
            qdec.memory_bytes() * 2 < qdec.f32_equivalent_bytes(),
            "expected >2x compression: int8={} vs f32={}",
            qdec.memory_bytes(),
            qdec.f32_equivalent_bytes()
        );

        let ids = [1usize, 4, 9, 17, 25];
        let mut cache_fp = KvCache::for_decoder(&dec);
        let fp_logits = CachedDecoder::new(&dec)
            .forward_step(&ids, &mut cache_fp)
            .unwrap();

        let mut cache_q = qdec.new_cache();
        let q_logits = qdec.forward_step(&ids, &mut cache_q).unwrap();

        let (_mse, _max_abs, cos) = quantization_error(&fp_logits, &q_logits);
        assert!(cos > 0.995, "INT8 decoder cosine similarity too low: {cos}");

        let _ = std::fs::remove_file(st_path);
    }

    #[test]
    fn test_quantized_decoder_chat_reply_and_stop_marker() {
        use allstats_llm::{ChatMessage, ChatRole};

        let mut rng = SeededRng::seed_from_u64(88);
        let tok = BpeTokenizer::train(
            &["<|system|>\nHalo\n<|end|>\n<|user|>\nSiapa kamu?\n<|end|>\n<|assistant|>\nSaya Allstats AI.\n<|end|>\n"],
            300,
            1,
        );
        let cfg = TransformerConfig {
            vocab_size: tok.vocab_size(),
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            ffn_dim: 64,
            max_seq_len: 128,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
        };
        let dec = TransformerDecoder::new(cfg, &mut rng).unwrap();
        let qdec = QuantizedDecoder::from_decoder(&dec).unwrap();

        let history = vec![
            ChatMessage::new(ChatRole::System, "Halo"),
            ChatMessage::new(ChatRole::User, "Siapa kamu?"),
        ];
        let reply = qdec
            .generate_chat_reply(&tok, &history, 16, 0.7, Some(20), &mut rng)
            .unwrap();
        assert!(!reply.contains("<|end|>"));
        assert!(!reply.contains("<|user|>"));
        assert!(!reply.contains("<|system|>"));
    }

    #[test]
    fn test_parallel_int8_matmul_multi_and_scratch_parity() {
        let mut rng = SeededRng::seed_from_u64(123);
        let (rows, cols) = (97, 131);
        let t_a = Tensor::randn(vec![rows, cols], 0.0, 0.8, &mut rng);
        let t_b = Tensor::randn(vec![rows, 73], 0.0, 0.8, &mut rng);

        let raw_bytes: Vec<u8> = t_a.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let qa = QuantizedMatrixInt8::from_tensor(&t_a).unwrap();
        let qa_bytes = QuantizedMatrixInt8::from_le_bytes(&raw_bytes, rows, cols).unwrap();
        assert_eq!(qa.data, qa_bytes.data);
        assert_eq!(qa.scales, qa_bytes.scales);

        // Multi-row prefill (m=5 exercises 4-row tile + 1-row tail across parallel column chunks)
        let x5 = Tensor::randn(vec![5, rows], 0.0, 1.0, &mut rng);
        let deq = qa.dequantize();
        let ref_y5 = x5.matmul(&deq).unwrap();
        let q_y5 = qa.matmul_f32_lhs(&x5).unwrap();
        let (_mse, max_diff5, cos5) = quantization_error(&ref_y5, &q_y5);
        assert!(
            cos5 > 0.99999 && max_diff5 < 1e-4,
            "m=5 parity diff={max_diff5}, cos={cos5}"
        );

        // Shared m=1 multi-projection matches single matmul_rows_into
        let x1 = Tensor::randn(vec![1, rows], 0.0, 1.0, &mut rng);
        let qb = QuantizedMatrixInt8::from_tensor(&t_b).unwrap();
        let exp_a = qa.matmul_rows(&x1.data, 1).unwrap();
        let exp_b = qb.matmul_rows(&x1.data, 1).unwrap();
        let mut got_a = vec![0.0_f32; cols];
        let mut got_b = vec![0.0_f32; 73];
        quant::matmul_multi_m1_into(&mut [(&qa, &mut got_a), (&qb, &mut got_b)], &x1.data).unwrap();
        for (a, b) in exp_a.iter().zip(got_a.iter()) {
            assert!((a - b).abs() < 1e-5, "multi-m1 mismatch a: {a} vs {b}");
        }
        for (a, b) in exp_b.iter().zip(got_b.iter()) {
            assert!((a - b).abs() < 1e-5, "multi-m1 mismatch b: {a} vs {b}");
        }
    }
}
