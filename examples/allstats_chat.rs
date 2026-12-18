use allstats_ai::datasets::{load_jsonl, OntologyRecord};
use allstats_ai::embedding::Bm25Index;
use allstats_ai::inference::{ChatPromptStyle, GgufModelInfo, QuantizedDecoder};
use allstats_ai::llm::{
    verify_citations, ChatMessage, ChatRole, ChatSession, RagResponse, StatisticalRagEngine,
};
use allstats_ai::tensor::{SeededRng, TensorError};
use allstats_ai::tokenizer::{BpeTokenizer, GgufTokenizer, Tokenizer};
use allstats_ai::transformer::TransformerEncoder;
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatMode {
    Rag,
    Gen,
    Hybrid,
}

impl ChatMode {
    fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "rag" => Some(Self::Rag),
            "gen" => Some(Self::Gen),
            "hybrid" => Some(Self::Hybrid),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Rag => "rag",
            Self::Gen => "gen",
            Self::Hybrid => "hybrid",
        }
    }
}

struct GenConfig {
    max_tokens: usize,
    temperature: f32,
    top_k: usize,
}

enum GenerativeBundle {
    Safetensors {
        decoder: QuantizedDecoder,
        tokenizer: BpeTokenizer,
    },
    Gguf {
        decoder: QuantizedDecoder,
        tokenizer: Box<GgufTokenizer>,
        chat_style: ChatPromptStyle,
    },
}

impl GenerativeBundle {
    fn generate_reply(
        &self,
        history: &[ChatMessage],
        cfg: &GenConfig,
        rng: &mut SeededRng,
    ) -> Result<String, TensorError> {
        match self {
            Self::Safetensors { decoder, tokenizer } => decoder.generate_chat_reply(
                tokenizer,
                history,
                cfg.max_tokens,
                cfg.temperature,
                Some(cfg.top_k),
                rng,
            ),
            Self::Gguf {
                decoder,
                tokenizer,
                chat_style,
            } => decoder.generate_chat_gguf(
                tokenizer,
                *chat_style,
                history,
                cfg.max_tokens,
                cfg.temperature,
                Some(cfg.top_k),
                rng,
            ),
        }
    }

    fn tool_name(&self) -> &'static str {
        match self {
            Self::Safetensors { .. } => "quantized_decoder_int8",
            Self::Gguf { .. } => "quantized_decoder_gguf_int8",
        }
    }
}

fn load_full_corpus() -> Vec<OntologyRecord> {
    let base_dir = [
        "data/processed/allstats_v0.3",
        "data/processed/allstats_v0.2",
        "data/processed/allstats_v0.1",
    ]
    .into_iter()
    .find(|d| Path::new(d).join("train.jsonl").exists())
    .unwrap_or("data/processed/allstats_v0.1");

    let mut all = Vec::new();
    for file in ["train.jsonl", "validation.jsonl", "test.jsonl"] {
        let p = Path::new(base_dir).join(file);
        if p.exists() {
            all.extend(load_jsonl(&p).expect("valid processed jsonl"));
        }
    }
    if all.is_empty() {
        eprintln!(
            "Error: no processed corpus found under data/processed/. Run build_corpus first."
        );
        std::process::exit(1);
    }
    all
}

fn print_turn(turn_label: &str, query: &str, resp: &RagResponse) {
    println!("\n[{turn_label}] User: {query}");
    let tool_str = resp.tool_used.as_deref().unwrap_or("none");
    println!(
        "Meta: intent={}, tool={}, abstained={}, citations={}, latency={:.2} ms",
        resp.intent,
        tool_str,
        resp.abstained,
        resp.citations.len(),
        resp.latency_ms
    );
    println!("{}", resp.answer);
}

#[allow(clippy::too_many_arguments)]
fn handle_turn(
    mode: ChatMode,
    engine: &StatisticalRagEngine<'_>,
    session: &mut ChatSession,
    gen_bundle: Option<&GenerativeBundle>,
    gen_cfg: &GenConfig,
    rng: &mut SeededRng,
    query: &str,
) -> RagResponse {
    match mode {
        ChatMode::Rag => session.ask(engine, query),
        ChatMode::Gen => {
            let Some(bundle) = gen_bundle else {
                return RagResponse {
                    answer:
                        "Model generatif INT8 belum dimuat. Sertakan `--model <path.safetensors|path.gguf>`."
                            .to_string(),
                    intent: "generative_unavailable".to_string(),
                    tool_used: None,
                    citations: Vec::new(),
                    abstained: true,
                    latency_ms: 0.0,
                };
            };
            let t0 = Instant::now();
            session
                .history
                .push(ChatMessage::new(ChatRole::User, query));
            let reply = match bundle.generate_reply(&session.history, gen_cfg, rng) {
                Ok(text) if !text.is_empty() => text,
                Ok(_) => "(Model belum menghasilkan teks percakapan yang memadai.)".to_string(),
                Err(e) => format!("Gagal menjalankan dekoder INT8: {e}"),
            };
            session
                .history
                .push(ChatMessage::new(ChatRole::Assistant, reply.clone()));
            RagResponse {
                answer: reply,
                intent: "generative_int8".to_string(),
                tool_used: Some(bundle.tool_name().to_string()),
                citations: Vec::new(),
                abstained: false,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            }
        }
        ChatMode::Hybrid => {
            let rag_resp = session.ask(engine, query);
            if rag_resp.intent == "statistical_qa_abstain" {
                if let Some(bundle) = gen_bundle {
                    let t0 = Instant::now();
                    // Replace placeholder abstention reply with INT8 generative turn
                    session.history.pop();
                    if let Ok(reply) = bundle.generate_reply(&session.history, gen_cfg, rng) {
                        if !reply.is_empty() {
                            session
                                .history
                                .push(ChatMessage::new(ChatRole::Assistant, reply.clone()));
                            return RagResponse {
                                answer: reply,
                                intent: "generative_fallback".to_string(),
                                tool_used: Some(bundle.tool_name().to_string()),
                                citations: Vec::new(),
                                abstained: false,
                                latency_ms: rag_resp.latency_ms
                                    + t0.elapsed().as_secs_f64() * 1000.0,
                            };
                        }
                    }
                    session.history.push(ChatMessage::new(
                        ChatRole::Assistant,
                        rag_resp.answer.clone(),
                    ));
                }
            }
            rag_resp
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut demo_mode = false;
    let mut interactive_mode = false;
    let mut init_scheme: Option<String> = None;
    let mut model_path: Option<String> = None;
    let mut bpe_override: Option<String> = None;
    let mut explicit_mode: Option<ChatMode> = None;
    let mut gen_cfg = GenConfig {
        max_tokens: 64,
        temperature: 0.7,
        top_k: 40,
    };
    let mut query_parts = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--demo" => {
                demo_mode = true;
                i += 1;
            }
            "--interactive" | "-i" => {
                interactive_mode = true;
                i += 1;
            }
            "--scheme" if i + 1 < args.len() => {
                init_scheme = Some(args[i + 1].clone());
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--bpe" if i + 1 < args.len() => {
                bpe_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                explicit_mode = ChatMode::from_str(&args[i + 1]);
                if explicit_mode.is_none() {
                    eprintln!("Error: --mode harus salah satu dari rag|gen|hybrid.");
                    std::process::exit(2);
                }
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                gen_cfg.max_tokens = args[i + 1].parse().unwrap_or(64);
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                gen_cfg.temperature = args[i + 1].parse().unwrap_or(0.7);
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                gen_cfg.top_k = args[i + 1].parse().unwrap_or(40);
                i += 2;
            }
            other => {
                query_parts.push(other.to_string());
                i += 1;
            }
        }
    }

    let t0 = Instant::now();
    let records = load_full_corpus();
    let bm25 = Bm25Index::build(records);

    let enc_path = Path::new("checkpoints/allstats_embed_micro.json");
    let bpe_v1_path = Path::new("checkpoints/bpe_v0.1.json");
    let dense_bundle = if enc_path.exists() && bpe_v1_path.exists() {
        let (enc, _) = TransformerEncoder::load_checkpoint(enc_path).unwrap();
        let tok = BpeTokenizer::load_from_file(bpe_v1_path).unwrap();
        Some((enc, tok))
    } else {
        None
    };

    let gen_bundle = if let Some(ref mpath) = model_path {
        let is_gguf = Path::new(mpath)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));

        if is_gguf {
            let (qdec, tok, info): (QuantizedDecoder, GgufTokenizer, GgufModelInfo) =
                QuantizedDecoder::load_gguf(mpath).unwrap_or_else(|e| {
                    eprintln!("Error memuat model GGUF '{mpath}': {e}");
                    std::process::exit(1);
                });
            println!(
                "Loaded GGUF QuantizedDecoder '{}' ({:.2} MB RAM, arch={}, layers={}, heads={}/{}, head_dim={}, vocab={}, chat={})",
                info.model_name,
                (qdec.memory_bytes() as f64) / (1024.0 * 1024.0),
                info.architecture,
                info.n_layers,
                info.n_heads,
                info.n_kv_heads,
                info.head_dim,
                info.vocab_size,
                info.chat_style.name(),
            );
            Some(GenerativeBundle::Gguf {
                decoder: qdec,
                tokenizer: Box::new(tok),
                chat_style: info.chat_style,
            })
        } else {
            let qdec = QuantizedDecoder::load_safetensors(mpath).unwrap_or_else(|e| {
                eprintln!("Error memuat model safetensors '{mpath}': {e}");
                std::process::exit(1);
            });
            let chosen_bpe = bpe_override.clone().unwrap_or_else(|| {
                let candidates = [
                    "checkpoints/bpe_v0.3_48k.json",
                    "checkpoints/bpe_v0.3_code.json",
                    "checkpoints/bpe_v0.2.json",
                    "checkpoints/bpe_v0.1.json",
                ];
                candidates
                    .iter()
                    .find(|p| {
                        Path::new(p).exists()
                            && BpeTokenizer::load_from_file(p)
                                .map(|t| t.vocab_size() == qdec.config.vocab_size)
                                .unwrap_or(false)
                    })
                    .copied()
                    .unwrap_or_else(|| {
                        candidates
                            .iter()
                            .find(|p| Path::new(p).exists())
                            .copied()
                            .unwrap_or("checkpoints/bpe_v0.1.json")
                    })
                    .to_string()
            });
            let tok = BpeTokenizer::load_from_file(&chosen_bpe).unwrap_or_else(|e| {
                eprintln!("Error memuat tokenizer BPE '{chosen_bpe}': {e}");
                std::process::exit(1);
            });
            println!(
                "Loaded INT8 QuantizedDecoder '{mpath}' ({:.2} MB RAM, vocab={})",
                (qdec.memory_bytes() as f64) / (1024.0 * 1024.0),
                tok.vocab_size()
            );
            Some(GenerativeBundle::Safetensors {
                decoder: qdec,
                tokenizer: tok,
            })
        }
    } else {
        None
    };

    let mut active_mode = explicit_mode.unwrap_or_else(|| {
        if gen_bundle.is_some() {
            ChatMode::Hybrid
        } else {
            ChatMode::Rag
        }
    });

    let engine = StatisticalRagEngine::new(&bm25, dense_bundle.as_ref().map(|(e, t)| (e, t)), 2026);
    let mut session = ChatSession::new();
    match gen_bundle {
        Some(GenerativeBundle::Gguf { .. }) => {
            session.history[0].content =
                "You are a helpful, accurate assistant. Answer clearly in the user's language."
                    .to_string();
        }
        Some(GenerativeBundle::Safetensors { .. }) => {
            session.history[0].content =
                "Anda adalah Allstats AI, asisten statistik resmi Indonesia.".to_string();
        }
        None => {}
    }
    if init_scheme.is_some() {
        session.set_scheme_filter(init_scheme.clone());
    }
    let mut rng = SeededRng::seed_from_u64(2026);

    println!(
        "Allstats Chat siap ({} dokumen resmi, retrieval={}, chat_mode={}, init={:.2} ms)",
        bm25.len(),
        if dense_bundle.is_some() {
            "Hybrid RAG + Tools"
        } else {
            "BM25 RAG + Tools"
        },
        active_mode.as_str(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    if demo_mode {
        let demos = [
            "apa definisi tingkat pengangguran terbuka TPT?",
            "apa kode KBLI 2025 untuk pertanian jagung?",
            "hitung pertumbuhan ekonomi dari 120 ke 138",
            "hitung rata-rata dan simpangan baku untuk 10 12 15 18 20",
            "Berapa angka kemiskinan aktual tahun 2030?",
            "buat laporan singkat tentang inflasi IHK",
        ];
        for (idx, q) in demos.iter().enumerate() {
            let resp = session.ask(&engine, q);
            let valid: HashSet<String> = resp.citations.iter().cloned().collect();
            verify_citations(&resp.answer, &valid).expect("all citations must be valid");
            print_turn(&format!("Demo {}", idx + 1), q, &resp);
            if idx == 4 {
                assert!(resp.abstained, "2030 actual stats query must abstain");
            }
        }
        return;
    }

    if !query_parts.is_empty() && !interactive_mode {
        let q = query_parts.join(" ");
        let resp = handle_turn(
            active_mode,
            &engine,
            &mut session,
            gen_bundle.as_ref(),
            &gen_cfg,
            &mut rng,
            &q,
        );
        if !resp.citations.is_empty() {
            let valid: HashSet<String> = resp.citations.iter().cloned().collect();
            verify_citations(&resp.answer, &valid).expect("all citations must be valid");
        }
        print_turn("Single", &q, &resp);
        return;
    }

    println!(
        "Ketik pertanyaan, /mode <rag|gen|hybrid>, /filter <skema|off>, /clear, /help, atau /exit."
    );
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    print!("\nAnda > ");
    let _ = stdout.flush();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            print!("Anda > ");
            let _ = stdout.flush();
            continue;
        }
        if trimmed == "/exit" || trimmed == "/quit" {
            println!("Sampai jumpa!");
            break;
        }
        if trimmed == "/clear" {
            session.clear();
            println!("Riwayat percakapan dan filter direset.");
        } else if trimmed == "/help" {
            println!("Perintah: /mode <rag|gen|hybrid>, /filter <kbli2025|kbji2026|sdsn|msind|sirusa|off>, /clear, /exit");
            println!("Contoh  : 'halo, siapa nama kamu?', 'apa itu TPT?', 'hitung pertumbuhan dari 100 ke 115'");
        } else if let Some(arg) = trimmed.strip_prefix("/mode") {
            let val = arg.trim();
            if let Some(m) = ChatMode::from_str(val) {
                if (m == ChatMode::Gen || m == ChatMode::Hybrid) && gen_bundle.is_none() {
                    println!("Peringatan: --model belum dimuat; fallback tetap memakai RAG untuk mode hybrid.");
                }
                active_mode = m;
                println!("Mode chat aktif: {}", active_mode.as_str());
            } else {
                println!("Mode tidak valid. Gunakan: /mode rag | /mode gen | /mode hybrid");
            }
        } else if let Some(arg) = trimmed.strip_prefix("/filter") {
            let val = arg.trim();
            if val.is_empty() || val.eq_ignore_ascii_case("off") {
                session.set_scheme_filter(None);
                println!("Filter skema dimatikan.");
            } else {
                session.set_scheme_filter(Some(val.to_string()));
                println!("Filter skema aktif: {val}");
            }
        } else {
            let resp = handle_turn(
                active_mode,
                &engine,
                &mut session,
                gen_bundle.as_ref(),
                &gen_cfg,
                &mut rng,
                trimmed,
            );
            print_turn("Allstats", trimmed, &resp);
        }
        print!("\nAnda > ");
        let _ = stdout.flush();
    }
}
