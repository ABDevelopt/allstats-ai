use allstats_ai::datasets::{load_jsonl, OntologyRecord};
use allstats_ai::embedding::Bm25Index;
use allstats_ai::llm::{verify_citations, ChatSession, StatisticalRagEngine};
use allstats_ai::tokenizer::BpeTokenizer;
use allstats_ai::transformer::TransformerEncoder;
use std::collections::HashSet;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

fn load_full_corpus() -> Vec<OntologyRecord> {
    let mut all = Vec::new();
    for path in [
        "data/processed/allstats_v0.1/train.jsonl",
        "data/processed/allstats_v0.1/validation.jsonl",
        "data/processed/allstats_v0.1/test.jsonl",
    ] {
        let p = Path::new(path);
        if p.exists() {
            all.extend(load_jsonl(p).expect("valid processed jsonl"));
        }
    }
    if all.is_empty() {
        eprintln!("Error: no processed corpus found under data/processed/allstats_v0.1/. Run build_corpus first.");
        std::process::exit(1);
    }
    all
}

fn print_turn(turn_label: &str, query: &str, resp: &allstats_ai::llm::RagResponse) {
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut demo_mode = false;
    let mut interactive_mode = false;
    let mut init_scheme: Option<String> = None;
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
    let bpe_path = Path::new("checkpoints/bpe_v0.1.json");
    let dense_bundle = if enc_path.exists() && bpe_path.exists() {
        let (enc, _) = TransformerEncoder::load_checkpoint(enc_path).unwrap();
        let tok = BpeTokenizer::load_from_file(bpe_path).unwrap();
        Some((enc, tok))
    } else {
        None
    };

    let engine = StatisticalRagEngine::new(&bm25, dense_bundle.as_ref().map(|(e, t)| (e, t)), 2026);
    let mut session = ChatSession::new();
    if init_scheme.is_some() {
        session.set_scheme_filter(init_scheme.clone());
    }

    println!(
        "Allstats Chat siap ({} dokumen resmi, mode={}, init={:.2} ms)",
        bm25.len(),
        if dense_bundle.is_some() {
            "Hybrid RAG + Tools"
        } else {
            "BM25 RAG + Tools"
        },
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
        let resp = session.ask(&engine, &q);
        let valid: HashSet<String> = resp.citations.iter().cloned().collect();
        verify_citations(&resp.answer, &valid).expect("all citations must be valid");
        print_turn("Single", &q, &resp);
        return;
    }

    println!("Ketik pertanyaan statistik, /filter <skema|off>, /clear, /help, atau /exit.");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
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
            println!("Perintah: /filter <kbli2025|kbji2026|sdsn|msind|sirusa|off>, /clear, /exit");
            println!("Contoh  : 'apa itu TPT?', 'hitung pertumbuhan dari 100 ke 115', 'buat laporan singkat inflasi'");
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
            let resp = session.ask(&engine, trimmed);
            print_turn("Allstats", trimmed, &resp);
        }
        print!("\nAnda > ");
        let _ = stdout.flush();
    }
}
