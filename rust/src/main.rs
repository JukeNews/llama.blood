use llama_blood_rs::gguf::GgufFile;
use llama_blood_rs::model::{LlamaModel, ModelConfig};
use llama_blood_rs::sampler::SamplerConfig;
use llama_blood_rs::tokenizer::Tokenizer;
use std::env;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return;
    }

    match args[0].as_str() {
        "info" => {
            let Some(path) = args.get(1) else {
                eprintln!("usage: llama-blood-rs info <model.gguf>");
                std::process::exit(1);
            };
            let gguf = GgufFile::open(&PathBuf::from(path)).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let cfg = ModelConfig::from_gguf(&gguf).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            println!("GGUF v{} ({} tensors, {} metadata keys)", gguf.version, gguf.tensors.len(), gguf.metadata.len());
            println!("arch={} vocab={} dim={} layers={} heads={}/{} hidden={} ctx={}",
                cfg.arch, cfg.vocab_size, cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.hidden_dim, cfg.max_seq_len);
        }
        "tokenize" => {
            if args.len() < 3 {
                eprintln!("usage: llama-blood-rs tokenize <model.gguf> <text>");
                std::process::exit(1);
            }
            let gguf = GgufFile::open(&PathBuf::from(&args[1])).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let tok = Tokenizer::from_gguf(&gguf).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let text = args[2..].join(" ");
            let ids = tok.encode(&text, true);
            println!("tokens ({}): {:?}", ids.len(), ids);
            println!("decoded: {:?}", tok.decode(&ids));
        }
        "generate" => {
            let Some(path) = args.get(1) else {
                eprintln!("usage: llama-blood-rs generate <model.gguf> --prompt <text> [--max-tokens N] [--temp T]");
                std::process::exit(1);
            };
            let mut prompt = String::from("Hello");
            let mut max_tokens = 32usize;
            let mut cfg = SamplerConfig::default();
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--prompt" | "-p" if i + 1 < args.len() => {
                        prompt = args[i + 1].clone();
                        i += 2;
                    }
                    "--max-tokens" | "-n" if i + 1 < args.len() => {
                        max_tokens = args[i + 1].parse().unwrap_or(32);
                        i += 2;
                    }
                    "--temp" if i + 1 < args.len() => {
                        cfg.temperature = args[i + 1].parse().unwrap_or(0.0);
                        i += 2;
                    }
                    "--top-k" if i + 1 < args.len() => {
                        cfg.top_k = args[i + 1].parse().unwrap_or(40);
                        i += 2;
                    }
                    "--top-p" if i + 1 < args.len() => {
                        cfg.top_p = args[i + 1].parse().unwrap_or(0.95);
                        i += 2;
                    }
                    "--seed" if i + 1 < args.len() => {
                        cfg.seed = args[i + 1].parse().unwrap_or(42);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            let gguf = GgufFile::open(&PathBuf::from(path)).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let tok = Tokenizer::from_gguf(&gguf).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            let model = LlamaModel::from_gguf(&gguf).unwrap_or_else(|e| {
                eprintln!("error: {e}");
                std::process::exit(1);
            });
            match model.generate(&tok, &prompt, max_tokens, cfg) {
                Ok((ids, text)) => {
                    println!("{text}");
                    eprintln!("[generated {} tokens]", ids.len());
                }
                Err(e) => {
                    eprintln!("inference error: {e}");
                    std::process::exit(1);
                }
            }
        }
        _ => print_usage(),
    }
}

fn print_usage() {
    println!("llama-blood-rs — Pure-Rust port of llama.blood core");
    println!("Commands:");
    println!("  info <model.gguf>                          Print GGUF metadata and model architecture");
    println!("  tokenize <model.gguf> <text>               Encode and decode text with the GGUF BPE tokenizer");
    println!("  generate <model.gguf> --prompt <text> ...  Run CPU transformer inference with KV cache");
}
