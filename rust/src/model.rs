use crate::gguf::GgufFile;
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
            .to_string();
        let get_usize = |suffix: &str| -> Option<usize> {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(|v| v.as_usize())
        };
        let get_f32 = |suffix: &str| -> Option<f32> {
            gguf.metadata
                .get(&format!("{arch}.{suffix}"))
                .and_then(|v| v.as_f32())
        };

        let dim = get_usize("embedding_length")
            .ok_or_else(|| format!("missing {arch}.embedding_length"))?;
        let n_layers =
            get_usize("block_count").ok_or_else(|| format!("missing {arch}.block_count"))?;
        let n_heads = get_usize("attention.head_count")
            .ok_or_else(|| format!("missing {arch}.attention.head_count"))?;
        let n_kv_heads = get_usize("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = get_usize("attention.key_length").unwrap_or(dim / n_heads);
        let hidden_dim = get_usize("feed_forward_length")
            .ok_or_else(|| format!("missing {arch}.feed_forward_length"))?;
        let max_seq_len = get_usize("context_length").unwrap_or(2048);
        let rope_theta = get_f32("rope.freq_base").unwrap_or(10_000.0);
        let rms_norm_eps = get_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-5);

        let vocab_size = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .or_else(|| {
                gguf.tensors
                    .get("token_embd.weight")
                    .and_then(|t| t.dims.get(1).map(|&d| d as usize))
            })
            .ok_or_else(|| "unable to determine vocab_size".to_string())?;

        Ok(Self {
            arch,
            vocab_size,
            dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            hidden_dim,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
        })
    }
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ffn_norm: Vec<f32>,
    w_gate: Vec<f32>,
    w_up: Vec<f32>,
    w_down: Vec<f32>,
}

pub struct KvCache {
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    kv_dim: usize,
    max_seq_len: usize,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig, max_seq_len: usize) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let len = max_seq_len * kv_dim;
        Self {
            k: (0..cfg.n_layers).map(|_| vec![0.0; len]).collect(),
            v: (0..cfg.n_layers).map(|_| vec![0.0; len]).collect(),
            kv_dim,
            max_seq_len,
        }
    }
}

pub struct LlamaModel {
    pub config: ModelConfig,
    token_embd: Vec<f32>,
    layers: Vec<LayerWeights>,
    output_norm: Vec<f32>,
    output_weight: Vec<f32>,
}

impl LlamaModel {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let config = ModelConfig::from_gguf(gguf)?;
        let token_embd = gguf.load_tensor_f32("token_embd.weight")?;
        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            layers.push(LayerWeights {
                attn_norm: gguf.load_tensor_f32(&format!("blk.{i}.attn_norm.weight"))?,
                wq: gguf.load_tensor_f32(&format!("blk.{i}.attn_q.weight"))?,
                wk: gguf.load_tensor_f32(&format!("blk.{i}.attn_k.weight"))?,
                wv: gguf.load_tensor_f32(&format!("blk.{i}.attn_v.weight"))?,
                wo: gguf.load_tensor_f32(&format!("blk.{i}.attn_output.weight"))?,
                ffn_norm: gguf.load_tensor_f32(&format!("blk.{i}.ffn_norm.weight"))?,
                w_gate: gguf.load_tensor_f32(&format!("blk.{i}.ffn_gate.weight"))?,
                w_up: gguf.load_tensor_f32(&format!("blk.{i}.ffn_up.weight"))?,
                w_down: gguf.load_tensor_f32(&format!("blk.{i}.ffn_down.weight"))?,
            });
        }
        let output_norm = gguf.load_tensor_f32("output_norm.weight")?;
        let output_weight = if gguf.tensors.contains_key("output.weight") {
            gguf.load_tensor_f32("output.weight")?
        } else {
            token_embd.clone()
        };

        Ok(Self {
            config,
            token_embd,
            layers,
            output_norm,
            output_weight,
        })
    }

    pub fn forward_token(
        &self,
        kv: &mut KvCache,
        token: u32,
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        if pos >= kv.max_seq_len {
            return Err(format!("position {pos} exceeds KV cache length {}", kv.max_seq_len));
        }
        let tok = token as usize;
        if tok >= cfg.vocab_size {
            return Err(format!("token {tok} out of vocab range {}", cfg.vocab_size));
        }

        let dim = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let heads_per_kv = (cfg.n_heads / cfg.n_kv_heads).max(1);

        let mut x = self.token_embd[tok * dim..(tok + 1) * dim].to_vec();
        let mut xb = vec![0.0f32; dim];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut proj = vec![0.0f32; dim];
        let mut gate = vec![0.0f32; cfg.hidden_dim];
        let mut up = vec![0.0f32; cfg.hidden_dim];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rmsnorm(&mut xb, &x, &layer.attn_norm, cfg.rms_norm_eps);
            matvec(&mut q, &layer.wq, &xb, q_dim, dim);
            matvec(&mut k, &layer.wk, &xb, kv_dim, dim);
            matvec(&mut v, &layer.wv, &xb, kv_dim, dim);

            apply_rope(&mut q, cfg.n_heads, cfg.head_dim, pos, cfg.rope_theta);
            apply_rope(&mut k, cfg.n_kv_heads, cfg.head_dim, pos, cfg.rope_theta);

            let kv_off = pos * kv.kv_dim;
            kv.k[layer_idx][kv_off..kv_off + kv_dim].copy_from_slice(&k);
            kv.v[layer_idx][kv_off..kv_off + kv_dim].copy_from_slice(&v);

            // Grouped Query Attention
            let scale = 1.0 / (cfg.head_dim as f32).sqrt();
            for h in 0..cfg.n_heads {
                let qh = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                let kvh = h / heads_per_kv;
                let mut scores = vec![0.0f32; pos + 1];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let kh_off = t * kv.kv_dim + kvh * cfg.head_dim;
                    let kh = &kv.k[layer_idx][kh_off..kh_off + cfg.head_dim];
                    let s = dot(qh, kh) * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let out_h = &mut attn_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
                out_h.fill(0.0);
                for (t, &w) in scores.iter().enumerate() {
                    let prob = w / sum_exp;
                    let vh_off = t * kv.kv_dim + kvh * cfg.head_dim;
                    let vh = &kv.v[layer_idx][vh_off..vh_off + cfg.head_dim];
                    for d in 0..cfg.head_dim {
                        out_h[d] += prob * vh[d];
                    }
                }
            }

            matvec(&mut proj, &layer.wo, &attn_out, dim, q_dim);
            for i in 0..dim {
                x[i] += proj[i];
            }

            // SwiGLU FFN
            rmsnorm(&mut xb, &x, &layer.ffn_norm, cfg.rms_norm_eps);
            matvec(&mut gate, &layer.w_gate, &xb, cfg.hidden_dim, dim);
            matvec(&mut up, &layer.w_up, &xb, cfg.hidden_dim, dim);
            for i in 0..cfg.hidden_dim {
                let g = gate[i];
                let silu = g / (1.0 + (-g).exp());
                gate[i] = silu * up[i];
            }
            matvec(&mut proj, &layer.w_down, &gate, dim, cfg.hidden_dim);
            for i in 0..dim {
                x[i] += proj[i];
            }
        }

        rmsnorm(&mut xb, &x, &self.output_norm, cfg.rms_norm_eps);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        matvec(&mut logits, &self.output_weight, &xb, cfg.vocab_size, dim);
        Ok(logits)
    }

    pub fn generate(
        &self,
        tokenizer: &Tokenizer,
        prompt: &str,
        max_new_tokens: usize,
        sampler_cfg: SamplerConfig,
    ) -> Result<(Vec<u32>, String), String> {
        let prompt_tokens = tokenizer.encode(prompt, true);
        if prompt_tokens.is_empty() {
            return Err("prompt encoded to 0 tokens".to_string());
        }
        let max_len = (prompt_tokens.len() + max_new_tokens).min(self.config.max_seq_len);
        let mut kv = KvCache::new(&self.config, max_len);
        let mut sampler = Sampler::new(sampler_cfg);
        let mut history = prompt_tokens.clone();

        // Prefill
        let mut logits = Vec::new();
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            logits = self.forward_token(&mut kv, tok, pos)?;
        }

        // Autoregressive decode
        let mut generated = Vec::new();
        let mut pos = prompt_tokens.len();
        for _ in 0..max_new_tokens {
            if pos >= max_len {
                break;
            }
            let next_tok = sampler.sample(&logits, &history);
            if tokenizer.is_eog(next_tok) {
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            logits = self.forward_token(&mut kv, next_tok, pos)?;
            pos += 1;
        }

        let text = tokenizer.decode(&generated);
        Ok((generated, text))
    }
}

fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * w[i];
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn matvec(out: &mut [f32], w: &[f32], x: &[f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = dot(row, x);
    }
}

fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in (0..head_dim).step_by(2) {
            let freq = 1.0 / theta.powf(i as f32 / head_dim as f32);
            let angle = pos as f32 * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let v0 = vec[base + i];
            let v1 = vec[base + i + 1];
            vec[base + i] = v0 * cos_a - v1 * sin_a;
            vec[base + i + 1] = v0 * sin_a + v1 * cos_a;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufWriter, MetadataValue};

    fn build_tiny_llama_gguf() -> Vec<u8> {
        let vocab = 8usize;
        let dim = 8usize;
        let n_layers = 2usize;
        let n_heads = 2usize;
        let n_kv_heads = 1usize; // exercises GQA
        let head_dim = 4usize;
        let hidden_dim = 12usize;

        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", MetadataValue::String("llama".into()));
        w.add_kv("llama.embedding_length", MetadataValue::U32(dim as u32));
        w.add_kv("llama.block_count", MetadataValue::U32(n_layers as u32));
        w.add_kv("llama.attention.head_count", MetadataValue::U32(n_heads as u32));
        w.add_kv("llama.attention.head_count_kv", MetadataValue::U32(n_kv_heads as u32));
        w.add_kv("llama.feed_forward_length", MetadataValue::U32(hidden_dim as u32));
        w.add_kv("llama.context_length", MetadataValue::U32(64));
        w.add_kv("llama.rope.freq_base", MetadataValue::F32(10_000.0));
        w.add_kv("llama.attention.layer_norm_rms_epsilon", MetadataValue::F32(1e-5));

        let tokens = vec![
            MetadataValue::String("<|begin_of_text|>".into()),
            MetadataValue::String("<|eot_id|>".into()),
            MetadataValue::String("a".into()),
            MetadataValue::String("b".into()),
            MetadataValue::String("c".into()),
            MetadataValue::String("d".into()),
            MetadataValue::String("ab".into()),
            MetadataValue::String("cd".into()),
        ];
        let types = vec![
            MetadataValue::U32(3),
            MetadataValue::U32(3),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
        ];
        w.add_kv("tokenizer.ggml.tokens", MetadataValue::Array(tokens));
        w.add_kv("tokenizer.ggml.token_type", MetadataValue::Array(types));
        w.add_kv("tokenizer.ggml.bos_token_id", MetadataValue::U32(0));
        w.add_kv("tokenizer.ggml.eos_token_id", MetadataValue::U32(1));
        w.add_kv("tokenizer.ggml.add_bos_token", MetadataValue::Bool(true));

        let det = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 31 + seed * 17) % 19) as f32 - 9.0) * 0.05)
                .collect()
        };

        w.add_tensor_f32("token_embd.weight", vec![dim as u64, vocab as u64], &det(vocab * dim, 1));
        for l in 0..n_layers {
            let s = l + 1;
            w.add_tensor_f32(format!("blk.{l}.attn_norm.weight"), vec![dim as u64], &vec![1.0; dim]);
            w.add_tensor_f32(format!("blk.{l}.attn_q.weight"), vec![dim as u64, (n_heads * head_dim) as u64], &det(n_heads * head_dim * dim, 10 * s));
            w.add_tensor_f32(format!("blk.{l}.attn_k.weight"), vec![dim as u64, (n_kv_heads * head_dim) as u64], &det(n_kv_heads * head_dim * dim, 11 * s));
            w.add_tensor_f32(format!("blk.{l}.attn_v.weight"), vec![dim as u64, (n_kv_heads * head_dim) as u64], &det(n_kv_heads * head_dim * dim, 12 * s));
            w.add_tensor_f32(format!("blk.{l}.attn_output.weight"), vec![(n_heads * head_dim) as u64, dim as u64], &det(dim * n_heads * head_dim, 13 * s));
            w.add_tensor_f32(format!("blk.{l}.ffn_norm.weight"), vec![dim as u64], &vec![1.0; dim]);
            w.add_tensor_f32(format!("blk.{l}.ffn_gate.weight"), vec![dim as u64, hidden_dim as u64], &det(hidden_dim * dim, 14 * s));
            w.add_tensor_f32(format!("blk.{l}.ffn_up.weight"), vec![dim as u64, hidden_dim as u64], &det(hidden_dim * dim, 15 * s));
            w.add_tensor_f32(format!("blk.{l}.ffn_down.weight"), vec![hidden_dim as u64, dim as u64], &det(dim * hidden_dim, 16 * s));
        }
        w.add_tensor_f32("output_norm.weight", vec![dim as u64], &vec![1.0; dim]);
        // Intentionally omit output.weight to verify tied embeddings fallback!
        w.finish()
    }

    #[test]
    fn end_to_end_gguf_load_tokenize_and_infer() {
        let bytes = build_tiny_llama_gguf();
        let gguf = GgufFile::from_bytes(bytes).expect("parse gguf");
        let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let model = LlamaModel::from_gguf(&gguf).expect("model");

        assert_eq!(model.config.n_layers, 2);
        assert_eq!(model.config.n_heads, 2);
        assert_eq!(model.config.n_kv_heads, 1);

        let (gen1, text1) = model
            .generate(&tok, "abcd", 6, SamplerConfig::default())
            .expect("generate 1");
        let (gen2, text2) = model
            .generate(&tok, "abcd", 6, SamplerConfig::default())
            .expect("generate 2");

        assert_eq!(gen1, gen2, "greedy generation must be deterministic");
        assert_eq!(text1, text2);
        assert!(!gen1.is_empty());
    }
}
