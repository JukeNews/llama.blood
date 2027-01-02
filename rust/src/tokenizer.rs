use crate::gguf::GgufFile;
use std::collections::{HashMap, HashSet};

const TYPE_NORMAL: u32 = 1;
const TYPE_CONTROL: u32 = 3;
const TYPE_USER_DEFINED: u32 = 4;

#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub vocab: Vec<Vec<u8>>,
    pub token_to_id: HashMap<Vec<u8>, u32>,
    pub merges: HashMap<(Vec<u8>, Vec<u8>), usize>,
    pub special: Vec<(String, u32)>,
    pub bos: u32,
    pub eos: u32,
    pub add_bos: bool,
    pub eog: HashSet<u32>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens_arr = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "missing tokenizer.ggml.tokens in GGUF".to_string())?;

        let types_arr = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array());

        let byte_decoder = gpt2_unicode_to_byte();
        let mut vocab = Vec::with_capacity(tokens_arr.len());
        let mut token_to_id = HashMap::with_capacity(tokens_arr.len());
        let mut special = Vec::new();

        for (id, val) in tokens_arr.iter().enumerate() {
            let s = val.as_str().unwrap_or("");
            let ttype = types_arr
                .and_then(|arr| arr.get(id))
                .and_then(|v| v.as_u32())
                .unwrap_or(TYPE_NORMAL);

            let raw_bytes = if ttype == TYPE_CONTROL || ttype == TYPE_USER_DEFINED {
                special.push((s.to_string(), id as u32));
                s.as_bytes().to_vec()
            } else {
                decode_gpt2_token_bytes(s, &byte_decoder)
            };

            if ttype == TYPE_NORMAL {
                token_to_id.entry(raw_bytes.clone()).or_insert(id as u32);
            }
            vocab.push(raw_bytes);
        }

        // Longest special token first so overlapping special tokens match greedily.
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        if let Some(merge_arr) = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
        {
            for (rank, entry) in merge_arr.iter().enumerate() {
                if let Some(s) = entry.as_str() {
                    if let Some((a, b)) = s.split_once(' ') {
                        let ab = decode_gpt2_token_bytes(a, &byte_decoder);
                        let bb = decode_gpt2_token_bytes(b, &byte_decoder);
                        merges.insert((ab, bb), rank);
                    }
                }
            }
        }

        let bos = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);
        let eos = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);
        let add_bos = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let mut eog = HashSet::new();
        eog.insert(eos);
        for (text, id) in &special {
            if matches!(
                text.as_str(),
                "<|eot_id|>" | "<|end_of_text|>" | "<|im_end|>" | "<|endoftext|>"
            ) {
                eog.insert(*id);
            }
        }

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special,
            bos,
            eos,
            add_bos,
            eog,
        })
    }

    pub fn is_eog(&self, token: u32) -> bool {
        self.eog.contains(&token)
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos {
            out.push(self.bos);
        }
        let mut pos = 0usize;
        while pos < text.len() {
            // Check special tokens first
            if let Some((sp_len, sp_id)) = self.match_special(&text[pos..]) {
                out.push(sp_id);
                pos += sp_len;
                continue;
            }
            // Find next special token boundary
            let next_sp = self.next_special_offset(&text[pos..]).unwrap_or(text.len() - pos);
            let chunk = &text[pos..pos + next_sp];
            self.encode_bpe_bytes(chunk.as_bytes(), &mut out);
            pos += next_sp;
        }
        out
    }

    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in tokens {
            if let Some(tok) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(tok);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode_token(&self, id: u32) -> String {
        self.vocab
            .get(id as usize)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }

    fn match_special(&self, s: &str) -> Option<(usize, u32)> {
        for (sp, id) in &self.special {
            if !sp.is_empty() && s.starts_with(sp.as_str()) {
                return Some((sp.len(), *id));
            }
        }
        None
    }

    fn next_special_offset(&self, s: &str) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (sp, _) in &self.special {
            if sp.is_empty() {
                continue;
            }
            if let Some(idx) = s.find(sp.as_str()) {
                if idx > 0 {
                    best = Some(best.map_or(idx, |b| b.min(idx)));
                }
            }
        }
        best
    }

    fn encode_bpe_bytes(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if bytes.is_empty() {
            return;
        }
        let mut parts: Vec<Vec<u8>> = bytes.iter().map(|&b| vec![b]).collect();
        loop {
            if parts.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..parts.len() - 1 {
                let rank = if !self.merges.is_empty() {
                    self.merges
                        .get(&(parts[i].clone(), parts[i + 1].clone()))
                        .copied()
                } else {
                    let mut merged = Vec::with_capacity(parts[i].len() + parts[i + 1].len());
                    merged.extend_from_slice(&parts[i]);
                    merged.extend_from_slice(&parts[i + 1]);
                    self.token_to_id.get(&merged).map(|&id| id as usize)
                };
                if let Some(r) = rank {
                    if r < best_rank {
                        best_rank = r;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let right = parts.remove(idx + 1);
            parts[idx].extend_from_slice(&right);
        }

        for part in parts {
            if let Some(&id) = self.token_to_id.get(&part) {
                out.push(id);
            } else {
                // Fallback: emit single bytes if present
                for &b in &part {
                    if let Some(&id) = self.token_to_id.get(&vec![b]) {
                        out.push(id);
                    }
                }
            }
        }
    }
}

/// Format a user prompt using Llama 3 or Qwen3 chat templates (mirroring src/chat.blood).
pub fn format_chat(arch: &str, system: Option<&str>, user: &str) -> String {
    if arch.starts_with("qwen") {
        let mut s = String::new();
        if let Some(sys) = system {
            s.push_str(&format!("<|im_start|>system
{sys}<|im_end|>
"));
        }
        s.push_str(&format!(
            "<|im_start|>user
{user}<|im_end|>
<|im_start|>assistant
"
        ));
        s
    } else {
        let mut s = String::from("<|begin_of_text|>");
        if let Some(sys) = system {
            s.push_str(&format!(
                "<|start_header_id|>system<|end_header_id|>

{sys}<|eot_id|>"
            ));
        }
        s.push_str(&format!(
            "<|start_header_id|>user<|end_header_id|>

{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"
        ));
        s
    }
}

fn gpt2_unicode_to_byte() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = Vec::new();
    for b in 33..=126 {
        bs.push(b);
    }
    for b in 161..=172 {
        bs.push(b);
    }
    for b in 174..=255 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0..=255u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c) {
            map.insert(ch, b as u8);
        }
    }
    map
}

fn decode_gpt2_token_bytes(token: &str, map: &HashMap<char, u8>) -> Vec<u8> {
    let mut out = Vec::with_capacity(token.len());
    for ch in token.chars() {
        if let Some(&b) = map.get(&ch) {
            out.push(b);
        } else {
            let mut buf = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufWriter, MetadataValue};

    #[test]
    fn bpe_encode_decode_with_merges_and_special_tokens() {
        let mut w = GgufWriter::new();
        let tokens = vec![
            MetadataValue::String("<|begin_of_text|>".into()),
            MetadataValue::String("<|eot_id|>".into()),
            MetadataValue::String("h".into()),
            MetadataValue::String("i".into()),
            MetadataValue::String("!".into()),
            MetadataValue::String("hi".into()),
        ];
        let types = vec![
            MetadataValue::U32(3),
            MetadataValue::U32(3),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
            MetadataValue::U32(1),
        ];
        let merges = vec![MetadataValue::String("h i".into())];
        w.add_kv("tokenizer.ggml.tokens", MetadataValue::Array(tokens));
        w.add_kv("tokenizer.ggml.token_type", MetadataValue::Array(types));
        w.add_kv("tokenizer.ggml.merges", MetadataValue::Array(merges));
        w.add_kv("tokenizer.ggml.bos_token_id", MetadataValue::U32(0));
        w.add_kv("tokenizer.ggml.eos_token_id", MetadataValue::U32(1));
        w.add_kv("tokenizer.ggml.add_bos_token", MetadataValue::Bool(true));

        let gguf = GgufFile::from_bytes(w.finish()).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();
        let ids = tok.encode("hi!<|eot_id|>", true);
        assert_eq!(ids, vec![0, 5, 4, 1]);
        assert!(tok.is_eog(1));
        assert_eq!(tok.decode(&[5, 4]), "hi!");
    }
}
