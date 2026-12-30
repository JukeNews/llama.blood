#!/usr/bin/env python3
"""Generate an original, deterministic *untrained* Llama-shaped GGUF v3.
No downloaded files, no model dependencies. All weights are synthetic; format is
F16, Q8_0 or Q4_0 with exactly equivalent decoded matrix values in the three files.
This fixture exercises real parser/transformer kernels, not language quality.
"""
import argparse
import hashlib
import struct
from pathlib import Path

E, FF, HEAD, HEADS, KV, LAYERS, VOCAB, CTX = 256, 512, 128, 2, 1, 2, 288, 1024
ALIGN = 32

def u32(x): return struct.pack("<I", x)
def u64(x): return struct.pack("<Q", x)
def string(s):
    raw = s.encode("utf-8")
    return u64(len(raw)) + raw

def gpt_byte(b):
    if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255: return chr(b)
    index = b if b < 33 else (b - 127 + 33 if b < 161 else 67)
    return chr(256 + index)

def metadata():
    tokens = [gpt_byte(i) for i in range(256)] + ["<|begin_of_text|>", "<|end_of_text|>"] + [
        f"<unused-{i}>" for i in range(258, VOCAB)]
    types = [1]*256 + [3,3] + [5]*(VOCAB-258)
    kv = [
        ("general.architecture",8,string("llama")),
        ("general.name",8,string("Synthetic CPU Graph Fixture v1")),
        ("general.alignment",4,u32(ALIGN)),
        ("llama.block_count",4,u32(LAYERS)),
        ("llama.embedding_length",4,u32(E)),
        ("llama.feed_forward_length",4,u32(FF)),
        ("llama.attention.head_count",4,u32(HEADS)),
        ("llama.attention.head_count_kv",4,u32(KV)),
        ("llama.attention.key_length",4,u32(HEAD)),
        ("llama.attention.value_length",4,u32(HEAD)),
        ("llama.context_length",4,u32(CTX)),
        ("llama.vocab_size",4,u32(VOCAB)),
        ("llama.rope.freq_base",6,struct.pack("<f",10000.0)),
        ("llama.rope.dimension_count",4,u32(HEAD)),
        ("llama.attention.layer_norm_rms_epsilon",6,struct.pack("<f",1e-5)),
        ("tokenizer.ggml.model",8,string("gpt2")),
        ("tokenizer.ggml.pre",8,string("llama-bpe")),
        ("tokenizer.ggml.tokens",9,u32(8)+u64(VOCAB)+b"".join(map(string,tokens))),
        ("tokenizer.ggml.token_type",9,u32(5)+u64(VOCAB)+struct.pack("<"+"i"*VOCAB,*types)),
        ("tokenizer.ggml.merges",9,u32(8)+u64(0)),
        ("tokenizer.ggml.bos_token_id",4,u32(256)),
        ("tokenizer.ggml.eos_token_id",4,u32(257)),
        ("tokenizer.ggml.add_bos_token",7,b"\x01"),
        ("tokenizer.ggml.add_eos_token",7,b"\x00"),
    ]
    return len(kv), b"".join(string(k)+u32(t)+value for k,t,value in kv)

def shapes():
    yield "token_embd.weight", (E,VOCAB)
    yield "output_norm.weight", (E,)
    yield "output.weight", (E,VOCAB)
    yield "rope_freqs.weight", (HEAD//2,)
    for i in range(LAYERS):
        p = f"blk.{i}."
        for name,d in [
          ("attn_norm",(E,)),("attn_q",(E,HEADS*HEAD)),("attn_k",(E,KV*HEAD)),
          ("attn_v",(E,KV*HEAD)),("attn_output",(HEADS*HEAD,E)),("ffn_norm",(E,)),
          ("ffn_gate",(E,FF)),("ffn_up",(E,FF)),("ffn_down",(FF,E))]:
            yield p+name+".weight",d

def payload(name, shape, kind):
    n = shape[0] if len(shape)==1 else shape[0]*shape[1]
    rng = hashlib.shake_256(("llama-blood-synthetic-graph/v1/"+name).encode()).digest(n)
    if len(shape)==1:
        values = [1.0]*n if name=="rope_freqs.weight" else [1.0 + ((x%9)-4)/128 for x in rng]
        return 0, struct.pack("<"+"f"*n,*values)
    q = [x%15-7 for x in rng]
    # Unused padding/control outputs are not intentionally boosted. Matrices use
    # binary-exact 1/128 scales, so decoded F16/Q4/Q8 differ by zero at input.
    if kind=="f16": return 1, struct.pack("<"+"e"*n,*(x/128 for x in q))
    data=bytearray()
    for at in range(0,n,32):
        block=q[at:at+32]
        assert len(block)==32
        data.extend(struct.pack("<e",1/128))
        if kind=="q8_0": data.extend(struct.pack("<32b",*block))
        elif kind=="q4_0":
            data.extend(bytes((block[j]+8)|((block[j+16]+8)<<4) for j in range(16)))
        else: raise ValueError(kind)
    return (8 if kind=="q8_0" else 2),bytes(data)

def build(kind):
    n_kv, kv = metadata()
    table, data, n_tensor = bytearray(),bytearray(),0
    for name,shape in shapes():
        ty, raw = payload(name, shape, kind)
        table.extend(string(name)+u32(len(shape))+b"".join(u64(x) for x in shape)+u32(ty)+u64(len(data)))
        data.extend(raw); data.extend(b"\0"*((-len(data))%ALIGN)); n_tensor+=1
    h=b"GGUF"+u32(3)+u64(n_tensor)+u64(n_kv)+kv+table
    return h+b"\0"*((-len(h))%ALIGN)+data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format",choices=["f16","q8_0","q4_0"],required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    data=build(a.format)
    with a.output.open("xb") as f:f.write(data)
    print(f"{a.output.name}: {len(data)} bytes sha256={hashlib.sha256(data).hexdigest()}")
if __name__=="__main__":main()
