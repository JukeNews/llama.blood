#!/usr/bin/env python3
"""Independent GGUF parser and full-sequence CPU transformer oracle for tiny_gguf.py.
No generator import or model binaries. Numeric reference recomputes the entire
causal sequence each step (not incremental cache), using float64 arithmetic;
stored K/V are rounded to binary16 before attention, as in the actual engine.
Also support the unrounded full-precision K/V comparator separately.
"""
import argparse
import hashlib
import json
import math
import re
import struct
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from pathlib import Path

class FormatError(ValueError): pass
def require(ok, msg):
    if not ok: raise FormatError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()

class Reader:
    def __init__(self, b): self.b,self.p=b,0
    def take(self,n):
        require(0 <= n <= len(self.b)-self.p,"truncated header/data")
        p=self.p; self.p+=n; return self.b[p:self.p]
    def num(self,f): return struct.unpack("<"+f,self.take(struct.calcsize("<"+f)))[0]
    def string(self):
        n=self.num("Q")
        require(n <= 16_384,"oversized string")
        try:return self.take(n).decode("utf-8",errors="strict")
        except UnicodeDecodeError as e:raise FormatError("invalid string") from e
    def value(self,t,depth=0):
        if t==4:return self.num("I")
        if t==5:return self.num("i")
        if t==6:return self.num("f")
        if t==7:
            v=self.num("B");require(v in (0,1),"bad bool");return bool(v)
        if t==8:return self.string()
        if t==9 and depth==0:
            typ,n=self.num("I"),self.num("Q")
            require(n<=1024 and typ in (4,5,6,7,8),"bad array")
            return [self.value(typ,depth+1) for _ in range(n)]
        raise FormatError("unsupported field type")

def decode_tensor(raw, shape, ty):
    n=math.prod(shape)
    if ty in (0,1):
        a=np.frombuffer(raw,dtype="<f4" if ty==0 else "<f2")
    else:
        size={2:18,8:34}[ty]
        block=np.frombuffer(raw,dtype=np.uint8).reshape(-1,size)
        d=block[:,:2].copy().view("<f2").reshape(-1).astype(np.float32)
        if ty==2:
            q=block[:,2:]
            low=(q&15).astype(np.int16)-8
            high=(q>>4).astype(np.int16)-8
            v=np.concatenate((low,high),axis=1)
        else:v=block[:,2:].view(np.int8)
        a=(v*d[:,None]).reshape(-1)
    require(a.size==n,"bad tensor size")
    a=a.astype(np.float32).reshape(tuple(reversed(shape)))
    require(np.isfinite(a).all(),"nonfinite tensor")
    return a

class Model:
    def __init__(self,b):
        require(len(b)<=8*1024*1024,"fixture exceeds 8 MiB cap")
        self.raw=b
        r=Reader(b)
        require(r.take(4)==b"GGUF" and r.num("I")==3,"not GGUF v3")
        nt,nkv=r.num("Q"),r.num("Q")
        require(1<=nt<=128 and 1<=nkv<=64,"bad table counts")
        m={}
        for i in range(nkv):
            key,ty=r.string(),r.num("I")
            require(key not in m,"duplicate key");m[key]=r.value(ty)
        require(m.get("general.architecture")=="llama","architecture")
        require(m.get("general.alignment")==32,"alignment")
        for k,v in {"block_count":2,"embedding_length":256,"feed_forward_length":512,
                    "attention.head_count":2,"attention.head_count_kv":1,
                    "attention.key_length":128,"attention.value_length":128,
                    "context_length":1024,"vocab_size":288,"rope.dimension_count":128}.items():
            require(m.get("llama."+k)==v, "bad fixture "+k)
        require(m.get("llama.rope.freq_base")==10000.0 and abs(m.get("llama.attention.layer_norm_rms_epsilon",0)-1e-5)<1e-10,"rope/norm metadata")
        require(m.get("tokenizer.ggml.model")=="gpt2" and m.get("tokenizer.ggml.pre")=="llama-bpe","tokenizer")
        require(m.get("tokenizer.ggml.merges")==[] and m.get("tokenizer.ggml.add_bos_token") is True,"byte tokenizer")
        vocab,types=m.get("tokenizer.ggml.tokens",[]),m.get("tokenizer.ggml.token_type",[])
        require(len(vocab)==288 and types==[1]*256+[3,3]+[5]*30,"vocab shape and kinds")
        plain=set(range(33,127))|set(range(161,173))|set(range(174,256))
        c=256
        reverse={}
        for x in range(256):
            if x in plain: reverse[chr(x)]=x
            else: reverse[chr(c)]=x;c+=1
        require([reverse.get(v,-1) for v in vocab[:256]]==list(range(256)),"GPT2 byte alphabet")
        require(m.get("tokenizer.ggml.bos_token_id")==256 and m.get("tokenizer.ggml.eos_token_id")==257,"special IDs")
        self.m,self.vocab=m,vocab
        t={}
        for _ in range(nt):
            name,nd=r.string(),r.num("I")
            require(name not in t and nd in (1,2),"bad tensor record")
            shape=tuple(r.num("Q") for i in range(nd))
            ty,off=r.num("I"),r.num("Q")
            require(all(0<d<=1024 for d in shape) and ty in (0,1,2,8) and off%32==0,"tensor shape/type/alignment")
            if ty in (2,8):require(shape[0]%32==0,"bad quant blocks")
            n=math.prod(shape);length=n*(4 if ty==0 else 2) if ty in (0,1) else n//32*(18 if ty==2 else 34)
            t[name]=(shape,ty,off,length)
        data_off=(r.p+31)//32*32
        require(not any(b[r.p:data_off]),"non-zero header padding")
        expected={"token_embd.weight":(256,288),"output.weight":(256,288),
                  "output_norm.weight":(256,),"rope_freqs.weight":(64,)}
        for layer in range(2):
            for name,dims in {"attn_norm":(256,),"attn_q":(256,256),"attn_k":(256,128),
               "attn_v":(256,128),"attn_output":(256,256),"ffn_norm":(256,),
               "ffn_gate":(256,512),"ffn_up":(256,512),"ffn_down":(512,256)}.items():
                expected[f"blk.{layer}.{name}.weight"]=dims
        require(set(t)==set(expected),"missing/extra tensor")
        w={};cursor=0
        for name,(shape,ty,off,n) in sorted(t.items(),key=lambda x:x[1][2]):
            require(shape==expected[name] and ((len(shape)==1 and ty==0) or (len(shape)==2 and ty in (1,2,8))),"bad tensor schema "+name)
            require(cursor<=off and data_off+off+n<=len(b),"overlap/truncation")
            require(not any(b[data_off+cursor:data_off+off]),"non-zero tensor padding")
            w[name]=decode_tensor(b[data_off+off:data_off+off+n],shape,ty)
            cursor=off+n
        tail=b[data_off+cursor:]
        require(len(tail)<32 and not any(tail),"trailing data")
        require(np.array_equal(w["rope_freqs.weight"],np.ones(64,dtype=np.float32)),"rope divisor")
        self.w,self.t,self.data_off=w,t,data_off
        self.digest=sha(b"".join(k.encode()+b"\0"+w[k].astype("<f4").tobytes() for k in sorted(w)))
    def ids(self,text):
        return [256]+list(text.encode("utf-8"))

def rms(x,w,eps):
    return x*w/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+eps)

def rotate(x,angles):
    x=x.copy()
    a,b=x[...,::2].copy(),x[...,1::2].copy()
    x[...,::2]=a*np.cos(angles)-b*np.sin(angles)
    x[...,1::2]=a*np.sin(angles)+b*np.cos(angles)
    return x

def forward(model, ids, half_kv=True):
    require(len(ids)>0 and len(ids)<=1024 and min(ids)>=0 and max(ids)<288,"oracle ids out of range")
    w={k:v.astype(np.float64,copy=False) for k,v in model.w.items()}
    x=w["token_embd.weight"][ids]
    n=len(ids)
    angles=np.arange(n)[:,None,None] * (10000.0**(-np.arange(64)[None,None,:]*2/128))
    causal=np.arange(n)[:,None]>=np.arange(n)[None,:]
    hidden=[]
    for l in range(2):
        p=f"blk.{l}."
        norm=lambda name: w[p+name+".weight"]
        h=rms(x,norm("attn_norm"),model.m["llama.attention.layer_norm_rms_epsilon"])
        q=rotate((h@norm("attn_q").T).reshape(n,2,128),angles)
        k=rotate((h@norm("attn_k").T).reshape(n,1,128),angles)
        v=(h@norm("attn_v").T).reshape(n,1,128)
        if half_kv:k=k.astype(np.float16).astype(np.float64);v=v.astype(np.float16).astype(np.float64)
        k=np.repeat(k,2,axis=1);v=np.repeat(v,2,axis=1)
        # [heads, query positions, key positions], explicit causal masking.
        z=np.einsum("ihd,jhd->hij",q,k)/math.sqrt(128)
        z=np.where(causal[None,:,:],z,-np.inf)
        prob=np.exp(z-z.max(-1,keepdims=True));prob/=prob.sum(-1,keepdims=True)
        att=np.einsum("hij,jhd->ihd",prob,v).reshape(n,256)
        x=x+att@norm("attn_output").T
        h=rms(x,norm("ffn_norm"),model.m["llama.attention.layer_norm_rms_epsilon"])
        gate=h@norm("ffn_gate").T
        x=x+((gate/(1+np.exp(-gate)))*(h@norm("ffn_up").T))@norm("ffn_down").T
        hidden.append(x)
    logits=rms(x[-1],w["output_norm.weight"],model.m["llama.attention.layer_norm_rms_epsilon"])@w["output.weight"].T
    require(np.isfinite(logits).all() and all(np.isfinite(q).all() for q in hidden),"non-finite computation")
    return hidden,logits

def logprob(x):
    y=x-x.max()
    return y-np.log(np.exp(y).sum())

def greedy(m,text,n):
    ids=m.ids(text)
    want=[];gaps=[];fp32_diffs=[]
    for i in range(n):
        hidden,logits=forward(m,ids+want,True)
        _,full=forward(m,ids+want,False)
        fp32_diffs.append(float(np.max(np.abs(logprob(logits)-logprob(full)))))
        logits=logits.copy();logits[257]=-np.inf
        order=np.argsort(-logits,kind="stable")
        want.append(int(order[0]))
        gaps.append(float(logits[order[0]]-logits[order[1]]))
    return want,gaps,fp32_diffs

def report(models):
    primary=models[0]
    require(all(m.digest==primary.digest for m in models),"formats decode differently")
    # Distinct prefix/same final byte reveals context dependence. Include Unicode
    # to verify UTF-8 tokenizer bytes, single-token BOS empty prefill, and prefill
    # crossing exactly one 512-token chunk (514 prompt IDs, 513 prefill IDs).
    prompts=[("multi_a","ABCD1 zebra.",8),("multi_b","WXYZ8 zebra.",8),
             ("unicode","música 幽 6",8),("empty","",4),("chunk_cross","abc "*128+"x",2)]
    cases=[]
    for name,text,n in prompts:
        ids=primary.ids(text)
        hs,lg=forward(primary,ids,True)
        hf,lf=forward(primary,ids,False)
        full_delta=float(np.max(np.abs(logprob(lg)-logprob(lf))))
        want,gaps,diffs=greedy(primary,text,n)
        require(min(gaps)>0.03, "fixture oracle top-1 margin too small: "+name)
        cases.append({"id":name,"prompt":text,"ids":ids,"prefill_tokens":len(ids)-1,
            "new_tokens":want,"min_top_gap":min(gaps),"float64_vs_halfkv_max_logprob":max([full_delta]+diffs),
            "ref_hidden0_shape":list(hs[0].shape),"ref_logits_shape":list(lg.shape)})
    # Full logits must not forget prefix order; model bytes and shape known.
    _,a=forward(primary,primary.ids(prompts[0][1]));_,b=forward(primary,primary.ids(prompts[1][1]))
    prefix_delta=float(np.max(np.abs(logprob(a)-logprob(b))))
    require(prefix_delta>0.01,"degenerate prefix fixture")
    # Causality witness: alter a future byte, and prior-token outputs at all layers must stay fixed.
    prefix=primary.ids("alpha")
    ha,_=forward(primary,prefix+[47]); hb,_=forward(primary,prefix+[99])
    causal_delta=max(float(np.max(np.abs(x[:-1]-y[:-1]))) for x,y in zip(ha,hb))
    require(causal_delta<1e-11,"oracle violates causal mask")
    # Analytic identity witness: all attention/FFN projections zero; residual
    # hidden must equal token embedding. Manually calculate output head.
    import copy
    z=copy.copy(primary);z.w={k:v.copy() for k,v in primary.w.items()}
    for k in z.w:
        if k.startswith("blk.") and z.w[k].ndim==2:z.w[k].fill(0)
    hh,ll=forward(z,prefix)
    want_hidden=primary.w["token_embd.weight"][prefix].astype(np.float64)
    require(all(np.array_equal(h,want_hidden) for h in hh),"identity hidden")
    row=want_hidden[-1]; norm=math.sqrt(sum(float(q*q) for q in row)/256 + z.m["llama.attention.layer_norm_rms_epsilon"])
    manual=np.array([sum(float(a*b*c)/norm for a,b,c in zip(row,z.w["output_norm.weight"],r)) for r in z.w["output.weight"]])
    identity_delta=float(np.max(np.abs(manual-ll)))
    require(identity_delta<1e-12,"identity logits")
    return {"fixture":"untrained synthetic two-layer Llama, generated locally", "weight_digest":primary.digest,
         "oracle_sanity":{"causal_future_mutation_max_delta":causal_delta,"identity_logits_max_delta":identity_delta},
         "formats":[{"sha256":sha(m.raw),"bytes":len(m.raw),"tensor_count":len(m.t)} for m in models],
         "prefix_logprob_difference":prefix_delta,"cases":cases}

def negative_controls(b):
    cases={"bad_magic": b"BOGU"+b[4:],
           "truncated_tensor": b[:-64],
           "huge_header_count":b[:8]+struct.pack("<Q",2**63)+b[16:],
           "nonzero_final_padding_or_extra":b+b"\x01",
           "missing_tensor_name": b.replace(b"attn_q.weight",b"attn_x.weight",1)}
    outcomes={}
    for name,bad in cases.items():
        try: Model(bad)
        except FormatError as e: outcomes[name]=str(e)
        else: raise RuntimeError("negative accepted: "+name)
    return outcomes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",nargs="+",type=Path)
    p.add_argument("--receipt",type=Path,required=True)
    a=p.parse_args()
    ms=[Model(x.read_bytes()) for x in a.models]
    rec=report(ms);rec["negative_controls"]=negative_controls(ms[0].raw)
    rec["native_engine_execution"]=False
    rec["note"]="Independent oracle and parser proof only; no Blood CLI/Windows inference run yet."
    with a.receipt.open("x",encoding="utf-8") as f:json.dump(rec,f,sort_keys=True,indent=2);f.write("\n")
    print("formats",len(ms),"same logical weight digest",rec["weight_digest"],"negative",len(rec["negative_controls"]))
    for case in rec["cases"]:
        print(case["id"],len(case["ids"]),case["new_tokens"],"min_gap",case["min_top_gap"],"kvround_delta",case["float64_vs_halfkv_max_logprob"])
if __name__=="__main__": main()
