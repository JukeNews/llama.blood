#!/usr/bin/env python3
"""Native Windows x64 synthetic Blood .28 owner-main CPU CLI inference parity, no model downloads.
Run with exact freshly built .28 CLI and gate0 binaries from a reviewed CPU
overlay in an isolated CI job. No server, cache guard changes, or user data.
The source-only Linux receipt contains predeclared expected token IDs.
"""
import argparse, ctypes, hashlib, json, math, os, pathlib, platform, shutil, struct
import subprocess, sys, tempfile, time
from tiny_gguf import build
from tiny_oracle import Model, forward, logprob, np, sha

SOURCE_OWNER_MAIN="e52fc5a6533102ed12169b9258b018a29076bc4e"
EXPECTED_BRIDGE_SHA="ab45a897c015b2a1e7529268e7756db6950ade092f759a31ae71671bb5141d01"
BASELINE_SHA="5e282c41a2f3ba233181d1a39c3188f1ef9fa569d99d34467def1b449dca5b63"
HIDDEN_TOL=0.005
LOGPROB_TOL=0.03
MAX_BUDGET=720
HOST_NATIVE=0x8664

def check(ok,why):
    if not ok: raise RuntimeError(why)
def digest_path(p):return sha(p.read_bytes())

def strict_json(raw):
    def hook(pairs):
        result={}
        for k,v in pairs:
            if k in result:raise ValueError("duplicate JSON key "+k)
            result[k]=v
        return result
    return json.loads(raw.decode("utf-8","strict"), object_pairs_hook=hook,parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON "+x)))

def integer_ids(got,want):
    check(type(got)==list and all(type(v)==int and 0<=v<288 for v in got),"invalid token IDs")
    check(got==want,"token IDs do not match independent oracle")

def validate_generate(raw,case):
    j=strict_json(raw)
    check(type(j)==dict and set(j)=={"prompt_ids","tokens","prefill_ms","decode_ms"},"wrong generate JSON schema")
    integer_ids(j["prompt_ids"],case["ids"]); integer_ids(j["tokens"],case["new_tokens"])
    for k in ("prefill_ms","decode_ms"):
        v=j[k]
        check(type(v) in (int,float) and math.isfinite(v) and v>=0,"bad timing")
        # Millisecond values are rounded to microseconds in upstream. Empty
        # prefill may report zero; actual decode and nonempty prefill must not.
        if k=="decode_ms" or case["prefill_tokens"]>0: check(v>0,"non-positive work timing "+k)
    return {k:j[k] for k in ("prefill_ms","decode_ms")}

def validate_info(raw,model):
    values={};tensors={};types={}
    for line in raw.decode("utf-8","strict").splitlines():
        a=line.split()
        if len(a)==2: check(a[0] not in values,"duplicate config"); values[a[0]]=int(a[1])
        elif len(a)==4 and a[0]=="type" and a[2]=="count":
            ty=int(a[1]);check(ty not in types,"duplicate type count");types[ty]=int(a[3])
        elif len(a)==7 and a[0]=="tensor":
            check(a[1] not in tensors,"duplicate tensor"); tensors[a[1]]=tuple(map(int,a[2:]))
        else: raise RuntimeError("unexpected info line")
    expected={"layers":2,"n_embd":256,"n_ff":512,"heads":2,"kv_heads":1,"head_dim":128,"n_vocab":288,"bos":256,"eos":257,
              "data_offset":model.data_off,"tensors":len(model.t),"rope_base_bits":struct.unpack("<I",struct.pack("<f",10000))[0],
              "norm_eps_bits":struct.unpack("<I",struct.pack("<f",model.m["llama.attention.layer_norm_rms_epsilon"]))[0]}
    check(values==expected,"model info config mismatch")
    wanted={}
    for name,(dims,ty,off,n) in model.t.items():
        n_out=dims[1] if len(dims)==2 else 1
        wanted[name]=(ty,dims[0],n_out,n//n_out,model.data_off+off)
    check(tensors==wanted,"model info tensor range/format mismatch")
    from collections import Counter
    check(types==dict(Counter(x[1] for x in model.t.values())),"model info type count mismatch")

def pe(p):
    b=p.read_bytes()
    check(len(b)>=128 and b[:2]==b"MZ","not PE: "+p.name)
    offset=struct.unpack_from("<I",b,60)[0]
    check(offset+26<=len(b) and b[offset:offset+4]==b"PE\0\0","bad PE")
    machine=struct.unpack_from("<H",b,offset+4)[0];magic=struct.unpack_from("<H",b,offset+24)[0]
    check(machine==HOST_NATIVE and magic==0x20b,"not x64 PE32+")
    return {"sha256":sha(b),"bytes":len(b),"machine":f"0x{machine:04x}"}

def observed_arch(handle,expected_image=None):
    proc,host=ctypes.c_ushort(),ctypes.c_ushort()
    f=ctypes.windll.kernel32.IsWow64Process2
    f.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ushort),ctypes.POINTER(ctypes.c_ushort)]
    f.restype=ctypes.c_int
    check(f(ctypes.c_void_p(int(handle)),ctypes.byref(proc),ctypes.byref(host))!=0,"IsWow64Process2 failed")
    check(host.value==HOST_NATIVE and proc.value==0,"not native Windows x64 observation")
    proof={"process_machine":proc.value,"native_machine":host.value}
    if expected_image is not None:
        query=ctypes.windll.kernel32.QueryFullProcessImageNameW
        query.argtypes=[ctypes.c_void_p,ctypes.c_ulong,ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_ulong)]
        query.restype=ctypes.c_int
        path=ctypes.create_unicode_buffer(32768);size=ctypes.c_ulong(len(path))
        check(query(ctypes.c_void_p(int(handle)),0,path,ctypes.byref(size))!=0,"cannot observe actual executable path")
        check(os.path.normcase(str(pathlib.Path(path.value).resolve()))==os.path.normcase(str(expected_image.resolve())),
              "child image path does not match expected executable")
        proof["child_image_matches"]=True
    return proof

def preflight(root):
    check(sys.platform=="win32" and platform.machine().lower() in ("amd64","x86_64"),"requires native Windows x64")
    k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p
    architecture=observed_arch(k.GetCurrentProcess())
    class Memory(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong),
                 ("total",ctypes.c_ulonglong),("avail",ctypes.c_ulonglong),
                 ("page_total",ctypes.c_ulonglong),("page_avail",ctypes.c_ulonglong),
                 ("virt_total",ctypes.c_ulonglong),("virt_avail",ctypes.c_ulonglong),
                 ("extended",ctypes.c_ulonglong)]
    m=Memory();m.length=ctypes.sizeof(m)
    check(k.GlobalMemoryStatusEx(ctypes.byref(m))!=0,"cannot inspect memory")
    disk=shutil.disk_usage(root).free
    check(m.avail>=2*1024**3 and disk>=2*1024**3 and (os.cpu_count() or 0)>=4,"runner capacity below minimum 2GiB RAM/disk and four CPUs")
    return {"disk_available":disk,"memory_available":m.avail,"logical_cpus":os.cpu_count(),**architecture}

def run(exe,args,work,threads,deadline,timeout=60,expect=0):
    remain=deadline-time.monotonic();check(remain>2,"job budget exhausted")
    env=dict(os.environ);env["LLAMA_BLOOD_THREADS"]=str(threads)
    started=time.monotonic()
    with subprocess.Popen([str(exe)]+list(map(str,args)),cwd=work,env=env,
                          stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
        try:
            arch=observed_arch(p._handle,exe)
            out,err=p.communicate(timeout=min(timeout,remain))
        except BaseException:
            if p.poll() is None:p.kill()
            p.communicate()
            raise
    if p.returncode!=expect:
        diagnostic=err.decode("utf-8",errors="replace").replace(str(work),"<owned-temp>")[:400]
        raise RuntimeError(f"{exe.name} {args[0]} exit {p.returncode} (expected {expect}): {diagnostic}")
    check(len(out)<=256*1024 and len(err)<=256*1024,"unexpected output size")
    return out,err,{"exit":p.returncode,"elapsed_s":time.monotonic()-started,
                   "stdout_sha256":sha(out),"stderr_sha256":sha(err),**arch}

def compare_numeric(hidden_file,logit_file,model,ids):
    h=np.fromfile(hidden_file,dtype="<f4");l=np.fromfile(logit_file,dtype="<f4")
    hh,ll=forward(model,ids,True)
    check(hidden_file.stat().st_size==hh[0].size*4 and logit_file.stat().st_size==ll.size*4,"numeric file byte size mismatch")
    check(h.size==hh[0].size and l.size==ll.size,"numeric output shape mismatch")
    check(np.isfinite(h).all() and np.isfinite(l).all(),"nonfinite actual output")
    hd=float(np.max(np.abs(h.reshape(hh[0].shape)-hh[0])))
    ld=float(np.max(np.abs(logprob(l.astype(np.float64))-logprob(ll))))
    check(hd<=HIDDEN_TOL and ld<=LOGPROB_TOL,f"numeric mismatch hidden={hd:.8g}, logprob={ld:.8g}")
    check(int(l.argmax())==int(ll.argmax()),"numeric argmax mismatch")
    return {"hidden_count":h.size,"logit_count":l.size,"hidden_max_abs_err":hd,"logprob_max_abs_err":ld,
            "hidden_sha256":digest_path(hidden_file),"logit_sha256":digest_path(logit_file)}

def admission_selftest():
    # Test only the admission/reporting logic locally. This is not execution.
    c={"ids":[256,65],"new_tokens":[3],"prefill_tokens":1}
    good={"prompt_ids":c["ids"],"tokens":c["new_tokens"],"prefill_ms":0.01,"decode_ms":0.02}
    def packet(x):return json.dumps(x).encode()
    validate_generate(packet(good),c)
    negatives=[
        packet(dict(good,tokens=[4])), packet(dict(good,prompt_ids=[256,66])),
        packet(dict(good,prefill_ms=0)),packet(dict(good,decode_ms=float("nan"))),
        packet(dict(good,tokens=[True])),packet(dict(good,result="extra")),
        b'{"prompt_ids":[256,65],"tokens":[3],"tokens":[3],"prefill_ms":1,"decode_ms":1}',
    ]
    for bad in negatives:
        try:validate_generate(bad,c)
        except (RuntimeError,ValueError):pass
        else:raise RuntimeError("admitted malformed receipt")
    # Mock receipt checks for model-info metadata, exact numeric byte sizes,
    # nonfinite/mutated results; never present these as actual CLI output.
    from collections import Counter
    m=Model(build("q4_0"))
    base={"layers":2,"n_embd":256,"n_ff":512,"heads":2,"kv_heads":1,"head_dim":128,
          "n_vocab":288,"bos":256,"eos":257,"data_offset":m.data_off,"tensors":len(m.t),
          "rope_base_bits":struct.unpack("<I",struct.pack("<f",10000))[0],
          "norm_eps_bits":struct.unpack("<I",struct.pack("<f",m.m["llama.attention.layer_norm_rms_epsilon"]))[0]}
    lines=[f"{k} {v}" for k,v in base.items()]
    lines += [f"type {k} count {v}" for k,v in Counter(x[1] for x in m.t.values()).items()]
    for name,(dims,ty,off,n) in m.t.items():
        n_out=dims[1] if len(dims)==2 else 1
        lines.append(f"tensor {name} {ty} {dims[0]} {n_out} {n//n_out} {m.data_off+off}")
    good_info=("\n".join(lines)+"\n").encode()
    validate_info(good_info,m)
    for mutation in (good_info.replace(b"layers 2",b"layers 1"),
                     good_info.replace(b"type 2 count",b"type 8 count"),
                     good_info+b"layers 2\n"):
        try:validate_info(mutation,m)
        except (RuntimeError,ValueError):pass
        else:raise RuntimeError("admitted malformed info")
    ids=m.ids("ABCD1 zebra.")
    hh,ll=forward(m,ids,True)
    with tempfile.TemporaryDirectory(prefix="tiny-admission-") as tmp:
        h=pathlib.Path(tmp)/"h.bin";l=pathlib.Path(tmp)/"l.bin"
        good_h=hh[0].astype("<f4").tobytes();good_l=ll.astype("<f4").tobytes()
        h.write_bytes(good_h);l.write_bytes(good_l)
        compare_numeric(h,l,m,ids)
        nonfinite=struct.pack("<f",float("nan"))+good_l[4:]
        shifted=struct.pack("<f",float(ll[0]+0.5))+good_l[4:]
        for bad in (good_l+b"\x01",nonfinite,shifted,good_l[:-4]):
            l.write_bytes(bad)
            try:compare_numeric(h,l,m,ids)
            except (RuntimeError,ValueError):pass
            else:raise RuntimeError("admitted malformed numeric output")
    print("3 mocked positive and 14 adversarial receipt admission cases PASS (no native engine execution)")

def native(a,state):
    cli,gate,bridge=(x.resolve(strict=True) for x in (a.cli,a.gate0,a.bridge))
    check(digest_path(bridge)==EXPECTED_BRIDGE_SHA,"source bridge does not match reviewed version")
    exes={"cli":pe(cli),"gate0":pe(gate)};state["executables"]=exes
    check(np.__version__=="2.3.5","use exact upstream NumPy 2.3.5")
    check(digest_path(a.baseline)==BASELINE_SHA,"independent Linux baseline bytes mismatch")
    baseline=json.loads(a.baseline.read_text(encoding="utf-8"))
    check(baseline["native_engine_execution"] is False and len(baseline["cases"])==5 and len(baseline["formats"])==3,"bad independent baseline")
    check({c["id"] for c in baseline["cases"]}=={"multi_a","multi_b","unicode","empty","chunk_cross"},"wrong baseline cases")
    for c in baseline["cases"]:
        check(c["prefill_tokens"]==len(c["ids"])-1 and c["min_top_gap"]>0.03,"bad baseline declared prefill/gap")
    results=state["results"];deadline=time.monotonic()+MAX_BUDGET
    root=a.scratch.resolve(strict=True)
    capacity=preflight(root);state["platform"]=capacity
    with tempfile.TemporaryDirectory(prefix="blood-synthetic-gguf-",dir=root) as tmp:
        work=pathlib.Path(tmp).resolve();state["_owned_temp"]=str(work)
        models=[]
        for kind,expected in zip(("f16","q8_0","q4_0"),baseline["formats"]):
            p=work/(kind+".gguf"); data=build(kind)
            check(len(data)==expected["bytes"] and sha(data)==expected["sha256"],"fixture byte identity mismatch")
            p.write_bytes(data);m=Model(p.read_bytes())
            check(m.digest==baseline["weight_digest"] and len(m.t)==expected["tensor_count"],"independently decoded tensor mismatch")
            models.append((kind,p,m))
        for kind,p,m in models:
            for threads in (1,4):
                state["stage"]=f"{kind}/{threads}/info"
                out,err,proof=run(cli,["info",p],work,threads,deadline)
                validate_info(out,m)
                results.append({"format":kind,"requested_threads":threads,"gate":"model_info",**proof})
                for c in baseline["cases"]:
                    # The costly 513-token prefill is tested on F16 both thread
                    # widths; all three quantizations cover the nonempty short
                    # prompts and BOS-only. This does not claim chunk coverage
                    # on Q4/Q8 (explicit in receipt).
                    if c["id"]=="chunk_cross" and kind!="f16":continue
                    target=work/"prompt.txt";target.write_bytes(c["prompt"].encode("utf-8"))
                    check(m.ids(c["prompt"])==c["ids"],"baseline tokenizer mismatch")
                    state["stage"]=f"{kind}/{threads}/{c['id']}/tokenize"
                    out,err,proof=run(cli,["tokenize",p,target],work,threads,deadline)
                    integer_ids(strict_json(out),c["ids"])
                    results.append({"format":kind,"requested_threads":threads,"case":c["id"],"gate":"tokenize",**proof})
                    state["stage"]=f"{kind}/{threads}/{c['id']}/generate"
                    out,err,proof=run(cli,["generate",p,"--file",target,"-n",len(c["new_tokens"]),"--ignore-eos","--json"],
                                      work,threads,deadline,timeout=180 if c["id"]=="chunk_cross" else 60)
                    timings=validate_generate(out,c)
                    results.append({"format":kind,"requested_threads":threads,"case":c["id"],"gate":"generate",
                                    "prompt_tokens":len(c["ids"]),"prefill_tokens":c["prefill_tokens"],
                                    "generated_count":len(c["new_tokens"]),"actual_tokens":strict_json(out)["tokens"],**timings,**proof})
                    # Compare actual intermediate state and logits for every
                    # nonempty selected case. Gate0's CLI rejects fewer than
                    # two IDs by contract; BOS-only was tested via generate.
                    if len(c["ids"])>=2:
                        ids_file=work/"ids.bin";ids_file.write_bytes(struct.pack("<"+"I"*len(c["ids"]),*c["ids"]))
                        prefix=work/"numeric"
                        h=work/"numeric.layer0.bin";l=work/"numeric.logits.bin"
                        h.unlink(missing_ok=True);l.unlink(missing_ok=True)
                        state["stage"]=f"{kind}/{threads}/{c['id']}/numeric"
                        out,err,proof=run(gate,["model",p,ids_file,prefix],work,threads,deadline,
                                          timeout=180 if c["id"]=="chunk_cross" else 60)
                        stats=compare_numeric(h,l,m,c["ids"])
                        results.append({"format":kind,"requested_threads":threads,"case":c["id"],"gate":"numeric",**stats,**proof})
                        h.unlink();l.unlink()
        p,m=models[0][1:]
        # Invalid header, truncation, and impossible context all genuinely
        # fail before performing inference; no arbitrary tail-padding claim.
        bad=work/"bad.gguf";bad.write_bytes(b"BORK"+m.raw[4:])
        cut=work/"cut.gguf";cut.write_bytes(m.raw[:-64])
        target=work/"prompt.txt";target.write_bytes(b"safe")
        for label,filename,n,error in (("bad_magic",bad,4,"bad magic"),("truncated",cut,4,"truncated gguf file"),("context_overflow",p,1024,"more than the context limit of 1024")):
            state["stage"]="negative/"+label
            out,err,proof=run(cli,["generate",filename,"--file",target,"-n",n,"--ignore-eos","--json"],
                              work,1,deadline,expect=1)
            check(not out.strip(),"negative emitted JSON/data")
            check(error in err.decode("utf-8","strict").lower(),"wrong negative diagnostic: "+label)
            results.append({"gate":"negative","case":label,**proof})
        check(pe(cli)==exes["cli"] and pe(gate)==exes["gate0"],"executables mutated")
    check(not work.exists(),"owned generated fixture directory still exists")
    return {"schema":1,"owner_main_source":SOURCE_OWNER_MAIN,"blood_toolchain":"0.0.28","bridge_abi_exports":23,"bridge_sha256":EXPECTED_BRIDGE_SHA,
            "baseline_sha256":digest_path(a.baseline),"numpy":np.__version__,"platform":capacity,
            "executables":exes,"fixture_details":baseline["formats"],"results":results,
            "success":True,"cleanup_complete":True,"synthetic_inference":True,"trained_model":False,
            "license_or_weights_download":False,"server":False,"persistent_kv_cache":False,
            "thread_width_is_requested_not_pool_observed":True,"timing_is_not_a_performance_claim":True,"numeric_hidden_limit":HIDDEN_TOL,"numeric_logprob_limit":LOGPROB_TOL}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--admission-selftest",action="store_true")
    p.add_argument("--cli",type=pathlib.Path);p.add_argument("--gate0",type=pathlib.Path)
    p.add_argument("--bridge",type=pathlib.Path);p.add_argument("--baseline",type=pathlib.Path)
    p.add_argument("--scratch",type=pathlib.Path);p.add_argument("--receipt",type=pathlib.Path)
    a=p.parse_args()
    if a.admission_selftest:admission_selftest();return
    check(all(getattr(a,x) is not None for x in ("cli","gate0","bridge","baseline","scratch","receipt")),"arguments required")
    state={"schema":1,"owner_main_source":SOURCE_OWNER_MAIN,"blood_toolchain":"0.0.28","bridge_abi_exports":23,"bridge_sha256":EXPECTED_BRIDGE_SHA,
           "baseline_sha256":BASELINE_SHA,"results":[],"stage":"preflight",
           "success":False,"trained_model":False,"server":False,"persistent_kv_cache":False}
    check(not a.receipt.exists(),"receipt already exists")
    try:
        receipt=native(a,state)
    except Exception as exc:
        owned=state.pop("_owned_temp",None)
        state["cleanup_complete"]=owned is None or not pathlib.Path(owned).exists()
        diag=str(exc)
        if owned:diag=diag.replace(owned,"<owned-temp>")
        state["error"]={"type":type(exc).__name__,"diagnostic":diag[:600]}
        with a.receipt.open("x",encoding="utf-8") as f:json.dump(state,f,indent=2,sort_keys=True);f.write("\n")
        raise
    with a.receipt.open("x",encoding="utf-8") as f:json.dump(receipt,f,indent=2,sort_keys=True);f.write("\n")
    print("PASS",len(receipt["results"]),"actual native Windows observations")
if __name__=="__main__":main()
