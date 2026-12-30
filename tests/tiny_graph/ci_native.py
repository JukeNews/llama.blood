#!/usr/bin/env python3
"""One branch-only native x64 proof. Stages exact reviewed .25 source, never installs an app or fetches weights."""
import hashlib,json,os,pathlib,re,shutil,stat,struct,subprocess,sys,tempfile,time,zipfile
ROOT=pathlib.Path.cwd().resolve()
HERE=pathlib.Path(__file__).resolve().parent
PARENT="1bd3b541082abf9b302a215ab07415d39dfac48c"
BRANCH="refs/heads/experiment/upstream-025-windows-cpu-tiny-inference"
PINNED={"workspace.blood":"f18ead2a7993d6044b38e0265561a7233a6b03dc","package.lock":"fe0ee319dbf046a414b2f05fa47b9bb89ebf0c6f","src/package.blood":"3377d66032479df50c9511c2c8657960ff80bc8c","src/metal_bridge.h":"9fd5aae6206d938c8f4b9424172844eddbb32ebc","src/win_bridge.c":"6e4f9cf4585787b063938d3f6a90e2187c742f96","tools/build_windows_cpu.ps1":"fd6a1803643c37a5a6235d9a02c320f988865210","gate0/package.blood":"7a5bc8226aabd2fdb60a7a20b9a1cc3528bb4980","gate0/main.blood":"b239f29269364b1152d1d478986cb05cfd2a2a21","gate0/model_run.blood":"d3d6f013c7d1d58e58d76f0393d7da1d572e977c"}
TEST_HASHES={"tiny_gguf.py":"914a33b67ef6d40cea2a16f341666304ca5e7af2513d5932bdcfd414510c0380","tiny_oracle.py":"2333cc1a827a5cb7632df26c5b3a1e99b4f37e537e715596aeb97a9cb0b26f3d","run_tiny_cli.py":"b5d4694c2d7d4ea639abbad4bd6ce330c844f49e6a266d53456f7776b4e24565","baseline.json":"5e282c41a2f3ba233181d1a39c3188f1ef9fa569d99d34467def1b449dca5b63"}
COMPILER_ZIP="5a1b0c39c73243f5371d05e60f9f9880255f1d8e3b5069a86c4c77f4bf81b914"
COMPILER_EXE="14ed48d623421642edd0cbd16265f00714286f0c1ad4c347a70a129a9a9b8973"
BRIDGE_HASH="c968da85ca210dfb16cc72ce7ad69e85d034583aa75dc1cdc7e99e88824bc8a1"
NUMPY_WHEEL="86945f2ee6d10cdfd67bcb4069c1662dd711f7e2a4343db5cecec06b87cf31aa"
SRC_PATHS=["workspace.blood","package.lock","src","gate0","gate1","server"]
def check(v,msg):
    if not v:raise RuntimeError(msg)
def run(argv,*,cwd=ROOT,env=None,timeout=180):
    subprocess.run(list(map(str,argv)),cwd=cwd,env=env,timeout=timeout,check=True)
def command(*argv,cwd=ROOT,env=None,timeout=30):
    return subprocess.check_output(list(map(str,argv)),cwd=cwd,env=env,timeout=timeout)
def sha(p):
    with pathlib.Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def blob(data):return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def safe_parts(n):
    parts=n.rstrip("/").split("/")
    check(n and all(x and x not in (".","..") and x[-1] not in " ." and not re.search(r'[\\:<>"|?*\x00-\x1f]',x) and x.split(".")[0].upper() not in ("CON","PRN","AUX","NUL",*["COM"+str(k) for k in range(1,10)],*["LPT"+str(k) for k in range(1,10)]) for x in parts),"Unsafe ZIP path")
    return parts
def unzip_checked(archive,dest,cap,proof_required=False):
    check(not dest.exists(),"staging exists")
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist();names=set();proof=[];total=0
        for ent in entries:
            n=ent.filename.rstrip("/");parts=safe_parts(ent.filename)
            check(n.casefold() not in names,"ZIP path collision");names.add(n.casefold())
            check(stat.S_IFMT((ent.external_attr>>16)&0xffff) in (0,stat.S_IFREG,stat.S_IFDIR),"nonordinary ZIP entry")
            total+=ent.file_size
            if not ent.is_dir() and re.match(r'^share/blood/std-store/k2-std/[0-9a-fA-F]+/proofs/',n):proof.append(ent.filename)
        check(total<=cap,"ZIP expanded size cap")
        if proof_required:
            m=z.read(".blood-proof-mtimes")
            check(proof and len(m)==8*len(proof),"missing proof mtimes")
            ticks=struct.unpack("<"+"q"*len(proof),m)
        dest.mkdir()
        for ent in entries:
            if proof_required and ent.filename==".blood-proof-mtimes":continue
            out=dest.joinpath(*safe_parts(ent.filename))
            if ent.is_dir():out.mkdir(parents=True,exist_ok=True);continue
            out.parent.mkdir(parents=True,exist_ok=True)
            with z.open(ent) as src,out.open("xb") as dst:shutil.copyfileobj(src,dst)
        if proof_required:
            for name,tick in zip(proof,ticks):
                f=dest.joinpath(*safe_parts(name));ns=(tick-621355968000000000)*100
                os.utime(f,ns=(f.stat().st_atime_ns,ns));check(f.stat().st_mtime_ns==ns,"compiler proof mtime changed")
        return len(proof)

def seal(exe):
    data=exe.read_bytes();check(len(data)>128 and data[:2]==b"MZ","not PE")
    off=struct.unpack_from("<I",data,60)[0]
    check(data[off:off+4]==b"PE\0\0" and struct.unpack_from("<H",data,off+4)[0]==0x8664 and struct.unpack_from("<H",data,off+24)[0]==0x20b,"not PE32+ AMD64")
    opt=off+24;nsec=struct.unpack_from("<H",data,off+6)[0];optsz=struct.unpack_from("<H",data,off+20)[0]
    nd=struct.unpack_from("<I",data,opt+108)[0];check(nd>=2 and nd*8+112<=optsz,"bad PE directory table")
    def directory(n):return struct.unpack_from("<II",data,opt+112+8*n) if n<nd else (0,0)
    check(directory(13)==(0,0),"delay imports not qualified")
    sections=[]
    for i in range(nsec):
        sec=opt+optsz+40*i;vs,rva,rawsz,raw=struct.unpack_from("<IIII",data,sec+8);sections.append((rva,raw,rawsz))
    def fileoff(rva,n):
        hits=[raw+rva-base for base,raw,size in sections if base<=rva and rva-base+n<=size]
        check(len(hits)==1 and hits[0]+n<=len(data),"bad PE RVA")
        return hits[0]
    def cstr(rva,skip=0):
        start=fileoff(rva,skip+1)+skip;end=data.find(b"\0",start,min(start+4096,len(data)))
        check(end>=0,"unterminated PE import");return data[start:end].decode("ascii")
    imp,sz=directory(1);check(imp and sz>=20,"no imports")
    imports={}
    for i in range(min(sz//20,1024)):
        desc=struct.unpack_from("<IIIII",data,fileoff(imp+20*i,20))
        if not any(desc):break
        oft,_,_,nrva,ft=desc;name=cstr(nrva).lower();check(name not in imports,"duplicate DLL")
        vals=[];table=oft or ft
        for k in range(4096):
            item=struct.unpack_from("<Q",data,fileoff(table+8*k,8))[0]
            if item==0:break
            vals.append({"ordinal":item&0xffff} if item>>63 else {"name":cstr(item,2)})
        else:raise RuntimeError("unterminated PE thunks")
        imports[name]=vals
    else:raise RuntimeError("unterminated PE imports")
    nw={"ws2_32.dll","wsock32.dll","mswsock.dll","winhttp.dll","wininet.dll","dnsapi.dll","urlmon.dll","iphlpapi.dll"}
    net={name:vals for name,vals in imports.items() if name in nw}
    # Same upstream .25 documented close-only finalizer expectation; do not hide imports.
    check(not net or (set(net)=={"ws2_32.dll"} and net["ws2_32.dll"] in ([{"ordinal":3}],[{"name":"closesocket"}])),"unexpected direct network imports")
    return {"sha256":hashlib.sha256(data).hexdigest(),"bytes":len(data),"direct_dlls":sorted(imports),"network_imports":net,"delay_imports":False}

def execute(rec):
    check(sys.platform=="win32" and sys.version_info[:2]==(3,12) and struct.calcsize("P")==8,"requires native x64 Python 3.12")
    check(os.environ.get("GITHUB_REPOSITORY")=="JukeNews/llama.blood" and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_RUN_ATTEMPT")=="1","one authorized first CI attempt only")
    head=command("git","rev-parse","HEAD").decode().strip()
    check(head==os.environ["GITHUB_SHA"] and command("git","rev-parse","HEAD^").decode().strip()==PARENT,"candidate parent mismatch")
    paths=command("git","diff","--name-only",PARENT,head).decode().splitlines()
    expected={".github/workflows/upstream-025-windows-cpu-tiny-inference.yml", *["tests/tiny_graph/"+x for x in (*TEST_HASHES,"ci_native.py")]}
    check(set(paths)==expected,"unexpected branch file changes")
    for name,h in PINNED.items():
        check(blob(command("git","show",f"HEAD:{name}"))==h and blob((ROOT/name).read_bytes())==h,"source identity mismatch "+name)
    for n,h in TEST_HASHES.items():check(sha(HERE/n)==h,"fixture source hash mismatch "+n)
    check(sha(ROOT/"src/win_bridge.c")==BRIDGE_HASH,"bridge SHA mismatch")
    rec.update(head=head,parent=PARENT,source_pins=PINNED,source_fixture_hashes=TEST_HASHES)
    temp_root=pathlib.Path(os.environ["RUNNER_TEMP"]).resolve()
    check(shutil.disk_usage(temp_root).free>=5*1024**3,"not enough disk for isolated toolchain/build")
    clang=pathlib.Path(os.environ["PROOF_CLANG"])
    lld=pathlib.Path(os.environ["PROOF_LLD"])
    check(clang.is_file() and lld.is_file(),"missing SDK tools")
    rec["sdk"]={"clang_version":command(clang,"--version").decode().splitlines()[0],"clang_sha256":sha(clang),"lld_sha256":sha(lld)}
    with tempfile.TemporaryDirectory(prefix="llama-tiny-ci-",dir=temp_root) as t:
        tmp=pathlib.Path(t);rec["_owned_temp"]=str(tmp)
        rec["stage"]="source_snapshot"
        srczip=tmp/"source.zip";src=tmp/"source"
        lines=command("git","ls-tree","-r","--full-tree",head,"--",*SRC_PATHS).decode().splitlines();members={}
        for line in lines:
            m=re.fullmatch(r"100(?:644|755) blob ([a-f0-9]{40})\t([A-Za-z0-9_./-]+)",line)
            check(m,"expected ordinary source tree");name=m.group(2);safe_parts(name)
            check(name.casefold() not in {k.casefold() for k in members},"duplicate source path")
            members[name]=m.group(1)
        check(members and len(members)<=512,"unexpected source file count")
        run(["git","archive","--format=zip","-o",srczip,head,"--",*SRC_PATHS])
        unzip_checked(srczip,src,128*1024*1024)
        actual={x.relative_to(src).as_posix():blob(x.read_bytes()) for x in src.rglob("*") if x.is_file()}
        check(actual==members,"source archive membership or blob mismatch")
        rec["source_files_verified"]=len(actual)
        rec["stage"]="official_compiler_and_locked_packages"
        archive=tmp/"blood.zip";tool=tmp/"tool"
        run(["curl.exe","--proto","=https","--tlsv1.2","--location","--fail","--silent","--show-error",
             "--connect-timeout","20","--max-time","180","https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-windows-x86_64.zip","-o",archive],timeout=190)
        check(archive.stat().st_size==123827721 and sha(archive)==COMPILER_ZIP,"official .25 archive mismatch")
        proof_count=unzip_checked(archive,tool,600000000,True)
        exe=tool/"bin/blood.exe"
        check(sha(exe)==COMPILER_EXE,"official compiler executable mismatch")
        env=dict(os.environ)
        for k in ("BLOOD_PKG_OFFICIAL_REPO","BLOOD_RELEASE_REPO","BLOOD_TOOLCHAIN_REPO","BLOOD_OFFLINE","PYTHONPATH","PYTHONHOME"):env.pop(k,None)
        for k in ("BLOOD_PKG_CACHE","BLOOD_CACHE_DIR","LOCALAPPDATA","HOME"):
            p=tmp/k;p.mkdir();env[k]=str(p)
        env.update(BLOOD_TOOLCHAIN="local",BLOOD_TOOLCHAIN_AUTO="0",BLOOD_STD_STORE=str(tool/"share/blood/std-store"),BLOOD_CC=str(clang),BLOOD_NO_VERDICT_CACHE="1",BLOOD_CPU="x86-64",BLOOD_JOBS="2",PYTHONNOUSERSITE="1")
        banner=command(exe,"--version",cwd=src,env=env).decode().strip()
        check(banner=="blood 0.0.25 (#02fef4fd, store vintage #e480e909)","wrong compiler banner")
        rec["compiler"]={"banner":banner,"zip_sha256":COMPILER_ZIP,"exe_sha256":COMPILER_EXE,"proof_mtimes":proof_count}
        run([exe,"pkg","fetch"],cwd=src,env=env,timeout=180)
        lock=src/"package.lock";check(blob(lock.read_bytes())==PINNED["package.lock"],"locked package fetch changed lock")
        env["BLOOD_OFFLINE"]="1"
        # Staged file only: default CUDA remains in committed workspace.
        manifest=src/"src/package.blood";old=manifest.read_bytes()
        needle=b'windows: Link {\n            c_sources: ["cuda_bridge.c"]'
        check(old.count(needle)==1,"unexpected default CUDA stanza")
        manifest.write_bytes(old.replace(needle,needle.replace(b"cuda_bridge.c",b"win_bridge.c")))
        rec["detached_manifest_sha256"]=sha(manifest)
        rec["stage"]="frozen_cli_and_gate0_build"
        db=tmp/"db";cli=tmp/"blood_cpp.exe";gate=tmp/"gate0_run.exe"
        run([exe,"--db",db,"--frozen","check"],cwd=src,env=env,timeout=180)
        for entry,out in (("bcpp.main",cli),("gate0.main",gate)):
            run([exe,"--db",db,"--frozen","build",entry,"--release","-o",out],cwd=src,env=env,timeout=240)
        check(blob(lock.read_bytes())==PINNED["package.lock"],"frozen build changed lock")
        rec["executables"]={"cli":seal(cli),"gate0":seal(gate)}
        rec["stage"]="pinned_numeric_dependency"
        req=tmp/"numeric-requirements.txt";site=tmp/"numeric-site"
        req.write_text(f"numpy==2.3.5 --hash=sha256:{NUMPY_WHEEL}\n",encoding="utf-8")
        # Upstream's exact NumPy pin, one official wheel, no dependency fetching
        # or global install. Hash is the public PyPI cp312 AMD64 wheel attestation.
        run([sys.executable,"-m","pip","--isolated","install","--disable-pip-version-check","--no-input","--no-cache-dir","--index-url","https://pypi.org/simple","--only-binary=:all:","--no-deps","--require-hashes","--target",site,"-r",req],cwd=tmp,env=env,timeout=120)
        env["PYTHONPATH"]=str(site)
        rec["numpy"]={"version":"2.3.5","wheel_sha256":NUMPY_WHEEL}
        rec["stage"]="admission_selftest"
        run([sys.executable,"-B",HERE/"run_tiny_cli.py","--admission-selftest"],cwd=tmp,env=env,timeout=30)
        rec["stage"]="actual_native_synthetic_graph"
        native_receipt=pathlib.Path(os.environ["RUNNER_TEMP"])/"llama-tiny-inference-native-receipt.json"
        run([sys.executable,"-B",HERE/"run_tiny_cli.py","--cli",cli,"--gate0",gate,"--bridge",src/"src/win_bridge.c","--baseline",HERE/"baseline.json","--scratch",tmp,"--receipt",native_receipt],cwd=tmp,env=env,timeout=745)
        native=json.loads(native_receipt.read_text(encoding="utf-8"))
        check(native["success"] and native["cleanup_complete"] and len(native["results"])==81,"incomplete native proof")
        rec["native_receipt_sha256"]=sha(native_receipt)
        check(seal(cli)==rec["executables"]["cli"] and seal(gate)==rec["executables"]["gate0"],"products changed")
        run(["git","diff","--quiet","HEAD","--",*SRC_PATHS,"tools/build_windows_cpu.ps1"])
        rec["stage"]="complete"
    rec["success"]=True
 
def main():
    receipt=pathlib.Path(os.environ["RUNNER_TEMP"])/"llama-tiny-inference-build-receipt.json"
    check(not receipt.exists(),"build receipt already exists")
    r={"schema":1,"success":False,"stage":"preflight","trained_weights_download":False,
       "network_server_run":False,"kv_guard_changed":False}
    try:execute(r)
    except Exception as e:
        r["error"]={"type":type(e).__name__,"diagnostic":str(e).replace(r.get("_owned_temp","<not-set>"),"<owned-temp>")[:1000]}
        raise
    finally:
        work=r.pop("_owned_temp",None);r["cleanup_complete"]=work is None or not pathlib.Path(work).exists()
        with receipt.open("x",encoding="utf-8") as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
        print("Build receipt",r["stage"],"success",r["success"],"cleanup",r["cleanup_complete"])
if __name__=="__main__":main()
