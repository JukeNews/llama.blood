"""Native Windows synthetic tests of the exact reviewed Win32 CPU bridge. No model/network/paid GPU."""
from __future__ import annotations
import hashlib,json,os,re,shutil,struct,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BRIDGE_SHA=os.environ.get("LLAMA_BLOOD_CPU_EXPECTED_SHA256")
HEADER_SHA=os.environ.get("LLAMA_BLOOD_CPU_EXPECTED_HEADER_SHA256")
SOURCE_COMMIT=os.environ["LLAMA_BLOOD_CPU_SOURCE_COMMIT"]
def need(v,msg):
    if not v:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def sdk(work):
    vswhere=Path(os.environ.get("ProgramFiles(x86)",r"C:\Program Files (x86)"))/"Microsoft Visual Studio/Installer/vswhere.exe"
    need(vswhere.is_file(),"vswhere missing")
    p=subprocess.run([str(vswhere),"-latest","-products","*","-requires","Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"],capture_output=True,text=True,check=True,timeout=20)
    root=p.stdout.strip();need(bool(root) and "\n" not in root,"no unique installed x64 C++ workload")
    dev=Path(root)/"Common7/Tools/VsDevCmd.bat";cmd=Path(os.environ.get("SystemRoot",r"C:\Windows"))/"System32/cmd.exe"
    need(dev.is_file() and cmd.is_file(),"developer tools absent")
    raw=subprocess.run(f'"{cmd}" /d /u /c call "{dev}" -arch=x64 -host_arch=x64 >nul && set',executable=str(cmd),cwd=work,capture_output=True,check=True,timeout=60).stdout
    env={}
    names={"PATH","LIB","LIBPATH","INCLUDE","COMSPEC","SYSTEMROOT","WINDIR","SYSTEMDRIVE","PATHEXT","PROGRAMFILES","PROGRAMFILES(X86)","PROGRAMW6432",
           "PROCESSOR_ARCHITECTURE","NUMBER_OF_PROCESSORS","OS","LOCALE","USERPROFILE","TEMP","TMP","WINDOWSLIBPATH","PLATFORM","PREFERREDTOOLARCHITECTURE"}
    prefixes=("WINDOWSSDK","UCRT","UNIVERSALCRT","VCTOOLS","VCINSTALL","VSCMD_","VSINSTALL","VISUALSTUDIO","EXTENSIONSDK","NETFXSDK","FRAMEWORK")
    for line in raw.decode("utf-16-le").splitlines():
        k,sep,v=line.partition("=")
        if sep and (k.upper() in names or k.upper().startswith(prefixes)):env[k.upper()]=v
    need(env.get("VSCMD_ARG_TGT_ARCH","").lower()=="x64","not x64 SDK")
    cc=shutil.which("clang.exe",path=env.get("PATH",""));need(bool(cc),"installed clang missing")
    env.update({"TEMP":str(work),"TMP":str(work)})
    v=subprocess.run([cc,"--version"],capture_output=True,text=True,check=True,timeout=10).stdout.splitlines()[0]
    return cc,env,v

def pe_x64(p):
    data=p.read_bytes();need(data[:2]==b"MZ" and len(data)>=64,"missing DOS PE")
    i=struct.unpack_from("<I",data,60)[0];need(64<=i<=len(data)-26 and data[i:i+4]==b"PE\0\0","bad PE offset")
    machine=struct.unpack_from("<H",data,i+4)[0];flags=struct.unpack_from("<H",data,i+22)[0];magic=struct.unpack_from("<H",data,i+24)[0]
    need(machine==0x8664 and magic==0x20b and not (flags&0x2000),"not x64 executable")
    return {"sha256":sha(p),"bytes":len(data),"machine":machine,"format":"PE32+"}

def sanitized(s):
    for p in (str(ROOT),os.environ.get("RUNNER_TEMP",""),os.environ.get("TEMP",""),os.environ.get("USERPROFILE","")):
        if p:s=s.replace(p,"<work>")
    return s[:1600]

def main(receipt):
    w=receipt.parent/"llama-synthetic-work";w.mkdir()
    result={"source_commit":SOURCE_COMMIT,"workflow_commit":os.environ.get("GITHUB_SHA",""),"bridge_sha256":sha(ROOT/"src/win_bridge.c"),
            "target":"native Windows x64","raw_model_used":False,"synthetic_sparse_only":True,"network_or_gpu_used":False,"results":{}}
    error=None
    try:
        need(BRIDGE_SHA is None or result["bridge_sha256"]==BRIDGE_SHA,"bridge source byte mismatch")
        need(HEADER_SHA is None or sha(ROOT/"src/metal_bridge.h")==HEADER_SHA,"upstream header byte mismatch")
        cc,env,version=sdk(w);result["clang"]=version
        binaries={}
        for name,sources in [("mapping",["tests/windows_sparse_map_probe.c","src/win_bridge.c"]),("pool",["tests/windows_pool_generation_probe.c"])]:
            p=w/(name+".exe");r=subprocess.run([cc,"--target=x86_64-pc-windows-msvc","-std=gnu23","-O2","-Wall","-Wextra","-Werror","-I"+str(ROOT/"src"),*[str(ROOT/s) for s in sources],"-o",str(p)],cwd=w,env=env,capture_output=True,text=True,errors="replace",timeout=180)
            if r.returncode:raise RuntimeError(name+" compiler "+str(r.returncode)+": "+sanitized(r.stderr))
            binaries[name]=(p,pe_x64(p))
        result["executables"]={n:row for n,(_,row) in binaries.items()}
        cases=[("mapping-core","mapping",[]),("strict-path","mapping",["--strict-path"]),("shared-pool","pool",[])]
        for name,binary,args in cases:
            p,pe=binaries[binary]
            try:
                r=subprocess.run([str(p),*args],cwd=w,env=env,capture_output=True,text=True,errors="replace",timeout=45)
                out=r.stdout.strip();err=r.stderr.strip()
                host="host=0x8664 process_machine=0x0000 actual native Windows x64" in out
                row={"exit":r.returncode,"image_sha256":sha(p),"observed_host":host,"stdout":sanitized(out),"stderr":sanitized(err)}
                need(row["image_sha256"]==pe["sha256"],"probe executable changed")
                passed=r.returncode==0 and host
                if name=="mapping-core":
                    m=re.search(r"mapping-core PASS logical_bytes=(\d+) physical_bytes=(\d+) mapped_reads=(\d+) bounded/read-only controls=(\d+)",out)
                    passed=passed and m is not None and int(m[1])==(1<<32)+2097184 and int(m[2])<=8*1024*1024 and int(m[3])==7 and int(m[4])==6
                    if m:row.update({"logical_bytes":int(m[1]),"physical_bytes":int(m[2]),"mapped_reads":int(m[3]),"rejection_controls":int(m[4])})
                elif name=="strict-path":passed=passed and "strict-path PASS" in out
                else:passed=passed and "PASS two serialized submissions" in out
                row["status"]="PASS" if passed else "BLOCKED" if r.returncode==77 else "FAIL"
            except subprocess.TimeoutExpired:
                row={"status":"FAIL","error":"bounded synthetic test timed out","image_sha256":pe["sha256"]}
            result["results"][name]=row
    except Exception as e:
        error=sanitized(str(e));result["error"]=error
    result["complete"]=not error and len(result["results"])==3
    result["mapping_core_verified"]=result["results"].get("mapping-core",{}).get("status")=="PASS"
    result["all_passed"]=result["complete"] and all(row["status"]=="PASS" for row in result["results"].values())
    # No payload binaries, models, fixture, raw path or credentials uploaded.
    with open(receipt,"x",encoding="utf-8") as f:f.write(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"source_commit":SOURCE_COMMIT,"map_verified":result["mapping_core_verified"],"all_passed":result["all_passed"],"results":{n:r["status"] for n,r in result["results"].items()}}))
    return 0 if result["all_passed"] else 1
if __name__=="__main__":
    need(len(sys.argv)==2,"expected a fresh receipt path")
    sys.exit(main(Path(sys.argv[1]).resolve()))
