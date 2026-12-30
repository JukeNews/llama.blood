"""One authorized free-runner public GGUF mapping-only proof; no model execution or artifact."""
import ctypes, hashlib, json, msvcrt, os, re, shutil, subprocess, sys, tempfile, time
from ctypes import wintypes as W
from pathlib import Path
from run_windows_synthetic_probes import ROOT, BRIDGE_SHA, SOURCE_COMMIT, need, sha, sdk, pe_x64, sanitized

MODEL_URL="https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/resolve/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf"
EXPECTED_BYTES=7477208192
EXPECTED_SHA="7c1a10d202d8788dbe5628dc962254d10654c853cae6aaeca0618f05490d4a46"
DISK_MIN=EXPECTED_BYTES+2*1024**3
RAM_MIN=8*1024**3
TIME_MIN=720
TOTAL_LIMIT=1080
CURL_LIMIT=600

class Blocked(RuntimeError):pass
def require_preflight(v,msg):
    if not v:raise Blocked(msg)

def host_and_ram():
    k=ctypes.WinDLL("kernel32.dll",use_last_error=True)
    k.GetCurrentProcess.argtypes=[];k.GetCurrentProcess.restype=W.HANDLE
    k.IsWow64Process2.argtypes=[W.HANDLE,ctypes.POINTER(W.USHORT),ctypes.POINTER(W.USHORT)];k.IsWow64Process2.restype=W.BOOL
    proc=W.USHORT();host=W.USHORT()
    if not k.IsWow64Process2(k.GetCurrentProcess(),ctypes.byref(proc),ctypes.byref(host)):raise ctypes.WinError(ctypes.get_last_error())
    need((proc.value,host.value)==(0,0x8664),"actual native Windows x64 host required")
    class Mem(ctypes.Structure):
        _fields_=[("dwLength",W.DWORD),("dwMemoryLoad",W.DWORD),
                  *[(n,ctypes.c_ulonglong) for n in ("ullTotalPhys","ullAvailPhys","ullTotalPageFile","ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]]
    m=Mem();m.dwLength=ctypes.sizeof(m)
    k.GlobalMemoryStatusEx.argtypes=[ctypes.POINTER(Mem)];k.GlobalMemoryStatusEx.restype=W.BOOL
    if not k.GlobalMemoryStatusEx(ctypes.byref(m)):raise ctypes.WinError(ctypes.get_last_error())
    return {"host_machine":host.value,"process_machine":proc.value,"physical_ram_available":m.ullAvailPhys,"physical_ram_total":m.ullTotalPhys}

def open_protected_read(path):
    # Share only read access throughout hashing and mapping. No intervening pathname replacement/write.
    k=ctypes.WinDLL("kernel32.dll",use_last_error=True)
    f=k.CreateFileW;f.argtypes=[W.LPCWSTR,W.DWORD,W.DWORD,ctypes.c_void_p,W.DWORD,W.DWORD,W.HANDLE];f.restype=W.HANDLE
    h=f(str(path),0x80000000,1,None,3,0x80,None)
    if h==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    try:fd=msvcrt.open_osfhandle(h,os.O_RDONLY|os.O_BINARY)
    except BaseException:
        k.CloseHandle.argtypes=[W.HANDLE];k.CloseHandle.restype=W.BOOL;k.CloseHandle(h);raise
    return os.fdopen(fd,"rb")

def remove_owned_folder(work):
    for delay in (0,.05,.1,.2,.4,.8,1.6,2,3,4):
        if delay:time.sleep(delay)
        try:shutil.rmtree(work)
        except FileNotFoundError:
            if not work.exists():break
            raise
        except OSError as e:
            if getattr(e,"winerror",None) not in (5,32,145) or delay==4:raise
        else:break
    need(not work.exists(),"owned model and work files not fully removed")

def main(receipt):
    need(not receipt.exists(),"receipt exists")
    start=time.monotonic();deadline=start+TOTAL_LIMIT
    result={"source_commit":SOURCE_COMMIT,"workflow_commit":os.environ.get("GITHUB_SHA",""),"bridge_sha256":sha(ROOT/"src/win_bridge.c"),
            "model":{"public_url":MODEL_URL,"expected_bytes":EXPECTED_BYTES,"expected_sha256":EXPECTED_SHA,
                     "upstream_model":"Mistral-Nemo-Instruct-2407 (Apache-2.0), upstream pinned Q4_K_M GGUF"},
            "scope":"one mapping-only anonymous official download after real resource preflight",
            "download_attempted":False,"model_hash_verified":False,"mapping_core_exit_zero":False,"map_only_verified":False,
            "inference_executed":False,"server_executed":False,"gpu_used":False,"kv_cache_used":False,
            "raw_model_artifact":False,"cleanup_complete":False,"status":"FAIL"}
    work=None
    try:
        need(result["bridge_sha256"]==BRIDGE_SHA,"exact repaired source changed")
        need(sha(ROOT/"src/metal_bridge.h")=="f2d2d4e7b5c889421c973caab0c9e493f212ffa945a131ab37a77e3899b33756","current upstream header changed")
        host=host_and_ram();work=Path(tempfile.mkdtemp(prefix="llama-real-map-",dir=receipt.parent)).resolve()
        require_preflight(str(work).isascii(),"non-ASCII runner temp path not supported by this narrow test")
        cc,env,version=sdk(work);result["clang"]=version
        exe=work/"real_mapping.exe"
        build=subprocess.run([cc,"--target=x86_64-pc-windows-msvc","-std=gnu23","-O2","-Wall","-Wextra","-Werror","-I"+str(ROOT/"src"),str(ROOT/"tests/windows_real_gguf_mapping_probe.c"),str(ROOT/"src/win_bridge.c"),"-o",str(exe)],cwd=work,env=env,capture_output=True,text=True,errors="replace",timeout=180)
        need(build.returncode==0,"real mapping probe compile failed: "+sanitized(build.stderr))
        result["probe_pe"]=pe_x64(exe)
        # Actual volume and physical RAM AFTER installed-tool staging/compilation, not advertised runner size.
        free=shutil.disk_usage(work).free;host=host_and_ram();remaining=int(deadline-time.monotonic())
        result["preflight"]={"disk_free":free,"disk_min":DISK_MIN,**host,"ram_min":RAM_MIN,"remaining_seconds":remaining,"time_min":TIME_MIN}
        require_preflight(free>=DISK_MIN,"insufficient actual free disk for exact model plus 2 GiB headroom")
        require_preflight(host["physical_ram_available"]>=RAM_MIN,"insufficient actual available RAM for mapping-only")
        require_preflight(remaining>=TIME_MIN,"insufficient actual remaining time before the bounded job")
        # A single file on the actual staging volume. No retry, credentials, weights artifacts or duplicate copy.
        part=work/"model.partial";model=work/"Mistral-Nemo-Instruct-2407-Q4_K_M.gguf"
        curl=Path(env["SYSTEMROOT"])/"System32/curl.exe";require_preflight(curl.is_file(),"preinstalled Windows curl unavailable")
        result["download_attempted"]=True
        fetch=subprocess.run([str(curl),"--proto","=https","--proto-redir","=https","--tlsv1.2","--location","--fail","--silent","--show-error","--connect-timeout","20","--max-time",str(CURL_LIMIT),"--max-filesize",str(EXPECTED_BYTES),"--output",str(part),MODEL_URL],cwd=work,env=env,capture_output=True,text=True,errors="replace",timeout=CURL_LIMIT+20)
        result["download_exit"]=fetch.returncode
        need(fetch.returncode==0,"single public download did not complete")
        need(part.is_file() and part.stat().st_size==EXPECTED_BYTES,"model file size mismatch")
        # Atomic same-volume rename, not a second model copy; no execution until exact digest is authenticated.
        os.replace(part,model)
        need(not part.exists() and model.stat().st_size==EXPECTED_BYTES,"single-file staging mismatch")
        with open_protected_read(model) as f:
            d=hashlib.sha256();count=0
            for chunk in iter(lambda:f.read(4*1024*1024),b""):
                need(time.monotonic()<deadline-45,"model verification exceeded bounded time")
                d.update(chunk);count+=len(chunk)
            result["model"]["observed_bytes"]=count;result["model"]["observed_sha256"]=d.hexdigest()
            need(count==EXPECTED_BYTES and d.hexdigest()==EXPECTED_SHA,"exact public GGUF digest/length mismatch")
            result["model_hash_verified"]=True
            f.seek(0);header=f.read(24)
            need(len(header)==24 and header[:4]==b"GGUF","verified file lacks GGUF header")
            result["pre_mapping_ram"]=host_and_ram()
            require_preflight(result["pre_mapping_ram"]["physical_ram_available"]>=RAM_MIN,"RAM fell below mapping threshold after hashing")
            require_preflight(deadline-time.monotonic()>=45,"mapping execution time too low")
            env["LLAMA_BLOOD_THREADS"]="2"
            p=subprocess.run([str(exe),str(model)],cwd=work,env=env,capture_output=True,text=True,errors="replace",timeout=45)
            result["probe_exit"]=p.returncode
            result["probe_stdout"]=sanitized(p.stdout);result["probe_stderr"]=sanitized(p.stderr)
            result["probe_pe_after_sha256"]=sha(exe)
            need(result["probe_pe_after_sha256"]==result["probe_pe"]["sha256"],"probe executable changed")
            m=re.search(r"real-mapping PASS bytes=(\d+) gguf_version=(\d+) tensor_count=(\d+) metadata_count=(\d+) compared_ranges=(\d+) range_bytes=(\d+) bounds/read-only=(\d+)",p.stdout)
            need(p.returncode==0 and "host=0x8664 process_machine=0x0000 actual native Windows x64" in p.stdout and m is not None,"real mapping probe failed")
            n,version,tensors,meta,ranges,chunk,controls=map(int,m.groups())
            need(n==EXPECTED_BYTES and version in (2,3) and 0<tensors<1000000 and 0<meta<1000000 and ranges==8 and chunk==64 and controls==2,"incomplete real mapping results")
            result["mapping_core_exit_zero"]=True
            result["gguf_header"]={"version":version,"tensor_count":tensors,"metadata_count":meta}
            result["compared_ranges"]=ranges;result["range_bytes"]=chunk;result["bounds_readonly_controls"]=controls
        result["status"]="PASS"
    except Blocked as e:
        result["status"]="BLOCKED";result["blocker"]=str(e)
    except (subprocess.TimeoutExpired,OSError,RuntimeError,ValueError) as e:
        result["status"]="FAIL";result["blocker"]=sanitized(str(e))
    finally:
        try:
            if work is not None:remove_owned_folder(work)
            result["cleanup_complete"]=True
        except Exception:
            result["status"]="FAIL";result["blocker"]="owned model/probe cleanup did not complete"
        result["map_only_verified"]=result["status"]=="PASS" and result["mapping_core_exit_zero"] and result["model_hash_verified"] and result["cleanup_complete"]
        result["elapsed_seconds"]=round(time.monotonic()-start,2)
        with receipt.open("x",encoding="utf-8") as f:f.write(json.dumps(result,indent=2,sort_keys=True)+"\n")
        print(json.dumps({"status":result["status"],"download_attempted":result["download_attempted"],"map_only_verified":result["map_only_verified"],"cleanup_complete":result["cleanup_complete"]}))
    return 0 if result["map_only_verified"] else 1
if __name__=="__main__":
    need(len(sys.argv)==2,"one receipt path required");sys.exit(main(Path(sys.argv[1]).resolve()))
