"""Read declared Windows PE machine/header evidence. This is NOT a PE loader.
No Windows API is touched until query_process() is called on Windows.
"""
import ctypes
import hashlib
import os
import struct
from pathlib import Path
MACHINES={0x014C:'x86',0x8664:'x64',0xAA64:'arm64',0xA641:'arm64ec-tag',0xA64E:'arm64x-tag'}
X64=0x8664; ARM64=0xAA64; ARM64EC=0xA641; ARM64X=0xA64E

def parse_bytes(data):
 def checked(off,size):
  if off<0 or size<0 or off+size>len(data):raise ValueError('truncated or out-of-range PE extent')
  return data[off:off+size]
 def h(off):return struct.unpack('<H',checked(off,2))[0]
 def w(off):return struct.unpack('<I',checked(off,4))[0]
 def q(off):return struct.unpack('<Q',checked(off,8))[0]
 if len(data)<64 or data[:2]!=b'MZ':raise ValueError('not a DOS/PE image')
 pe=w(0x3c)
 if pe<64 or checked(pe,4)!=b'PE\0\0':raise ValueError('invalid PE signature or offset')
 checked(pe,24)
 machine=h(pe+4); n=h(pe+6); optlen=h(pe+20);flags=h(pe+22); start=pe+24
 if machine not in MACHINES:raise ValueError('unknown or unsupported raw machine tag')
 if not 1<=n<=96 or not flags&0x0002:raise ValueError('not an executable image header')
 checked(start,optlen)
 if optlen<2:raise ValueError('missing optional header')
 magic=h(start)
 if machine==0x14c:
  if magic!=0x10b:raise ValueError('declared x86 does not match optional-header type')
  base=96
 else:
  if magic!=0x20b:raise ValueError('declared 64-bit machine does not match optional-header type')
  base=112
 if optlen<base:raise ValueError('truncated optional header')
 directories=w(start+base-4)
 if directories*8>optlen-base:raise ValueError('data directories extend beyond optional header')
 # Validate actual section table and file-backed extents. No interpretation of arbitrary code.
 table=start+optlen; checked(table,n*40); sections=[]
 for i in range(n):
  off=table+40*i; va=w(off+12); virtual=w(off+8); rawsize=w(off+16); raw=w(off+20)
  if rawsize:
   if raw<table+40*n:raise ValueError('section data overlaps headers')
   checked(raw,rawsize)
  sections.append((va,virtual,raw,rawsize))
 hybrid='explicit-machine-tag' if machine in (ARM64EC,ARM64X) else 'load-config-absent'
 dynamic_reloc=False
 if directories>10:
  rva=w(start+base+10*8); size=w(start+base+10*8+4)
  if (rva==0)!=(size==0):raise ValueError('inconsistent load configuration directory')
  if rva:
   # Conservative: require entire declared table to be within a single file-backed section.
   matches=[raw+(rva-va) for va,_,raw,count in sections if va<=rva and rva-va+size<=count]
   if len(matches)!=1 or size<4:raise ValueError('invalid or ambiguous load configuration mapping')
   loc=matches[0]; declared=w(loc)
   if declared<4 or declared>size:raise ValueError('invalid load configuration structure length')
   if magic==0x20b:
    if declared>=200:dynamic_reloc=q(loc+192)!=0
    if 200<declared<208:raise ValueError('partial CHPE metadata pointer')
    if declared>=208:
     if q(loc+200):hybrid='CHPE-metadata-present'
     elif hybrid!='explicit-machine-tag':hybrid='no-CHPE-pointer-in-declared-load-config'
    elif hybrid!='explicit-machine-tag':hybrid='load-config-older-than-CHPE-field'
   elif hybrid!='explicit-machine-tag':hybrid='PE32-hybrid-status-unqualified'
 return {'machine':machine,'machine_hex':f'0x{machine:04X}','machine_name':MACHINES[machine],
         'format':'PE32+' if magic==0x20b else 'PE32','dll':bool(flags&0x2000),
         'sections':n,'hybrid_evidence':hybrid,'dynamic_reloc_table_present':dynamic_reloc,
         'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
         'scope':'header evidence only; not loader, Authenticode, code-generation, or pure-architecture certification'}

def inspect(path):
 return parse_bytes(Path(path).read_bytes())

def classify(host,process_machine,artifact_pe,expected_machine=X64,expected_role='exe'):
 if expected_role not in ('exe','dll'):raise ValueError('unknown artifact role')
 if artifact_pe['dll']!=(expected_role=='dll'):raise ValueError('artifact executable/DLL role mismatch')
 machine=artifact_pe['machine']
 if machine!=expected_machine:raise ValueError('artifact PE machine does not match required ABI')
 if artifact_pe['hybrid_evidence'] in ('explicit-machine-tag','CHPE-metadata-present','PE32-hybrid-status-unqualified'):
  raise ValueError('explicit or possible hybrid ABI is outside this gate')
 if host not in (X64,ARM64):raise ValueError('host not qualified by this gate')
 if machine==X64:
  if (host==X64 and process_machine!=0) or (host==ARM64 and process_machine not in (0,X64)):raise ValueError('x64 image conflicts with observed process machine')
  route='windows-x64-native-host' if host==X64 else 'windows-x64-on-arm64-compatibility'
 elif machine==ARM64:
  if host!=ARM64 or process_machine!=0:raise ValueError('ARM64 image conflicts with process/host evidence')
  route='windows-arm64-abi-observation-held'
 else:raise ValueError('image machine has no supported route')
 # Even a correct-looking ARM64 image is never promoted by this x64-only compiler gate.
 return {'route':route,'artifact_machine':machine,'host_machine':host,
         'reported_process_machine':process_machine,'native_arm64_qualified':False,
         'execution_verified':False,'scope':'architecture consistency only; successful actual output must be observed separately'}

def inprocess_pair(host,process_machine,caller,library):
 if caller['dll'] or not library['dll']:raise ValueError('caller and DLL roles required')
 if caller['machine']!=library['machine']:raise ValueError('caller and DLL ABIs differ')
 a=classify(host,process_machine,caller,expected_machine=caller['machine'],expected_role='exe')
 b=classify(host,process_machine,library,expected_machine=caller['machine'],expected_role='dll')
 if a['route']!=b['route'] or caller['machine']!=X64:raise ValueError('not a supported x64 caller/DLL route')
 return {'route':a['route'],'caller_sha256':caller['sha256'],'dll_sha256':library['sha256'],
         'abi_calls_verified':False,'native_arm64_qualified':False}

def query_process(handle=None):
 """Query actual Windows process handle, not environment variables or runner labels."""
 if os.name!='nt':raise RuntimeError('Windows process evidence unavailable on this host')
 from ctypes import wintypes as wt
 k=ctypes.WinDLL('kernel32.dll',use_last_error=True)
 current=k.GetCurrentProcess;current.argtypes=[];current.restype=wt.HANDLE
 process=wt.HANDLE(int(handle)) if handle is not None else current()
 probe=k.IsWow64Process2
 probe.argtypes=[wt.HANDLE,ctypes.POINTER(wt.USHORT),ctypes.POINTER(wt.USHORT)]
 probe.restype=wt.BOOL
 actual=wt.USHORT();native=wt.USHORT()
 if not probe(process,ctypes.byref(actual),ctypes.byref(native)):raise ctypes.WinError(ctypes.get_last_error())
 query=k.QueryFullProcessImageNameW
 query.argtypes=[wt.HANDLE,wt.DWORD,wt.LPWSTR,ctypes.POINTER(wt.DWORD)]
 query.restype=wt.BOOL
 buf=ctypes.create_unicode_buffer(32768);n=wt.DWORD(len(buf))
 if not query(process,0,buf,ctypes.byref(n)):raise ctypes.WinError(ctypes.get_last_error())
 return {'reported_process_machine':actual.value,'host_machine':native.value,'image_path':buf.value}


"""Observed child execution for separately authorized, trusted PE fixtures on Windows.
Uses documented suspended creation so even a very fast child can be inspected before it runs.
The Windows API path has not been exercised on this Linux development host.
"""
import ctypes,os,subprocess,tempfile
from pathlib import Path

def run_observed(exe,args,cwd,env,expected_host,expected_machine=X64,timeout=180):
 if os.name!='nt':raise RuntimeError('Windows process execution is not available on this host')
 import msvcrt
 from ctypes import wintypes as W
 executable=Path(exe).resolve(strict=True);before=inspect(executable)
 if before['machine']!=expected_machine or before['dll']:raise ValueError('wrong PE machine or role before invocation')
 if timeout<=0 or timeout>600:raise ValueError('invalid timeout')
 if any('\0' in str(x) for x in [executable,*args,cwd,*env.keys(),*env.values()]):raise ValueError('NUL in process arguments')
 class STARTUPINFO(ctypes.Structure):
  _fields_=[('cb',W.DWORD),('lpReserved',W.LPWSTR),('lpDesktop',W.LPWSTR),('lpTitle',W.LPWSTR),
    *[(name,W.DWORD) for name in ['dwX','dwY','dwXSize','dwYSize','dwXCountChars','dwYCountChars','dwFillAttribute','dwFlags']],
    ('wShowWindow',W.WORD),('cbReserved2',W.WORD),('lpReserved2',ctypes.POINTER(W.BYTE)),
    ('hStdInput',W.HANDLE),('hStdOutput',W.HANDLE),('hStdError',W.HANDLE)]
 class STARTUPINFOEX(ctypes.Structure):
  _fields_=[('StartupInfo',STARTUPINFO),('lpAttributeList',ctypes.c_void_p)]
 class PROCESS_INFORMATION(ctypes.Structure):
  _fields_=[('hProcess',W.HANDLE),('hThread',W.HANDLE),('dwProcessId',W.DWORD),('dwThreadId',W.DWORD)]
 k=ctypes.WinDLL('kernel32.dll',use_last_error=True)
 create=k.CreateProcessW
 create.argtypes=[W.LPCWSTR,W.LPWSTR,ctypes.c_void_p,ctypes.c_void_p,W.BOOL,W.DWORD,ctypes.c_void_p,W.LPCWSTR,ctypes.c_void_p,ctypes.POINTER(PROCESS_INFORMATION)]
 create.restype=W.BOOL
 init=k.InitializeProcThreadAttributeList;init.argtypes=[ctypes.c_void_p,W.DWORD,W.DWORD,ctypes.POINTER(ctypes.c_size_t)];init.restype=W.BOOL
 update=k.UpdateProcThreadAttribute;update.argtypes=[ctypes.c_void_p,W.DWORD,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_void_p];update.restype=W.BOOL
 delete=k.DeleteProcThreadAttributeList;delete.argtypes=[ctypes.c_void_p];delete.restype=None
 resume=k.ResumeThread;resume.argtypes=[W.HANDLE];resume.restype=W.DWORD
 wait=k.WaitForSingleObject;wait.argtypes=[W.HANDLE,W.DWORD];wait.restype=W.DWORD
 code=k.GetExitCodeProcess;code.argtypes=[W.HANDLE,ctypes.POINTER(W.DWORD)];code.restype=W.BOOL
 terminate=k.TerminateProcess;terminate.argtypes=[W.HANDLE,W.UINT];terminate.restype=W.BOOL
 close=k.CloseHandle;close.argtypes=[W.HANDLE];close.restype=W.BOOL
 command=ctypes.create_unicode_buffer(subprocess.list2cmdline([str(executable),*map(str,args)]))
 # Sorted explicit process environment; never inherit credentials implicitly.
 block=ctypes.create_unicode_buffer('\0'.join(f'{name}={val}' for name,val in sorted(env.items(),key=lambda x:x[0].upper()))+'\0\0')
 if len({n.upper() for n in env})!=len(env):raise ValueError('duplicate environment variables')
 with tempfile.TemporaryDirectory(dir=env.get('TEMP')) as temp:
  temp=Path(temp);out=temp/'stdout';err=temp/'stderr';run=None
  with open(os.devnull,'rb') as stdin,out.open('wb') as stdout,err.open('wb') as stderr:
   hs=[msvcrt.get_osfhandle(f.fileno()) for f in (stdin,stdout,stderr)]
   startup=STARTUPINFOEX();startup.StartupInfo.cb=ctypes.sizeof(startup);startup.StartupInfo.dwFlags=0x100
   startup.StartupInfo.hStdInput,startup.StartupInfo.hStdOutput,startup.StartupInfo.hStdError=hs
   pi=PROCESS_INFORMATION();started=False;finished=False;list_initialized=False
   attributes_size=ctypes.c_size_t()
   init(None,1,0,ctypes.byref(attributes_size))
   if not attributes_size.value:raise OSError('Failed to size process handle allowlist')
   attributes_buffer=ctypes.create_string_buffer(attributes_size.value)
   attributes=ctypes.cast(attributes_buffer,ctypes.c_void_p)
   startup.lpAttributeList=attributes
   allowed_handles=(W.HANDLE*3)(*hs)
   try:
    # Explicit PROC_THREAD_ATTRIBUTE_HANDLE_LIST, not ambient inherited handles.
    for h in hs:os.set_handle_inheritable(h,True)
    if not init(attributes,1,0,ctypes.byref(attributes_size)):raise ctypes.WinError(ctypes.get_last_error())
    list_initialized=True
    if not update(attributes,0,0x00020002,ctypes.cast(allowed_handles,ctypes.c_void_p),ctypes.sizeof(allowed_handles),None,None):
     raise ctypes.WinError(ctypes.get_last_error())
    # CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT
    if not create(str(executable),command,None,None,True,0x4|0x400|0x08000000|0x00080000,ctypes.cast(block,ctypes.c_void_p),str(cwd),ctypes.cast(ctypes.byref(startup),ctypes.c_void_p),ctypes.byref(pi)):
     raise ctypes.WinError(ctypes.get_last_error())
    started=True
    for h in hs:os.set_handle_inheritable(h,False)
    evidence=query_process(pi.hProcess)
    if evidence['host_machine']!=expected_host or not os.path.samefile(evidence['image_path'],executable):
     raise ValueError('unexpected actual process image/host')
    actual=inspect(evidence['image_path'])
    if actual['sha256']!=before['sha256']:raise ValueError('actual process image differs from pinned bytes')
    route=classify(evidence['host_machine'],evidence['reported_process_machine'],actual,expected_machine)
    if resume(pi.hThread)!=1:raise OSError('ResumeThread did not release exactly the initial suspend')
    status=wait(pi.hProcess,int(timeout*1000))
    if status==0x102:raise TimeoutError('actual child timed out')
    if status!=0:raise OSError('actual child wait failed')
    finished=True
    rc=W.DWORD()
    if not code(pi.hProcess,ctypes.byref(rc)):raise ctypes.WinError(ctypes.get_last_error())
    if inspect(executable)['sha256']!=before['sha256']:raise ValueError('child PE changed during execution')
    run={'rc':rc.value,'image':actual,'actual_image_matches':True,'process_executed':True,'architecture':route}
   finally:
    if list_initialized:delete(attributes)
    for h in hs:os.set_handle_inheritable(h,False)
    if started:
     if not finished:
      terminate(pi.hProcess,124);wait(pi.hProcess,5000)
     close(pi.hThread);close(pi.hProcess)
  if run is None:raise RuntimeError('no process result')
  return run,out.read_bytes(),err.read_bytes()

# CLI package smoke; only these two audited, non-model Stdio command branches may run.
def portable_smoke(exe, dumpbin, workspace):
    import json, re, shutil
    def require(ok, msg):
        if not ok: raise RuntimeError(msg)
    source_pins = {
        "workspace.blood": "a9d642e5b94c314f205ab6f8b0ce6b0a36983c92",
        "package.lock": "7026ef0f4816c7decdc06923b6b154a88ee65ea0",
        "cli/main.blood": "acea97cd39426e1ac015380e20ff53657d73a2b1",
        "cli/package.blood": "7e0fa355d287fee5a61bc9fb8e9dcbed498d212c",
        "src/main.blood": "7ddaf63fb5ce25b2c63fcf888872ecf1282b879c",
        "src/metal.blood": "0971d5294a6c49586ee472d574d28862e156f118",
        "src/package.blood": "f63a9a06cebf9225e5982ebb9092aabbb70e3f3f",
        "src/metal_bridge.h": "2c31fd9ca345568c132af5c1a0fa13fc6405a413",
        ".proof/windows-028-cpu/src/win_bridge.c": "80719e5572a38f64b5e077af59fe9e7f8803cabc",
        ".proof/windows-028-cpu/src/package.blood": "518389f1da4e5e001e80043150096b0fe8710f45"
}
    for name, pin in source_pins.items():
        data=subprocess.check_output(["git","show","HEAD:"+name],cwd=workspace)
        require(hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==pin,"Exact reviewed source mismatch")
    inspect_built=inspect(exe)
    require(inspect_built["machine"]==X64 and not inspect_built["dll"],"Unexpected executable role")
    listed=subprocess.check_output([dumpbin,"/nologo","/dependents",str(exe)],text=True)
    deps=sorted(set(m.lower() for m in re.findall(r"(?im)^\s*([a-z0-9_.-]+\.dll)\s*$",listed)))
    require(deps and "kernel32.dll" in deps,"Missing PE import report")
    root=Path(os.environ["SystemRoot"])
    system=root/"System32"
    # Fail closed on unknown/non-system direct dependency. API sets are Windows loader contracts.
    missing=[n for n in deps if not n.startswith(("api-ms-win-","ext-ms-win-")) and not (system/n).is_file()]
    require(not missing,"External runtime DLL(s) not present in System32: "+",".join(missing))
    print("CLI_DEPENDENCIES",json.dumps({"direct_dlls":deps,"missing_system_dlls":missing,"api_sets":[n for n in deps if n.startswith(("api-ms-win-","ext-ms-win-"))],"compiler_or_bridge_sidecar":False}))
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as d:
        sandbox=Path(d);package=sandbox/"bare";package.mkdir()
        consumer=package/"blood_cpp.exe";shutil.copyfile(exe,consumer)
        require(set(x.name for x in package.iterdir())=={"blood_cpp.exe"},"Unexpected package sidecar")
        require(inspect(consumer)==inspect_built,"Copied binary differs from built binary")
        cwd=sandbox/"work";cwd.mkdir()
        tmp=sandbox/"temp";tmp.mkdir()
        home=sandbox/"home";home.mkdir()
        # Explicit synthetic environment; no inherited runner credentials, developer paths or model paths.
        env={"SystemRoot":str(root),"WINDIR":str(root),"SystemDrive":root.drive,"ComSpec":str(system/"cmd.exe"),
             "PATH":str(system)+";"+str(root),"PATHEXT":".COM;.EXE;.BAT;.CMD","TEMP":str(tmp),"TMP":str(tmp),
             "HOME":str(home),"USERPROFILE":str(home),"LOCALAPPDATA":str(home),"APPDATA":str(home),"BLOOD_OFFLINE":"1"}
        expectations={"--help":(662,"7ecb36c850dbd4fe2d5896a88e2955fc2637af6204d631564d7cca464d39db23"),
                      "--version":(16,"db8e79b57cbe5d768464a19164e9bab275a3cd5386c0de8eb779887806584169")}
        for arg,(n,h) in expectations.items():
            receipt,out,err=run_observed(consumer,[arg],cwd,env,X64,X64,timeout=20)
            norm=out.replace(b"\r\n",b"\n")
            require(receipt["rc"]==0 and receipt["actual_image_matches"] and receipt["process_executed"],"CLI command did not finish normally")
            require(receipt["architecture"]["route"]=="windows-x64-native-host","Unexpected execution architecture")
            require(not err and len(norm)==n and hashlib.sha256(norm).hexdigest()==h,"CLI output mismatches reviewed source oracle")
            print("CLI_SMOKE",json.dumps({"arg":arg,"exit":receipt["rc"],"observed":receipt["architecture"],"actual_image_matches":True,
                  "exe_sha256":receipt["image"]["sha256"],"stdout_bytes":len(out),"stdout_sha256":hashlib.sha256(out).hexdigest(),
                  "normalized_bytes":len(norm),"normalized_sha256":hashlib.sha256(norm).hexdigest(),"stderr_bytes":len(err),"text":norm.decode()}))
        require(inspect(consumer)==inspect_built and set(x.name for x in package.iterdir())=={"blood_cpp.exe"},"Package modified by smoke")
        print("PORTABLE_SMOKE_OK",json.dumps({"bare_exe_only":True,"matched_previously_built_sha":inspect_built["sha256"]=="dd31173ac3e22cc483cfd7795a2af75d67a52a86c8a655c2c3ec17c274834710","sha256":inspect_built["sha256"],"bytes":inspect_built["bytes"],"model_inputs":0,"scope":"help and version only; not clean-machine model or network qualification"}))

if __name__ == "__main__":
    import sys
    if len(sys.argv)!=4:
        raise SystemExit("Usage: check_028_current_main_cli_smoke.py EXE DUMPBIN WORKSPACE")
    portable_smoke(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
