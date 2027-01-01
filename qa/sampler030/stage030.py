"""Isolated official Windows compiler and SongBridge component canary; never publishes."""
import ctypes,hashlib,json,os,platform,re,shutil,struct,subprocess,sys,tempfile,zipfile
from pathlib import Path
from census_blood030_windows import census,canonical,digest
def need(ok,why):
 if not ok:raise RuntimeError(why)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stage(archive,dest,pin):
 actual=census(archive)
 need(actual==pin,"official archive census differs from independent pin")
 dest.mkdir()
 with zipfile.ZipFile(archive) as z:
  for name,row in pin["member_rows"].items():
   if name==".blood-proof-mtimes":continue
   p=dest.joinpath(*name.split("/"));p.parent.mkdir(parents=True,exist_ok=True)
   with p.open("xb") as f,z.open(name) as s:shutil.copyfileobj(s,f)
   need(p.stat().st_size==row["bytes"] and sha(p)==row["sha256"],"staged file differs")
 for path,n,h,t in pin["store_rows"]:
  p=dest/"share/blood/std-store"/path
  if t is not None:
   os.utime(p,ns=(p.stat().st_atime_ns,int(t)))
   need(p.stat().st_mtime_ns==int(t),"proof timestamp restoration differs")
  need(p.stat().st_size==n and sha(p)==h,"store mismatch")
 need(len([s for s in dest.rglob("*") if s.is_file()])==88,"staged file count mismatch")
 return actual
def pe_x64(path):
 with path.open("rb") as f:
  dos=f.read(64);need(dos[:2]==b"MZ","not PE")
  f.seek(struct.unpack_from("<I",dos,60)[0]);h=f.read(26)
  need(h[:4]==b"PE\0\0" and struct.unpack_from("<H",h,4)[0]==0x8664 and struct.unpack_from("<H",h,24)[0]==0x20b,"not AMD64 PE32+")
def run(argv,env,cwd,timeout=240):
 r=subprocess.run([str(x) for x in argv],env=env,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)
 t=r.stdout.decode("utf-8","replace");print(t,end="",flush=True);need(r.returncode==0,"command failed: "+str(argv[0].name if isinstance(argv[0],Path) else argv[0]));return t
