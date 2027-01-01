"""Native ARM64 .30 pure sampler RELEASE-mode parity; synthetic logits only.
No weights, inference pipeline, GPU, real cache, model download, or publication.
"""
import hashlib,json,os,platform,shutil,struct,subprocess,sys
from pathlib import Path
from census_arm import census,native_header
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PINS={"src/sampler.blood":"aec7d39901871e57e6ad6ff6a4af6bfe16d7dea93722be37e75a853e659cb226","src/sampler_tests.blood":"9824733ba75255d13124630bb17959b25ecda47d9fc75bf3ce900ad2488a96cc","src/metal.blood":"029c89fefaff3c866ef4c84774969f909685fb534fc6004871c8cf999a55a225","qa/sampler030/upstream_sampler.fixture":"e2cd43a7e1573d4451d2686d33b43521933e58afddb818fb8eb1c7eb55e72d29","qa/sampler030/upstream_tests.fixture":"f1d8f4a5937784648d7f65c6f4aed4b0133efb2bbff036feb08ca9eacb5379a7","qa/sampler030/upstream_metal.fixture":"93489c84d68834d0878fd3a58e0c6333bc485895e7a58c6ac5b61cd77d804586","LICENSE":"0e71865c610be0e2c5a158e97797b26cd86347d134c23812c57c0b5c192f453f"}
PINS.update({
 "qa/sampler030-arm64/census_arm.py":"60fb933453a9d5e0dddef6c6349734ef1daa0e4cd1d1b2b02d1ecc499ffe72b6",
 "qa/sampler030-arm64/linux-profile.json":"65088aa6a9e1a1806522bcd65673791bda1c25504b71d2edb6b4c20a531bb598",
 "qa/sampler030-arm64/mac-profile.json":"a25e76cded1ee90cf50364f675d44f30746fefb97f9e50693d2198a811db0fad",
})
def need(ok,why):
 if not ok:raise RuntimeError(why)
def sha(p):
 with Path(p).open("rb") as s:return hashlib.file_digest(s,"sha256").hexdigest()
def check():
 for n,h in PINS.items():
  p=ROOT/n;need(p.is_file() and not p.is_symlink() and sha(p)==h,"source digest differs: "+n)
def run(args,env,cwd,timeout=300):
 r=subprocess.run([str(x) for x in args],cwd=cwd,env=env,capture_output=True,timeout=timeout)
 t=(r.stdout+r.stderr).decode("utf-8","replace");print(t,end="",flush=True)
 need(r.returncode==0,"command failed: "+str(args[0]));return t
def main():
 need(os.environ.get("RUNNER_ARCH")=="ARM64" and struct.calcsize("P")==8 and not sys.flags.optimize,"native ARM64 host required")
 system=platform.system()
 if system=="Linux":
  target="linux-arm64";profile_name="linux-profile.json";need(platform.machine()=="aarch64","Linux ARM64 required")
  with Path("/proc/self/exe").open("rb") as f:native_header(f.read(64),target)
 elif system=="Darwin":
  target="macos-arm64";profile_name="mac-profile.json";need(platform.machine()=="arm64","macOS ARM64 required")
  trans=subprocess.run(["/usr/sbin/sysctl","-in","sysctl.proc_translated"],capture_output=True,text=True)
  need(trans.returncode==0 and trans.stdout.strip() in ("","0"),"Rosetta or unknown translation")
 else:raise RuntimeError("unsupported target")
 check();archive,work=map(lambda s:Path(s).resolve(strict=True),sys.argv[1:3])
 profile=json.loads((HERE/profile_name).read_text())
 tc=work/"toolchain";census(archive,target,tc,profile)
 for n in ("blood","blood-dev"):
  p=tc/n
  with p.open("rb") as f:native_header(f.read(64),target)
  if system=="Darwin":
   need(run(["/usr/bin/lipo","-archs",p],os.environ.copy(),work).strip()=="arm64","expected thin compiler ARM64")
   run(["/usr/bin/codesign","--verify","--strict",p],os.environ.copy(),work)
 cc=Path(os.environ["BLOOD_CC"]);need(cc.is_absolute() and cc.is_file(),"host Clang required")
 compiler=tc/"blood";counts={}
 snapshots=(("owner","src/sampler.blood","src/sampler_tests.blood","src/metal.blood",13),
            ("upstream","qa/sampler030/upstream_sampler.fixture","qa/sampler030/upstream_tests.fixture","qa/sampler030/upstream_metal.fixture",14))
 snippet=b"namespace bcpp\n\npub struct GpuError { pub message: str }\n"
 need(hashlib.sha256(snippet).hexdigest()=="08f1f2aafb2ce3114668be7d4503aca9cb649ba38e112c688386f4b32d647eb3","isolated type pin")
 for label,src,test,metal,count in snapshots:
  d=work/label;d.mkdir();project=d/"workspace";q=project/"sampler";q.mkdir(parents=True)
  for path,name in ((src,"sampler.blood"),(test,"sampler_tests.blood")):
   shutil.copyfile(ROOT/path,q/name)
   need(sha(q/name)==PINS[path],"staged exact fixture")
  raw=(ROOT/metal).read_bytes()
  need(raw.count(b"namespace bcpp")==1 and raw.count(b"pub struct GpuError { pub message: str }")==1,"exact isolated error type")
  (q/"error_type.blood").write_bytes(snippet)
  (project/"workspace.blood").write_bytes(b'Workspace { members:["sampler"], toolchain:"0.0.30" }\n')
  (q/"package.blood").write_bytes(b'Package { name:"bcpp", caps:[] }\n')
  need({p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}=={"workspace.blood","sampler/sampler.blood","sampler/sampler_tests.blood","sampler/package.blood","sampler/error_type.blood"},"no extra source or model inputs")
  for n in ("home","tmp","cache"):(d/n).mkdir()
  env={"HOME":str(d/"home"),"TMPDIR":str(d/"tmp"),"PATH":str(cc.parent)+":/usr/bin:/bin:/usr/sbin",
       "BLOOD_PKG_CACHE":str(d/"cache"),"BLOOD_TOOLCHAIN":"local","BLOOD_STD_STORE":str(tc/"std-store"),
       "BLOOD_CC":str(cc),"BLOOD_OFFLINE":"1","BLOOD_NO_VERDICT_CACHE":"1","SOURCE_DATE_EPOCH":"0"}
  if system=="Darwin":
   env.update(SDKROOT=os.environ["SDKROOT"],DEVELOPER_DIR=os.environ["DEVELOPER_DIR"])
   need(Path(env["SDKROOT"]).is_dir(),"Mac SDK unavailable")
  else:need(run([cc,"-dumpmachine"],env,project).strip().startswith("aarch64"),"native target Clang required")
  need(run([compiler,"--version"],env,project).strip()==profile["banner"],"compiler banner differs")
  need(run([compiler,"check","--offline"],env,project).strip()=="ok: check","source check")
  results={}
  # Exact native-release comparator to the existing Windows proof. The failed
  # default additional-mode run (53101545455) remains independent evidence.
  for engine,mode in (("native","--release"),):
   t=run([compiler,"test","--engine",engine,mode,"--offline"],env,project,timeout=600)
   need(f"picked={count} executed={count} passed={count} failed=0 skipped=0 refused=0" in t,"native/VM sampler test census differs: "+label)
   results[engine+" "+mode]=count
  need(sha(q/"sampler.blood")==PINS[src] and sha(q/"sampler_tests.blood")==PINS[test] and (q/"error_type.blood").read_bytes()==snippet,"staged sources changed")
  counts[label]=results
 check()
 print(json.dumps({"scope":"standalone llama.blood pure synthetic native RELEASE-mode comparator only; no model/inference/GPU/provider/cache data or publication",
      "additional_modes_default_run":"53101545455 (separate non-green exploratory native-dev/VM run; not part of release-mode proof)",
      "host":system+" "+platform.machine(),"compiler":profile["banner"],"compiler_sha256":profile["members"]["blood"]["sha256"],
      "archive":profile["archive_sha256"],"store_sha256":profile["store_sha256"],"store_files":profile["store_files"],
      "owner_ref":"75d3988981936a141144d25f2130d9523bdf4f5e","upstream_ref":"7accbc030a445b399b7f8cfc548fdd378aa971d1",
      "source_sha256":{n:h for n,h in PINS.items() if n.startswith(("src/","qa/sampler030/"))},"isolated_type_sha256":hashlib.sha256(snippet).hexdigest(),
      "tests":counts,"release":False},sort_keys=True))
if __name__=="__main__":main()
