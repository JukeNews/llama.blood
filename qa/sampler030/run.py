"""Native Windows AMD64 Blood 0.0.30 sampler-only test. No model, GPU or network."""
import ctypes,hashlib,json,os,platform,shutil,struct,sys
from pathlib import Path
from stage030 import stage,sha,need,run
ROOT=Path(__file__).resolve().parents[2]
PINS={"src/sampler.blood":"aec7d39901871e57e6ad6ff6a4af6bfe16d7dea93722be37e75a853e659cb226","src/sampler_tests.blood":"9824733ba75255d13124630bb17959b25ecda47d9fc75bf3ce900ad2488a96cc","src/metal.blood":"029c89fefaff3c866ef4c84774969f909685fb534fc6004871c8cf999a55a225","qa/sampler030/upstream_sampler.fixture":"e2cd43a7e1573d4451d2686d33b43521933e58afddb818fb8eb1c7eb55e72d29","qa/sampler030/upstream_tests.fixture":"f1d8f4a5937784648d7f65c6f4aed4b0133efb2bbff036feb08ca9eacb5379a7","qa/sampler030/upstream_metal.fixture":"93489c84d68834d0878fd3a58e0c6333bc485895e7a58c6ac5b61cd77d804586","LICENSE":"0e71865c610be0e2c5a158e97797b26cd86347d134c23812c57c0b5c192f453f"}
def check():
 for n,h in PINS.items():need(sha(ROOT/n)==h,"source digest differs: "+n)
def main():
 need(os.name=="nt" and platform.machine().lower() in ("amd64","x86_64") and struct.calcsize("P")==8,"native x64 runner")
 a,b=ctypes.c_ushort(),ctypes.c_ushort();k=ctypes.WinDLL("kernel32",use_last_error=True);k.GetCurrentProcess.restype=ctypes.c_void_p;k.IsWow64Process2.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ushort),ctypes.POINTER(ctypes.c_ushort)]
 need(k.IsWow64Process2(k.GetCurrentProcess(),ctypes.byref(a),ctypes.byref(b)) and a.value==0 and b.value==0x8664,"not native AMD64")
 check();archive,tc,scratch=map(Path,sys.argv[1:4]);profile=json.loads(Path(__file__).with_name("full-census.json").read_text());stage(archive,tc,profile)
 for name in profile["profile"]["exe"]:
  script=scratch/"verify-signature.ps1";script.write_text("param([string]$p) $s=Get-AuthenticodeSignature -LiteralPath $p; if ($s.Status -ne 'Valid' -or !$s.TimeStamperCertificate -or $s.SignerCertificate.Subject -notmatch 'Anomaly Innovations') { exit 1 }; Write-Output 'Official signed compiler trust PASS'",encoding="utf-8")
  run(["pwsh","-NoProfile","-File",script,tc/name],os.environ.copy(),scratch)
 allowed={"PATH","SYSTEMROOT","WINDIR","COMSPEC","PATHEXT","INCLUDE","LIB","LIBPATH","PROGRAMFILES","PROGRAMFILES(X86)","PROGRAMW6432","SYSTEMDRIVE","VSINSTALLDIR","VCINSTALLDIR","VCTOOLSINSTALLDIR","WINDOWSSDKDIR","WINDOWSSDKVERSION","UNIVERSALCRTSDKDIR","UCRTVERSION"}
 envbase={n.upper():v for n,v in os.environ.items() if n.upper() in allowed}
 compiler=tc/"bin/blood.exe";counts={}
 snapshots=(("owner","src/sampler.blood","src/sampler_tests.blood","src/metal.blood",13),("upstream","qa/sampler030/upstream_sampler.fixture","qa/sampler030/upstream_tests.fixture","qa/sampler030/upstream_metal.fixture",14))
 for label,src,test,metal,count in snapshots:
  d=scratch/label;d.mkdir();work=d/"workspace";q=work/"sampler";q.mkdir(parents=True)
  shutil.copyfile(ROOT/src,q/"sampler.blood");shutil.copyfile(ROOT/test,q/"sampler_tests.blood")
  snippet=b"namespace bcpp\n\npub struct GpuError { pub message: str }\n"
  raw=(ROOT/metal).read_bytes();need(b"namespace bcpp" in raw and b"pub struct GpuError { pub message: str }" in raw and hashlib.sha256(snippet).hexdigest()=="08f1f2aafb2ce3114668be7d4503aca9cb649ba38e112c688386f4b32d647eb3","type extraction differs")
  (q/"error_type.blood").write_bytes(snippet);(work/"workspace.blood").write_bytes(b'Workspace { members:["sampler"], toolchain:"0.0.30" }\n');(q/"package.blood").write_bytes(b'Package { name:"bcpp", caps:[] }\n')
  for n in ("home","tmp","cache"):(d/n).mkdir()
  env=envbase.copy();env.update(HOME=str(d/"home"),USERPROFILE=str(d/"home"),LOCALAPPDATA=str(d/"home"),APPDATA=str(d/"home"),TEMP=str(d/"tmp"),TMP=str(d/"tmp"),BLOOD_PKG_CACHE=str(d/"cache"),BLOOD_TOOLCHAIN="local",BLOOD_STD_STORE=str(tc/"share/blood/std-store"),BLOOD_CC=os.environ["BLOOD_CC"],BLOOD_OFFLINE="1",BLOOD_NO_VERDICT_CACHE="1",SOURCE_DATE_EPOCH="0")
  need(run([compiler,"--version"],env,work).strip()==profile["expected_upstream_banner"],"compiler banner")
  run([compiler,"check","--offline"],env,work)
  t=run([compiler,"test","--engine","native","--release","--offline"],env,work,timeout=600)
  need(f"picked={count} executed={count} passed={count} failed=0 skipped=0 refused=0" in t,"unexpected native sampler test census")
  counts[label]=count
 check()
 print(json.dumps({"scope":"native Windows x64 llama sampler only, no model/inference/GPU","compiler":profile["expected_upstream_banner"],"archive":profile["profile"]["archive_sha256"],"store":profile["store"],"host_machine":hex(b.value),"owner_native":counts["owner"],"upstream_native":counts["upstream"],"release":False},sort_keys=True))
if __name__=="__main__":main()
