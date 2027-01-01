"""One bounded diagnostic for original owner native-dev 32000 equal-winners test.
Exact test and assertions unchanged; compiler-recommended per-test 60 second allowance.
No VM, other sampler suite, weights, inference, GPU, model/cache data, or publication.
"""
import hashlib,json,os,platform,shutil,struct,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PINS={
 "src/sampler.blood":"aec7d39901871e57e6ad6ff6a4af6bfe16d7dea93722be37e75a853e659cb226",
 "src/sampler_tests.blood":"9824733ba75255d13124630bb17959b25ecda47d9fc75bf3ce900ad2488a96cc",
 "src/metal.blood":"029c89fefaff3c866ef4c84774969f909685fb534fc6004871c8cf999a55a225",
 "LICENSE":"0e71865c610be0e2c5a158e97797b26cd86347d134c23812c57c0b5c192f453f",
 "qa/sampler030-arm64/census_arm.py":"60fb933453a9d5e0dddef6c6349734ef1daa0e4cd1d1b2b02d1ecc499ffe72b6",
 "qa/sampler030-arm64/linux-profile.json":"65088aa6a9e1a1806522bcd65673791bda1c25504b71d2edb6b4c20a531bb598",
}
TARGET="bcpp.a banned token is never drawn among 32000 equal winners"
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def check():
 for n,h in PINS.items():
  p=ROOT/n;need(p.is_file() and not p.is_symlink() and sha(p)==h,"source pin: "+n)
def run(args,env,cwd,timeout=180):
 q=subprocess.run([str(x) for x in args],cwd=cwd,env=env,capture_output=True,timeout=timeout)
 t=(q.stdout+q.stderr).decode("utf-8","replace");print(t,end="",flush=True)
 need(q.returncode==0,"preflight command failed")
 return t
def main():
 need(platform.system()=="Linux" and platform.machine()=="aarch64" and os.environ.get("RUNNER_ARCH")=="ARM64" and struct.calcsize("P")==8 and not sys.flags.optimize,"native Linux ARM64 required")
 check()
 from census_arm import census,native_header
 with Path("/proc/self/exe").open("rb") as f:native_header(f.read(64),"linux-arm64")
 archive,work=map(lambda s:Path(s).resolve(strict=True),sys.argv[1:3])
 profile=json.loads((HERE/"linux-profile.json").read_text());tc=work/"toolchain"
 census(archive,"linux-arm64",tc,profile)
 for n in ("blood","blood-dev"):
  with (tc/n).open("rb") as f:native_header(f.read(64),"linux-arm64")
 compiler=tc/"blood";cc=Path(os.environ["BLOOD_CC"]);need(cc.is_absolute() and cc.is_file(),"native Clang absent")
 project=work/"owner"/"workspace";q=project/"sampler";q.mkdir(parents=True)
 for path,name in (("src/sampler.blood","sampler.blood"),("src/sampler_tests.blood","sampler_tests.blood")):
  shutil.copyfile(ROOT/path,q/name);need(sha(q/name)==PINS[path],"staged original source differs")
 snippet=b"namespace bcpp\n\npub struct GpuError { pub message: str }\n"
 raw=(ROOT/"src/metal.blood").read_bytes()
 need(raw.count(b"namespace bcpp")==1 and raw.count(b"pub struct GpuError { pub message: str }")==1 and hashlib.sha256(snippet).hexdigest()=="08f1f2aafb2ce3114668be7d4503aca9cb649ba38e112c688386f4b32d647eb3","isolated error type differs")
 (q/"error_type.blood").write_bytes(snippet)
 (project/"workspace.blood").write_bytes(b'Workspace { members:["sampler"], toolchain:"0.0.30" }\n')
 (q/"package.blood").write_bytes(b'Package { name:"bcpp", caps:[] }\n')
 need({p.relative_to(project).as_posix() for p in project.rglob("*") if p.is_file()}=={"workspace.blood","sampler/sampler.blood","sampler/sampler_tests.blood","sampler/package.blood","sampler/error_type.blood"},"unexpected source/model inputs")
 need((ROOT/"src/sampler_tests.blood").read_bytes().count(b'test "a banned token is never drawn among 32000 equal winners"')==1,"original target not unique")
 for n in ("home","tmp","cache"):(work/n).mkdir()
 env={"HOME":str(work/"home"),"TMPDIR":str(work/"tmp"),"PATH":str(cc.parent)+":/usr/bin:/bin:/usr/sbin",
      "BLOOD_PKG_CACHE":str(work/"cache"),"BLOOD_TOOLCHAIN":"local","BLOOD_STD_STORE":str(tc/"std-store"),
      "BLOOD_CC":str(cc),"BLOOD_OFFLINE":"1","BLOOD_NO_VERDICT_CACHE":"1","SOURCE_DATE_EPOCH":"0"}
 need(run([cc,"-dumpmachine"],env,project).strip().startswith("aarch64"),"native Clang target")
 need(run([compiler,"--version"],env,project).strip()==profile["banner"],"compiler banner")
 need(run([compiler,"check","--offline"],env,project).strip()=="ok: check","source check")
 help_text=run([compiler,"test","--help"],env,project)
 need("--timeout SEC|TEST=SEC" in help_text and "--slowest N" in help_text and "--list" in help_text,"missing documented controls")
 # The compiler's own suggested rerun uses this fully-qualified positional test.
 # --exact belongs to -k filters, not positional targets. List and fence one case first.
 selected=run([compiler,"test",TARGET,"--list","--offline"],env,project)
 need(TARGET in selected and "listed=1" in selected,"expected exactly one named test")
 args=[compiler,"test",TARGET,"--engine","native","--dev","--offline","--timeout="+TARGET+"=60","--slowest","1"]
 t0=time.monotonic()
 result=subprocess.run([str(x) for x in args],cwd=project,env=env,capture_output=True,timeout=180)
 elapsed=time.monotonic()-t0
 out=(result.stdout+result.stderr).decode("utf-8","replace")
 print(out,end="",flush=True)
 expected="picked=1 executed=1 passed=1 failed=0 skipped=0 refused=0"
 success=result.returncode==0 and expected in out
 check();need(sha(q/"sampler.blood")==PINS["src/sampler.blood"] and sha(q/"sampler_tests.blood")==PINS["src/sampler_tests.blood"] and (q/"error_type.blood").read_bytes()==snippet,"staged source changed")
 print(json.dumps({"scope":"one original owner native-dev sampler test with 60s compiler-documented per-test timeout; no default-mode or full-suite claim",
      "prior_default_failure":"https://github.com/JukeNews/llama.blood/actions/runs/53101545455","prior_parser_only_attempt":"https://github.com/JukeNews/llama.blood/actions/runs/53102034662","prior_default_timeout_seconds":30,
      "target":TARGET,"compiler_timeout_seconds":60,"compiler":profile["banner"],"compiler_sha256":profile["members"]["blood"]["sha256"],
      "store_sha256":profile["store_sha256"],"host":platform.machine(),"command_wall_seconds_including_compilation":round(elapsed,3),
      "result_exit":result.returncode,"passed_one":success,"source_sha256":{n:h for n,h in PINS.items() if n.startswith("src/")},
      "timing_output":out.splitlines(),"release":False},sort_keys=True),flush=True)
 need(success,"single actual test not qualified with 60s allowance")
if __name__=="__main__":main()
