"""Package exact verified .28 Windows CLI. Only source/output metadata; no model or runtime bundling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import zipfile

EXE_HASH = "dd31173ac3e22cc483cfd7795a2af75d67a52a86c8a655c2c3ec17c274834710"
SOURCE_BASE = "4df95b07c96d02cba98b1c9148bdc2aa0765f1c4"
MANIFEST_HASH = "368c515d4affb9b2f02fde4320299a65159e2e136a33bc2f886d8e987417de68"
LOCK_HASH = "e06ca15c9fb18203e290ff0a68eebeac77702506cf8496b31180d8a4f73b5498"
PINNED = {
    "blood_cpp.exe": (687104, EXE_HASH),
    "LICENSE-llama.blood.txt": (1063, "0e71865c610be0e2c5a158e97797b26cd86347d134c23812c57c0b5c192f453f"),
    "LICENSE-Blood.txt": (1064, "b1fe69afe2f6fe0884efc8936dab69bbdf3a319b3828a965ee1304fbd6a60021"),
    "THIRD-PARTY-NOTICES-Blood.md": (27971, "64e61d840d0c7d7ed629eccf392f2845a9e1ab32f03d3ea94bc3eb0575fc179d"),
    "UNICODE-LICENSE-Blood.txt": (1995, "e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96"),
}
README = """llama.blood 1.0.0 - experimental Windows x64 CLI RC

Built with Blood 0.0.28, Windows x64 compiler #905363dd, store #b6a0044a.
This is a short-lived experimental CI candidate, not an official upstream release.

Minimum runtime:
- A currently supported x64 Windows installation. The build and EXE-only smoke
  were verified on hosted Windows Server 2025 x64; older Windows, ARM64 and
  clean consumer Windows installations have not been independently qualified.
- Microsoft Visual C++ v14 x64 redistributable at least as recent as the build
  tools (14.52 on tested host) if VCRUNTIME140.dll is not already present.
  Official Microsoft instructions:
  https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist
  The redistributable and other runtime binaries are not included.

Open a terminal in this folder:
  .\\blood_cpp.exe --help
  .\\blood_cpp.exe --version

The standalone executable starts without a separate Blood compiler, bridge
DLL or GPU sidecar on the tested host. No model weights are included. Actual
inference, GPU behavior, server/network functionality, or full model parity
have not been verified by the package tests; do not treat this as a release.
A compatible, legally obtained independent model is required for inference.

Verify files against SHA256SUMS.txt. The original project MIT notice and
official Blood compiler/runtime distribution notices accompany the executable.
Inspect PROVENANCE.json and the referenced CI runs for qualified test scope.
""".encode()

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def pinned(name, data):
    expected = PINNED[name]
    require((len(data), sha(data)) == expected, "Pin mismatch: " + name)

def manifest(payload):
    return "".join(sha(data) + "  " + name + "\n" for name, data in sorted(payload.items())).encode()

def pack(exe, staged_tool, workspace, out):
    workspace = workspace.resolve()
    project = subprocess.check_output(["git", "show", "HEAD:LICENSE"], cwd=workspace)
    data = {
        "blood_cpp.exe": exe.read_bytes(),
        "LICENSE-llama.blood.txt": project,
        "LICENSE-Blood.txt": (staged_tool/"LICENSE").read_bytes(),
        "THIRD-PARTY-NOTICES-Blood.md": (staged_tool/"THIRD-PARTY-NOTICES.md").read_bytes(),
        "UNICODE-LICENSE-Blood.txt": (staged_tool/"UNICODE-LICENSE.txt").read_bytes(),
        "README-Windows.txt": README,
    }
    for name in PINNED:
        pinned(name, data[name])
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    require(subprocess.run(["git","merge-base","--is-ancestor",SOURCE_BASE,head],cwd=workspace).returncode==0,"Wrong verified ancestry")
    require(sha(subprocess.check_output(["git","show","HEAD:workspace.blood"],cwd=workspace))==MANIFEST_HASH,"Wrong manifest")
    require(sha(subprocess.check_output(["git","show","HEAD:package.lock"],cwd=workspace))==LOCK_HASH,"Wrong lock")
    info={"source_base": SOURCE_BASE, "package_workflow_commit": head, "binary_sha256": EXE_HASH,
          "binary_size":687104,"app_version":"1.0.0","blood_version":"0.0.28",
          "windows_compiler":"#905363dd","store":"#b6a0044a",
          "source_manifest_sha256":MANIFEST_HASH,"dependency_lock_sha256":LOCK_HASH,
          "prior_native_smoke":"https://github.com/JukeNews/llama.blood/actions/runs/52794869394",
          "prior_build":"https://github.com/JukeNews/llama.blood/actions/runs/52793915172",
          "scope":"experimental native Windows x64 CLI only; no model, runtime or release claim"}
    data["PROVENANCE.json"]=(json.dumps(info,indent=2,sort_keys=True)+"\n").encode()
    data["SHA256SUMS.txt"]=manifest(data)
    with zipfile.ZipFile(out,"x") as z:
        for name,payload in sorted(data.items()):
            item=zipfile.ZipInfo(name,(2026,12,30,0,0,0))
            item.external_attr=0o100644<<16
            item.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(item,payload)
    print("RC_PACKAGED",json.dumps({"zip_sha256":sha(out.read_bytes()),"zip_bytes":out.stat().st_size,"exe_sha256":EXE_HASH,"members":sorted(data)}))

def verify(archive,destination,expected_head=None):
    allowed=set(PINNED)|{"README-Windows.txt","PROVENANCE.json","SHA256SUMS.txt"}
    require(not destination.exists(),"Extraction destination already exists")
    with zipfile.ZipFile(archive) as z:
        entries=z.infolist()
        names=[e.filename for e in entries]
        require(len(names)==len(allowed) and set(names)==allowed,"Unexpected or duplicate package files")
        require(all(not e.is_dir() and stat.S_IFMT((e.external_attr>>16)&0xffff) in (0,stat.S_IFREG) and e.file_size<=800000 for e in entries),"Invalid ZIP file types or size")
        require(z.testzip() is None,"Corrupt ZIP")
        data={name:z.read(name) for name in names}
    for name in PINNED:
        pinned(name,data[name])
    require(data["README-Windows.txt"]==README,"README mismatch")
    info=json.loads(data["PROVENANCE.json"])
    require(info["source_base"]==SOURCE_BASE and info["binary_sha256"]==EXE_HASH and info["binary_size"]==687104 and info["blood_version"]=="0.0.28" and info["source_manifest_sha256"]==MANIFEST_HASH and info["dependency_lock_sha256"]==LOCK_HASH,"Wrong provenance")
    if expected_head is not None:
        require(info["package_workflow_commit"]==expected_head,"Unexpected workflow commit")
    sums=data.pop("SHA256SUMS.txt")
    require(sums==manifest(data),"Checksum coverage or bytes mismatch")
    data["SHA256SUMS.txt"]=sums
    destination.mkdir(parents=True)
    for name,bytes_ in data.items():
        (destination/name).write_bytes(bytes_)
    print("RC_EXTRACT_VERIFIED",json.dumps({"zip_sha256":sha(archive.read_bytes()),"zip_bytes":archive.stat().st_size,"exe_sha256":sha((destination/"blood_cpp.exe").read_bytes()),"exe_bytes":(destination/"blood_cpp.exe").stat().st_size,"members":sorted(data),"provenance":info}))
    return destination/"blood_cpp.exe"

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    b=sub.add_parser("pack")
    for n in ["exe","tool","workspace","out"]:b.add_argument(n,type=Path)
    c=sub.add_parser("verify")
    c.add_argument("archive",type=Path);c.add_argument("destination",type=Path);c.add_argument("--head")
    a=p.parse_args()
    if a.command=="pack":pack(a.exe,a.tool,a.workspace,a.out)
    else:verify(a.archive,a.destination,a.head)
if __name__=="__main__":main()
