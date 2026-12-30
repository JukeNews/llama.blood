#!/usr/bin/env python3
"""Materialize exact raw Git objects in a NEW disposable stage. No checkout edits."""
from __future__ import annotations
import argparse, hashlib, json, os, re, shutil, stat, subprocess
from dataclasses import dataclass
from pathlib import Path

ROOTS=("workspace.blood","package.lock","cli","src","gate0","gate1","server")
MAX_FILES=256
MAX_FILE_BYTES=2*1024*1024
MAX_TOTAL_BYTES=16*1024*1024
REPARSE=getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400)
SAFE=re.compile(r"[A-Za-z0-9_.-]+\Z")
META=re.compile(rb"(100644|100755) blob ([0-9a-f]{40})\Z")
SHA=re.compile(r"[0-9a-f]{40}\Z")
DEV=re.compile(r"(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])\Z",re.I)

class StageError(RuntimeError): pass
def need(ok,why):
    if not ok:raise StageError(why)

@dataclass(frozen=True)
class Entry:
    name:str
    sha:str
    mode:str

def blob_sha(data:bytes)->str:
    return hashlib.sha1(b"blob "+str(len(data)).encode("ascii")+b"\0"+data).hexdigest()

def safe_parts(name:str)->tuple[str,...]:
    need(type(name) is str and 0<len(name)<=512,"invalid path length")
    p=tuple(name.split("/"))
    need(len(p)<=32,"path depth")
    for s in p:
        need(0<len(s)<=120 and SAFE.fullmatch(s) is not None and s not in (".","..") and s.casefold()!=".git" and not s.endswith(".") and DEV.fullmatch(s.split(".")[0]) is None,"unsafe path component")
    return p

def parse_tree(raw:bytes, roots=ROOTS, max_files=MAX_FILES)->tuple[Entry,...]:
    need(type(raw) is bytes and len(raw)<=2*1024*1024 and raw.endswith(b"\0"),"malformed Git tree records")
    need(type(max_files) is int and 0<max_files<=MAX_FILES,"invalid file cap")
    roots=tuple(roots)
    need(bool(roots) and len(set(roots))==len(roots),"empty or duplicate roots")
    for root in roots:safe_parts(root)
    rows=raw[:-1].split(b"\0")
    need(0<len(rows)<=max_files,"unexpected Git tree size")
    entries=[];aliases={}
    for row in rows:
        meta,tab,name=row.partition(b"\t")
        match=META.fullmatch(meta)
        need(bool(tab) and match is not None,"nonordinary Git entry")
        try:name=name.decode("ascii","strict")
        except UnicodeDecodeError as e:raise StageError("non-ASCII Git path") from e
        p=safe_parts(name)
        need(any(name==root or name.startswith(root+"/") for root in roots),"Git entry outside selected roots")
        for i in range(1,len(p)+1):
            prefix="/".join(p[:i]);kind="file" if i==len(p) else "dir";folded=prefix.casefold()
            if folded in aliases:
                old,oldkind=aliases[folded]
                need(old==prefix and oldkind==kind=="dir","duplicate, case alias, or file/directory collision")
            else:aliases[folded]=(prefix,kind)
        entries.append(Entry(name,match.group(2).decode("ascii"),match.group(1).decode("ascii")))
    for root in roots:need(any(e.name==root or e.name.startswith(root+"/") for e in entries),"selected Git root absent")
    return tuple(entries)

def parse_raw_tree(raw:bytes)->dict[bytes,tuple[str,str,str]]:
    """Parse Git's binary tree format without trusting name/path text conversion."""
    need(type(raw) is bytes and len(raw)<=2*1024*1024,"unexpected raw tree byte size")
    entries={};pos=0
    modes={b"40000":("040000","tree"),b"100644":("100644","blob"),b"100755":("100755","blob"),
           b"120000":("120000","blob"),b"160000":("160000","commit")}
    while pos<len(raw):
        space=raw.find(b" ",pos,min(pos+8,len(raw)))
        need(space>=0 and raw[pos:space] in modes,"invalid raw tree mode")
        mode,kind=modes[raw[pos:space]]
        end=raw.find(b"\0",space+1)
        need(end>space+1 and end+21<=len(raw),"truncated raw tree entry")
        name=raw[space+1:end]
        need(b"/" not in name and name not in entries and len(name)<=120,"invalid or duplicate raw tree name")
        sha=raw[end+1:end+21].hex();entries[name]=(mode,kind,sha);pos=end+21
    need(len(entries)<=4096,"raw tree entry cap")
    return entries

def verified_selected_entries(reader,tree:str,roots=ROOTS):
    """Rehash each selected raw tree object, recursively; don't trust Git lookup alone."""
    cache={};rows=[]
    def load(sha):
        need(SHA.fullmatch(sha) is not None,"invalid raw tree SHA")
        if sha in cache:return cache[sha]
        need(len(cache)<512,"selected subtree count cap")
        need(reader.git("cat-file","-t",sha).strip()==b"tree","selected object is not a tree")
        size=reader.size(sha);need(0<=size<=2*1024*1024,"raw tree object size exceeds cap")
        raw=reader.git("cat-file","tree",sha)
        need(len(raw)==size and hashlib.sha1(b"tree "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()==sha,"raw tree bytes or identity mismatch")
        table=parse_raw_tree(raw);cache[sha]=table;return table
    def emit(name,node,depth):
        need(depth<=32,"raw tree selected path depth")
        safe_parts(name)
        mode,kind,sha=node
        if kind=="tree":
            for child,n in load(sha).items():
                try:short=child.decode("ascii","strict")
                except UnicodeDecodeError as e:raise StageError("non-ASCII selected raw tree path") from e
                emit(name+"/"+short,n,depth+1)
        else:
            need(len(rows)<MAX_FILES,"raw tree selected file cap")
            rows.append(f"{mode} {kind} {sha}\t{name}".encode("ascii")+b"\0")
    for root in roots:
        bits=safe_parts(root);current=tree
        for i,part in enumerate(bits):
            node=load(current).get(part.encode("ascii"))
            need(node is not None,"raw selected root absent")
            if i==len(bits)-1:emit(root,node,len(bits))
            else:
                need(node[1]=="tree","raw selected root ancestor is not tree");current=node[2]
    return parse_tree(b"".join(rows),roots)

def verify_payloads(entries,size_of,read_blob,max_file=MAX_FILE_BYTES,max_total=MAX_TOTAL_BYTES):
    need(type(max_file) is int and 0<max_file<=MAX_FILE_BYTES and type(max_total) is int and 0<max_total<=MAX_TOTAL_BYTES,"invalid byte cap")
    result={};total=0
    for entry in entries:
        n=size_of(entry.sha)
        need(type(n) is int and 0<=n<=max_file and total+n<=max_total,"Git blob exceeds byte budget")
        b=read_blob(entry.sha)
        need(type(b) is bytes and len(b)==n and blob_sha(b)==entry.sha,"Git blob bytes or identity mismatch: "+entry.name)
        result[entry.name]=(entry,b);total+=n
    return result,total

def regular_dir(path:Path):
    s=path.lstat()
    need(stat.S_ISDIR(s.st_mode) and not stat.S_ISLNK(s.st_mode) and not (getattr(s,"st_file_attributes",0)&REPARSE),"destination parent is not an ordinary directory")

def validate_parent(destination:Path,repo:Path):
    d=destination.absolute()
    need(".." not in d.parts,"ambiguous destination path")
    if os.name=="nt":
        need(re.fullmatch(r"[A-Za-z]:",d.drive) is not None,"stage must be on a local drive path")
        need(bool(d.name) and not d.name.endswith((" ",".")) and ":" not in d.name,"ambiguous Windows destination name")
    need(not d.exists() and not d.is_symlink(),"destination already exists")
    for parent in (d.parent,*d.parent.parents):regular_dir(parent)
    resolved=d.resolve(strict=False);repo=repo.resolve(strict=True)
    need(resolved!=repo and not resolved.is_relative_to(repo),"destination must be outside source repository")
    return d

def materialize(payloads,total,destination,repo,roots=ROOTS):
    # Re-admit path records and payload identities at the write boundary.
    records=b"".join(f"{e.mode} blob {e.sha}\t{name}".encode("ascii")+b"\0" for name,(e,_) in payloads.items())
    entries=parse_tree(records,roots)
    need(all(e==payloads[e.name][0] for e in entries),"materialization metadata mismatch")
    need(sum(len(b) for _,b in payloads.values())==total and total<=MAX_TOTAL_BYTES and all(type(b) is bytes and len(b)<=MAX_FILE_BYTES and blob_sha(b)==e.sha for e,b in payloads.values()),"materialization payload mismatch")
    dest=validate_parent(Path(destination),Path(repo))
    made_root=False
    try:
        dest.mkdir();made_root=True
        dirs=sorted({"/".join(name.split("/")[:i]) for name in payloads for i in range(1,len(name.split("/")))},key=lambda q:(q.count("/"),q))
        for d in dirs:
            dd=dest.joinpath(*d.split("/"));dd.mkdir();regular_dir(dd)
        for name,(entry,data) in payloads.items():
            out=dest.joinpath(*name.split("/"))
            with out.open("xb") as f:f.write(data)
            if os.name!="nt" and entry.mode=="100755":out.chmod(0o755)
        actual=set()
        for root,dirs,files in os.walk(dest,followlinks=False):
            for n in dirs:regular_dir(Path(root)/n)
            for n in files:
                f=Path(root)/n;s=f.lstat()
                need(stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode) and not (getattr(s,"st_file_attributes",0)&REPARSE),"nonordinary staged file")
                rel=f.relative_to(dest).as_posix();need(rel in payloads,"unexpected staged file")
                e,b=payloads[rel];need(f.read_bytes()==b and blob_sha(b)==e.sha,"postwrite blob mismatch");actual.add(rel)
        need(actual==set(payloads),"stage membership mismatch")
        return {"files":len(actual),"total_bytes":total,"all_exact_git_blobs":True,"source_checkout_written":False,
            "entries":[{"path":k,"git_blob":e.sha,"sha256":hashlib.sha256(b).hexdigest(),"bytes":len(b),"mode":e.mode} for k,(e,b) in sorted(payloads.items())]}
    except Exception:
        if made_root:
            regular_dir(dest)
            shutil.rmtree(dest)
        raise

class Reader:
    def __init__(self,repo:Path):
        self.repo=repo.resolve(strict=True)
        need(self.repo.is_dir(),"not a repository directory")
        executable=shutil.which("git");need(bool(executable),"Git unavailable")
        self.exe=str(Path(executable).resolve(strict=True))
        keep={"PATH","PATHEXT","SYSTEMROOT","WINDIR","SYSTEMDRIVE","COMSPEC","TEMP","TMP","TMPDIR","HOME","USERPROFILE","PROGRAMFILES","PROGRAMFILES(X86)","PROGRAMW6432","LANG","LC_ALL"}
        self.env={k:v for k,v in os.environ.items() if k.upper() in keep}
        self.env.update(GIT_NO_REPLACE_OBJECTS="1",GIT_NO_LAZY_FETCH="1",GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,GIT_CONFIG_SYSTEM=os.devnull,GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0="protocol.allow",GIT_CONFIG_VALUE_0="never",GIT_ALLOW_PROTOCOL="",
            GIT_PROTOCOL_FROM_USER="0",GIT_TERMINAL_PROMPT="0",GIT_OPTIONAL_LOCKS="0")
        gitdir=Path(self.git("rev-parse","--absolute-git-dir").decode("utf-8").strip()).resolve(strict=True)
        common=Path(self.git("rev-parse","--path-format=absolute","--git-common-dir").decode("utf-8").strip()).resolve(strict=True)
        bare=self.git("rev-parse","--is-bare-repository").strip()
        expected=self.repo if bare==b"true" else self.repo/".git"
        need(bare in (b"true",b"false") and expected.is_dir() and gitdir==expected and common==expected,
             "source identity mismatch or linked/external Git directory")
        regular_dir(expected)
        if bare==b"false":
            top=Path(self.git("rev-parse","--show-toplevel").decode("utf-8").strip()).resolve(strict=True)
            need(top==self.repo,"source worktree identity mismatch")
        objects=expected/"objects";regular_dir(objects)
        for n in ("info/alternates","info/http-alternates"):
            q=objects/n;need(not q.exists() and not q.is_symlink(),"alternate Git object store not allowed")
        seen=0
        for root,dirs,files in os.walk(objects,followlinks=False):
            for n in dirs:regular_dir(Path(root)/n)
            for n in files:
                p=Path(root)/n;s=p.lstat()
                need(stat.S_ISREG(s.st_mode) and not stat.S_ISLNK(s.st_mode) and not (getattr(s,"st_file_attributes",0)&REPARSE) and not n.endswith(".promisor"),"nonordinary or promisor Git object store")
            seen+=len(dirs)+len(files);need(seen<=100000,"object store entry cap")
    def git(self,*args,timeout=30):
        return subprocess.run([self.exe,"--no-replace-objects","-C",str(self.repo),*args],
                              env=self.env,capture_output=True,check=True,timeout=timeout).stdout
    def entries(self,commit:str,roots=ROOTS,expected_tree=None,expected_inventory=None):
        need(type(commit) is str and SHA.fullmatch(commit) is not None,"commit must be exact 40-hex Git ID")
        need(self.git("cat-file","-t",commit).strip()==b"commit","not exact Git commit")
        raw=self.git("cat-file","commit",commit)
        need(hashlib.sha1(b"commit "+str(len(raw)).encode("ascii")+b"\0"+raw).hexdigest()==commit,"raw commit identity mismatch")
        first=raw.split(b"\n",1)[0]
        match=re.fullmatch(rb"tree ([0-9a-f]{40})",first);need(match is not None,"invalid raw commit tree")
        tree=match.group(1).decode("ascii")
        need(self.git("rev-parse",commit+"^{tree}").strip()==match.group(1),"Git tree identity mismatch")
        if expected_tree is not None:need(type(expected_tree) is str and SHA.fullmatch(expected_tree) is not None and tree==expected_tree,"raw commit tree does not match pinned tree")
        for r in roots:safe_parts(r)
        entries=parse_tree(self.git("ls-tree","-r","-z","--full-tree",tree,"--",*roots),roots)
        raw_entries=verified_selected_entries(self,tree,roots)
        need(set(entries)==set(raw_entries),"Git ls-tree differs from raw verified tree objects")
        if expected_inventory is not None:
            want={(r["path"],r["mode"],r["sha"]) for r in expected_inventory}
            got={(e.name,e.mode,e.sha) for e in entries}
            need(len(want)==len(expected_inventory) and got==want,"selected Git tree does not match pinned inventory")
        return entries
    def size(self,sha):
        need(SHA.fullmatch(sha) is not None,"invalid blob SHA")
        raw=self.git("cat-file","-s",sha).strip()
        need(re.fullmatch(rb"[0-9]+",raw) is not None,"invalid Git object size")
        return int(raw)
    def read(self,sha):
        need(SHA.fullmatch(sha) is not None,"invalid blob SHA")
        return self.git("cat-file","blob",sha)

def stage_exact(repo,commit,destination,roots=ROOTS,expected_tree=None,expected_inventory=None):
    reader=Reader(Path(repo))
    validate_parent(Path(destination),reader.repo)
    entries=reader.entries(commit,roots,expected_tree,expected_inventory)
    payloads,total=verify_payloads(entries,reader.size,reader.read)
    rec=materialize(payloads,total,Path(destination),reader.repo,roots)
    rec["commit"]=commit;rec["expected_tree"]=expected_tree;rec["inventory_pinned"]=expected_inventory is not None
    rec["replace_objects_disabled"]=True;rec["lazy_fetch_disabled"]=True;rec["raw_selected_tree_hashes_verified"]=True
    return rec

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--commit",required=True);p.add_argument("--destination",type=Path,required=True)
    p.add_argument("--expected-tree");p.add_argument("--inventory",type=Path)
    a=p.parse_args();inventory=None
    if a.inventory is not None:
        inventory=json.loads(a.inventory.read_text(encoding="utf-8"));need(inventory["commit"]==a.commit and inventory["tree"]==a.expected_tree,"inventory commit/tree mismatch");inventory=inventory["files"]
    print(json.dumps(stage_exact(a.repo,a.commit,a.destination,expected_tree=a.expected_tree,expected_inventory=inventory),sort_keys=True))
if __name__=="__main__":main()
