"""NVIDIA benchmarks on Modal: llama.blood, llama.cpp b13707, and vLLM. Run from the repo root:

  modal run bench/modal_bench.py::fetch                    vLLM's weights to the Volume, no GPU
  modal run bench/modal_bench.py::l4                       every L4 row
  modal run bench/modal_bench.py::h100                     checks on an H100, then every H100 row
  modal run bench/modal_bench.py::vllm --gpu H100          the vLLM rows

Every entrypoint uses one GPU at a time. Raw results go to bench/results/modal-<GPU>.json, with the exact commands. Three kinds of rows:
  http      real chat streams from bench/http_bench.py, the same client and prompts for each server
  agents    `blood_cpp agents`: a shared prefix of exactly 3,072 tokens, no HTTP
  synthetic `llama-batched-bench -pps`: the same shape, but random tokens, so it only compares with `agents`
"""
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modal
from modal_cuda import M3, M8, M32, Q4, built, models

VLLM = "0.36.0"
HF = {"awq": ("hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4", "db1f81ad4b8c7e39777509fac66c652eb0a52f91"),
      "bf16": ("unsloth/Meta-Llama-3.1-8B-Instruct", "a2856192dd7c25b842431f39c179a6c2c2f627d1")}
M30 = "l32-3b-q4_0.gguf"
COUNTS = (1, 8, 16)
ROUNDS = 5
LLAMA = "/llama/build/bin"

app = modal.App("llama-blood-bench")
image = built.add_local_file("bench/http_bench.py", "/src/bench/http_bench.py", copy=True).add_local_python_source("modal_cuda")
vllm_image = (modal.Image.debian_slim(python_version="3.12").pip_install(f"vllm=={VLLM}")
              .add_local_file("bench/http_bench.py", "/src/bench/http_bench.py", copy=True)
              .add_local_file("tests/prompts/shared_3072.txt", "/src/tests/prompts/shared_3072.txt", copy=True)
              .add_local_python_source("modal_cuda"))


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def smi(query):
    return sh(f"nvidia-smi --query-gpu={query} --format=csv,noheader,nounits").stdout.strip()


def machine():
    return dict(zip(("gpu", "driver", "max_sm_mhz", "max_mem_mhz", "power_limit_w"),
                    smi("name,driver_version,clocks.max.sm,clocks.max.mem,power.limit").split(", ")))


def used_mib():
    return int(smi("memory.used"))


class Peak:
    """Largest GPU memory use and the middle SM clock while the block runs."""
    def __enter__(self):
        self.mib, self.mhz, self.on = 0, [], True
        self.t = threading.Thread(target=self.watch)
        self.t.start()
        return self

    def watch(self):
        while self.on:
            m, c = smi("memory.used,clocks.sm").split(", ")
            self.mib = max(self.mib, int(m))
            self.mhz.append(int(c))
            time.sleep(0.2)

    def __exit__(self, *_):
        self.on = False
        self.t.join()


def shared_3072(model):
    """The shared prompt, cut or repeated to exactly 3,072 tokens of this model."""
    def count(text):
        open("/tmp/p.txt", "w").write(text)
        return len(json.loads(sh(f"./blood_cpp tokenize {model} /tmp/p.txt").stdout))
    text = open("tests/prompts/shared_3072.txt").read()
    while count(text) < 3072:
        text += "\n\n" + text[:2000]
    lo, hi = 0, len(text)
    while lo < hi:  # the shortest start with at least 3,072 tokens
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if count(text[:mid]) >= 3072 else (mid + 1, hi)
    for end in range(lo, len(text)):
        if count(text[:end]) == 3072:
            return text[:end]
    raise RuntimeError("no start of the prompt has 3,072 tokens")


def cli_agents(model):
    """`blood_cpp agents`: one warmup run, then ROUNDS runs."""
    from http_bench import question
    text, rows = shared_3072(model), {}
    open("/tmp/prefix.txt", "w").write(text)
    for n in COUNTS:
        json.dump(["\n" + question(a, 1) for a in range(n)], open("/tmp/sufs.json", "w"))
        cmd = f"./blood_cpp agents {model} --prefix /tmp/prefix.txt --suffixes /tmp/sufs.json -n 128 --ignore-eos --json"
        runs = []
        with Peak() as peak:
            for _ in range(ROUNDS + 1):
                p = sh(cmd)
                if p.returncode:
                    raise RuntimeError(p.stderr[-500:])
                runs.append(json.loads(p.stdout.strip().splitlines()[-1]))
        if any(r["tokens"] != runs[0]["tokens"] for r in runs):
            raise RuntimeError("greedy tokens changed between runs")
        steps = [r["step_ms"] for r in runs[1:]]
        rows[n] = {"step_ms": statistics.median(steps), "tok_s": 1000 * n / statistics.median(steps), "step_ms_range": [min(steps), max(steps)],
                   "step_gpu_ms": statistics.median(r["step_gpu_ms"] for r in runs[1:]),
                   "prefill_ms": statistics.median(r["prefill_ms"] for r in runs[1:]), "prefix": runs[0]["prefix_len"],
                   "peak_gpu_mib": peak.mib, "cmd": cmd, "tokens": runs[0]["tokens"]}
    # Agent 0 must say the same alone and in company.
    for n in COUNTS[1:]:
        a, b = rows[1]["tokens"][0], rows[n]["tokens"][0]
        rows[n]["agent0_equals_solo"] = a == b
    for r in rows.values():
        del r["tokens"]
    return rows


def synthetic(model, fa):
    cmd = (f"{LLAMA}/llama-batched-bench -m {model} -c 65536 -b 2048 -ub 512 -ngl 99 -npp 3072 -ntg 128 -npl 1,8,16 -pps -kvu -fa {fa}"
           " --output-format jsonl")
    p = sh(cmd, timeout=300)
    rows = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode or not rows:
        return {"cmd": cmd, "error": p.stderr[-500:]}
    return {"cmd": cmd, "agents": {r["pl"]: {"step_ms": 1000 * r["t_tg"] / r["tg"], "tok_s": r["speed_tg"], "prefill_ms": 1000 * r["t_pp"]} for r in rows}}


def http_rows(model, variants, counts=COUNTS, rounds=ROUNDS):
    from http_bench import Server, bench, blood_cmd, llama_cmd, same_text
    rows, texts = {}, {}
    jobs = [("llama.blood", blood_cmd("./llama-blood-server", model, 16), {})]
    jobs += [(f"llama.cpp {k}", llama_cmd(f"{LLAMA}/llama-server", model, 16, *f), {}) for k, f in variants.items()]
    for name, cmd, env in jobs:
        with Peak() as peak:
            srv = Server(cmd, env)
            try:
                rows[name], texts[name] = bench(srv, "any", counts, rounds, used_mib)
            finally:
                srv.close()
        rows[name]["median_sm_mhz"] = statistics.median(peak.mhz)
        if name != "llama.blood":
            rows[name]["text_vs_llama.blood"] = same_text(texts["llama.blood"], texts[name])
        print(os.path.basename(model), name, {n: round(r["tok_s"], 1) for n, r in rows[name]["agents"].items()}, flush=True)
    return rows


VARIANTS = {"fa on": ["-fa", "on"], "fa off": ["-fa", "off"], "fa on, unified KV": ["-fa", "on", "-kvu"], "fa off, unified KV": ["-fa", "off", "-kvu"]}


def rows_for(name, variants):
    sys.path.insert(0, "/src/bench")
    model = f"/tmp/m/{name}"
    out = {"agents": cli_agents(model)}
    print(name, "agents", {n: round(r["tok_s"], 1) for n, r in out["agents"].items()}, flush=True)
    out["http"] = http_rows(model, variants)
    out["synthetic"] = {fa: synthetic(model, fa) for fa in ("on", "off")}
    print(name, "synthetic", {fa: {n: round(r["tok_s"], 1) for n, r in s.get("agents", {}).items()} or s for fa, s in out["synthetic"].items()}, flush=True)
    return out


@app.function(image=image, gpu="L4", cpu=8, memory=24576, timeout=1200, volumes={"/models": models}, scaledown_window=2, max_containers=1)
def l4_model(name, variants):
    sh(f"mkdir -p /tmp/m && cp /models/{name} /tmp/m/", check=True)
    return name, machine(), rows_for(name, variants)


def save(gpu, part):
    """Merges `part` into the result file."""
    path = f"bench/results/modal-{gpu}.json"
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.setdefault("models", {})
    for k, v in part.pop("models", {}).items():
        old["models"].setdefault(k, {}).update(v)
    old.update(part, llama_cpp="b13707", rounds=ROUNDS, commit=sh("git rev-parse --short HEAD").stdout.strip())
    with open(path, "w") as f:
        json.dump(old, f, indent=1)
        f.write("\n")


@app.local_entrypoint()
def l4(names: str = ",".join((M3, M8, Q4, M30))):
    # Run strictly sequentially on 1 L4 GPU.
    jobs = [(n, VARIANTS if n == M3 else {k: VARIANTS[k] for k in ("fa on", "fa off")}) for n in names.split(",")]
    failures = []
    for n, v in jobs:
        try:
            r = l4_model.remote(n, v)
            save("L4", {"machine": r[1], "models": {r[0]: r[2]}})
        except Exception as e:
            print("FAILED:", n, repr(e))
            failures.append(n)
    if failures:
        raise RuntimeError("L4 benchmarks failed: " + ", ".join(failures))


@app.function(image=image, gpu="H100", cpu=8, memory=49152, timeout=1500, volumes={"/models": models}, scaledown_window=2, max_containers=1)
def h100_part(names, checks, variants):
    """The checks come first, side by side, because they mostly wait for the CPU. The benchmarks run after
    them, alone, and only when all of them pass. Yields after each step, so a timeout loses nothing."""
    t0 = time.monotonic()
    yield "machine", machine()
    sh("mkdir -p /tmp/m")
    sh(f"cp {' '.join(f'/models/{n}' for n in names)} /tmp/m/", check=True)
    failed = False
    os.environ["OPENBLAS_NUM_THREADS"] = "2"  # NumPy starts a thread per core of the host, far more than we get
    with ThreadPoolExecutor(max(len(checks), 1)) as pool:
        jobs = {pool.submit(sh, c): c for c in checks}
        for j in as_completed(jobs):
            c, p = jobs[j], j.result()
            print(f"$ {c}\n{p.stdout[-700:]}{p.stderr[-300:] if p.returncode else ''}[exit {p.returncode}, at {time.monotonic() - t0:.0f} s]", flush=True)
            yield "check", {"cmd": c, "exit": p.returncode, "last": p.stdout.strip().splitlines()[-1:]}
            failed = failed or p.returncode != 0
    if failed:
        return
    for name in names:
        yield name, rows_for(name, variants)
        print(f"{name} done at {time.monotonic() - t0:.0f} s", flush=True)


SMALL = [
    "./cuda_bridge_test",
    "python3 tests/check_memcheck.py cases",
    "python3 tests/kernel_cases_v2.py",
    "python3 tests/kernel_cases_attn.py",
    "python3 tests/kernel_cases_cuda.py",
    f"PARITY_REFERENCE=/models/ref-f32-{M3} python3 tests/check_parity_v2.py /tmp/m/{M3} --bos 128000",
    f"PARITY_REFERENCE=/models/ref-f16-{M8} python3 tests/check_parity_v2.py /tmp/m/{M8} --bos 128000",
    f"PARITY_REFERENCE=/models/ref-f32-{M3} python3 tests/check_agents_v2.py /tmp/m/{M3}",
]
# Run strictly sequentially on 1 H100 GPU (never fan out multiple GPUs at once).
H100_PARTS = [([M3, M8], SMALL), ([M32], [f"python3 tests/check_agents_v2.py /tmp/m/{M32}"])]


@app.local_entrypoint()
def h100(variants: str = "fa on,fa off"):
    part, checks = {"models": {}}, []
    for names, cmds in H100_PARTS:
        for k, v in h100_part.remote_gen(names, cmds, {x: VARIANTS[x] for x in variants.split(",")}):
            if k == "machine":
                part["machine"] = v
            elif k == "check":
                checks.append(v)
            else:
                part["models"][k] = v
            save("H100", {**part, "models": dict(part["models"]), "checks": checks})
        if any(check["exit"] for check in checks):
            raise RuntimeError("H100 validation failed; see saved check results")


@app.function(image=vllm_image, timeout=900, cpu=4, volumes={"/models": models})
def fetch_hf(kind):
    from huggingface_hub import snapshot_download
    repo, rev = HF[kind]
    print(snapshot_download(repo, revision=rev, local_dir=f"/models/hf-{kind}", ignore_patterns=["original/*", "*.pth", "*.gguf"]))
    models.commit()


@app.local_entrypoint()
def fetch():
    list(fetch_hf.map(HF))


# vLLM 0.36.0 does not load the GGUF file, from disk or by repository name, so its rows use other formats.
VLLM_ROWS = {
    "vLLM AWQ INT4 (other weights)": ["/tmp/m/hf-awq"],
    "vLLM BF16 (unquantized)": ["/tmp/m/hf-bf16", "--dtype", "bfloat16"],
}


def vllm_rows(kinds):
    sys.path.insert(0, "/src/bench")
    from http_bench import Server, bench
    sh("mkdir -p /tmp/m && cp -r /models/hf-awq /tmp/m/ && mkdir -p /tmp/m/hf-bf16 && cp /models/hf-bf16/*.json /tmp/m/hf-bf16/", check=True)
    if any("BF16" in k for k in kinds):
        sh("cp /models/hf-bf16/*.safetensors /tmp/m/hf-bf16/", check=True)
    yield "machine", machine()
    for name in kinds:
        cmd = ["vllm", "serve", *VLLM_ROWS[name], "--port", "{port}", "--served-model-name", "any", "--max-model-len", "4096",
               "--max-num-seqs", "16", "--enable-prefix-caching", "--gpu-memory-utilization", "0.9"]
        try:
            srv = Server(cmd, {"HF_HUB_OFFLINE": "1"}, wait=300)
        except RuntimeError as e:
            why = "\n".join([x for x in str(e).splitlines() if "Error" in x][:6])
            print(name, "did not start", why, flush=True)
            yield name, {"cmd": " ".join(cmd), "error": why}
            continue
        try:
            row, _ = bench(srv, "any", COUNTS, ROUNDS)
            row["start_s"] = srv.start_s
            print(name, {n: round(r["tok_s"], 1) for n, r in row["agents"].items()}, f"start {srv.start_s:.0f} s", flush=True)
            yield name, row
        finally:
            srv.close()


@app.function(image=vllm_image, gpu="L4", cpu=8, memory=24576, timeout=900, volumes={"/models": models}, scaledown_window=2, max_containers=1)
def vllm_l4(kinds):
    yield from vllm_rows(kinds)


@app.function(image=vllm_image, gpu="H100", cpu=8, memory=49152, timeout=900, volumes={"/models": models}, scaledown_window=2, max_containers=1)
def vllm_h100(kinds):
    yield from vllm_rows(kinds)


@app.local_entrypoint()
def vllm(gpu: str = "L4", kinds: str = "AWQ"):
    rows = {}
    names = [n for n in VLLM_ROWS if any(k in n for k in kinds.split(","))]
    for k, v in (vllm_l4 if gpu == "L4" else vllm_h100).remote_gen(names):
        if k != "machine":
            rows[k] = v
            save(gpu, {"vllm": VLLM, "models": {M8: {"http_vllm": dict(rows)}}})
