"""Concurrent chat streams against llama-blood-server and other OpenAI-style servers, on one machine.

On a Mac: bash tests/py.sh bench/http_bench.py --out bench/results/mac-m4-server.json MODEL [MODEL ...]
On NVIDIA: bench/modal_bench.py imports this file.

Every engine gets the same requests from the same client: POST /v1/chat/completions with streaming, greedy,
at most 128 new tokens, one system prompt of about 3,072 tokens for all agents, and a private question of
about 64 tokens for each. The order is:
  1. One request to a fresh server. Its time to first token is the cold one.
  2. One round with all agents, not counted, so that every slot holds the system prompt.
  3. The counted rounds. Each has new questions, so only the system prompt is warm.
A round's tok/s is all its tokens over the time from the first request to the last token, so it includes
prefill of the questions. decode_tok_s leaves that out: the sum over streams of tokens per second after the
first token. The figures are medians over the rounds, and `rounds` has each one.
"""
import argparse
import http.client
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

SHARED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tests/prompts/shared_3072.txt")
TOPICS = ("the sea", "a fox", "a king", "the moon", "a train", "a bear", "an old map", "winter", "a clock", "a bridge",
          "the desert", "a violin", "a lighthouse", "a garden", "a comet", "a library")
NEW = 128
DATE = "26 Jul 2024"  # the fixed date in our Llama 3 template


def question(agent, rnd):
    return (f"You are agent {agent} in round {rnd}. Do not summarize the text above. Write a very long story about {TOPICS[agent]}, "
            "with at least ten paragraphs. Describe the place first, then the people, then what goes wrong, and only then how it "
            "ends. Use plain words, keep each paragraph short, and do not add a title.")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """A running server. `cmd` has {port} in it."""

    def __init__(self, cmd, env=None, wait=180):
        self.port = free_port()
        self.cmd = [a.format(port=self.port) for a in cmd]
        self.log = tempfile.TemporaryFile()
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=self.log, env={**os.environ, **(env or {})})
        while True:
            if self.proc.poll() is not None or time.monotonic() - t0 > wait:
                tail = self.tail(20000)
                self.close()
                raise RuntimeError(f"{self.cmd[0]} did not start: {tail}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                c.request("GET", "/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                pass
            time.sleep(0.1)
        self.start_s = time.monotonic() - t0

    def tail(self, n=1500):
        self.log.seek(0)
        return self.log.read()[-n:].decode(errors="replace")

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def stream(port, model, system, ask, new, out, i, gate):
    """One request. Keeps raw chunks with their arrival times, and reads them after the round."""
    c = None
    try:
        body = json.dumps({"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": ask}],
                           "max_tokens": new, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                           "chat_template_kwargs": {"date_string": DATE, "enable_thinking": False}})
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        c.connect()
        gate.wait(timeout=600)
        t0 = time.monotonic()
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        r = c.getresponse()
        chunks = []
        while True:
            b = r.read1(65536)
            if not b:
                break
            chunks.append((time.monotonic(), b))
    except Exception as exc:
        gate.abort()
        out[i] = exc
        return
    finally:
        if c is not None:
            c.close()
    out[i] = (r.status, t0, chunks)


def parse(raw):
    """(start, time of first text, time of last text, tokens, prompt tokens, text)"""
    status, t0, chunks = raw
    if status != 200:
        raise RuntimeError(f"HTTP {status}: {b''.join(b for _, b in chunks)[:300]}")
    text, usage, first, last, buf = "", None, None, None, b""
    for t, b in chunks:
        buf += b
        *lines, buf = buf.split(b"\n")
        for line in lines:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            for ch in d.get("choices", []):
                if ch.get("delta", {}).get("content"):
                    text += ch["delta"]["content"]
                    first, last = first or t, t
    if not usage or first is None:
        raise RuntimeError(f"incomplete stream: {text[-200:]!r}")
    return t0, first, last, usage["completion_tokens"], usage["prompt_tokens"], text


def one_round(port, model, system, asks, new=NEW):
    out, gate = [None] * len(asks), threading.Barrier(len(asks))
    th = [threading.Thread(target=stream, args=(port, model, system, a, new, out, i, gate)) for i, a in enumerate(asks)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for error in out:
        if isinstance(error, Exception) and not isinstance(error, threading.BrokenBarrierError):
            raise RuntimeError("a request failed") from error
    if any(item is None or isinstance(item, Exception) for item in out):
        raise RuntimeError("a request failed")
    s = [parse(o) for o in out]
    tokens, start = sum(x[3] for x in s), min(x[0] for x in s)
    ttft = [(x[1] - x[0]) * 1e3 for x in s]
    return {"tok_s": tokens / (max(x[2] for x in s) - start),
            "decode_tok_s": sum((x[3] - 1) / (x[2] - x[1]) for x in s if x[2] > x[1]),
            "ttft_ms": statistics.median(ttft), "ttft_max_ms": max(ttft), "tokens": tokens,
            "prompt_tokens": s[0][4]}, [x[5] for x in s]


def bench(srv, model, counts, rounds=5, memory=None, system=None):
    """Runs the counts on a fresh server. Returns (result, texts by count and round)."""
    system = system or open(SHARED, encoding="utf-8").read()
    cold, _ = one_round(srv.port, model, system, ["Say hello."], 8)
    res, texts = {"cmd": " ".join(srv.cmd), "cold_ttft_ms": cold["ttft_ms"], "agents": {}}, {}
    for n in counts:
        one_round(srv.port, model, system, [question(a, 0) for a in range(n)], 16)
        got = [one_round(srv.port, model, system, [question(a, r + 1) for a in range(n)]) for r in range(rounds)]
        rs = [g[0] for g in got]
        res["agents"][n] = {k: statistics.median(r[k] for r in rs) for k in ("tok_s", "decode_tok_s", "ttft_ms", "ttft_max_ms")}
        res["agents"][n].update(tok_s_range=[min(r["tok_s"] for r in rs), max(r["tok_s"] for r in rs)], rounds=rs)
        texts[n] = [g[1] for g in got]
    if memory:
        res["gpu_mib"] = memory()
    return res, texts


def same_text(a, b):
    """How many streams are equal, and the median share of a stream's text before the first difference."""
    pairs = [(x, y) for n in a if n in b for ra, rb in zip(a[n], b[n]) for x, y in zip(ra, rb)]
    share = [len(os.path.commonprefix([x, y])) / max(len(x), len(y), 1) for x, y in pairs]
    return {"streams": len(pairs), "equal": sum(x == y for x, y in pairs), "median_equal_share": statistics.median(share)}


def best(results, n):
    """The name of the variant with the most tok/s for n agents."""
    return max(results, key=lambda k: results[k]["agents"][n]["tok_s"])


def llama_cmd(exe, model, slots, *extra, ctx=4096):
    return [exe, "-m", model, "--port", "{port}", "-ngl", "99", "-np", str(slots), "-c", str(ctx * slots), "--jinja", *extra]


def blood_cmd(exe, model, slots, *extra, ctx=4096):
    return [exe, model, "--port", "{port}", "--agents", str(slots), "--ctx", str(ctx), "--tail", "512", "--no-think", *extra]


# ---- Mac ----
# The system prompt is the first two thirds of the file, about 2,048 tokens, so that 16 slots of llama-server
# fit in 16 GB without swapping. llama.blood runs first and last, because a Mac without a fan slows down as it
# gets hot.

MAC_CTX = 2560

MAC_LLAMA = {"default": ([], {}), "fa on, cb": (["-fa", "on", "-cb"], {}),
             "fa on, cb, kv_rows off": (["-fa", "on", "-cb"], {"LLAMA_KV_ROWS_DISABLE": "1"})}


def kv_cache(exe, model, rounds=3):
    """Time to first token of a prompt from an empty server, and after a restart with --kv-cache-dir."""
    system, cold, warm = open(SHARED, encoding="utf-8").read(), [], []
    for _ in range(rounds):
        with tempfile.TemporaryDirectory() as d:
            for out in (cold, warm):
                srv = Server(blood_cmd(exe, model, 1, "--kv-cache-dir", d))
                try:
                    r, _ = one_round(srv.port, "any", system, [question(0, 1)], 8)
                    out.append(r["ttft_ms"])
                    time.sleep(3)  # the blocks are written after the reply
                finally:
                    srv.close()
    return {"prompt_tokens": r["prompt_tokens"], "cold_ttft_ms": statistics.median(cold), "restored_ttft_ms": statistics.median(warm),
            "cold": cold, "restored": warm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="MODEL or MODEL:1,8 to choose the agent counts")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--rest", type=float, default=20, help="seconds between servers, for a Mac without a fan")
    ap.add_argument("--kv-cache", default="", help="also time --kv-cache-dir with this model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], capture_output=True, text=True).stdout.split("\n")
    out = {"machine": cpu[0], "memory_gb": int(cpu[1]) >> 30, "macos": platform.mac_ver()[0], "llama_cpp": "b13707",
           "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "rounds": a.rounds, "new_tokens": NEW, "http": {}}

    def save():
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
            f.write("\n")

    text = open(SHARED, encoding="utf-8").read()
    for spec in a.models:
        model, _, c = spec.partition(":")
        counts = [int(x) for x in c.split(",")] if c else [1, 4, 8, 16]
        slots, rows, texts = max(counts), {}, {}
        ours = blood_cmd("./llama-blood-server", model, slots, ctx=MAC_CTX)
        jobs = [("llama.blood", ours, {})]
        jobs += [(f"llama.cpp {k}", llama_cmd("bench/baseline/llama-b13707/llama-server", model, slots, *f, ctx=MAC_CTX), e) for k, (f, e) in MAC_LLAMA.items()]
        jobs.append(("llama.blood, run last", ours, {}))
        for name, cmd, env in jobs:
            time.sleep(a.rest)
            srv = Server(cmd, env)
            try:
                rows[name], texts[name] = bench(srv, "any", counts, a.rounds, system=text[:len(text) * 2 // 3])
            finally:
                srv.close()
            if name != "llama.blood":
                rows[name]["text_vs_llama.blood"] = same_text(texts["llama.blood"], texts[name])
            print(os.path.basename(model), name, {n: round(r["tok_s"], 1) for n, r in rows[name]["agents"].items()},
                  f"cold TTFT {rows[name]['cold_ttft_ms']:.0f} ms", flush=True)
            out["http"][os.path.basename(model)] = rows
            save()
    if a.kv_cache:
        out["kv_cache"] = {"model": os.path.basename(a.kv_cache), **kv_cache("./llama-blood-server", a.kv_cache)}
        print("kv cache", out["kv_cache"], flush=True)
        save()


if __name__ == "__main__":
    sys.exit(main())
