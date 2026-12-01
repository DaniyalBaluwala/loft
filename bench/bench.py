"""Benchmark a model server through the Ollama HTTP API (identical requests for every system).

  python bench/bench.py stock         # stock Ollama on :11434 (model qwen3-1.7b-base-f16)
  python bench/bench.py loft_ollama   # loft serve --ollama qwen3-1.7b-base-f16 --port 11437 [--tokenizer ...]
  python bench/bench.py loft_native   # loft serve --hf Qwen/Qwen3-1.7B-Base --port 11438

Sets (sealed, built before any system was run on them, hashes in bench/data):
  short : 300 QA chats of ~80-1000 tokens (facts records / lite code / SQuAD)
  long  : 6 chats of 7k-30k tokens, 48 questions spread over the whole chat
Each chat is stored first, then questions are asked with prompt = chat + question; exact-match scoring.
Memory: macOS phys_footprint of the serving processes (includes GPU memory on Apple Silicon).
"""
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

from transformers import AutoTokenizer  # noqa: E402

import re as _re
import string as _string
from collections import Counter as _Counter


def _norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(_string.punctuation))
    s = _re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, golds):
    return float(any(_norm(pred) == _norm(g) for g in golds))


def f1(pred, golds):
    best = 0.0
    p = _norm(pred).split()
    for g in golds:
        g = _norm(g).split()
        same = sum((_Counter(p) & _Counter(g)).values())
        if same:
            pr, rc = same / len(p), same / len(g)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best

CFG = {"stock": ("http://127.0.0.1:11434", "qwen3-1.7b-base-f16"),
       "colibri": ("http://127.0.0.1:8000", "qwen3-1.7b-colibri"),                 # Colibri alone, full KV
       "colibri_tiered": ("http://127.0.0.1:11436", "tiermem-colibri-qwen3-1.7b"),
       "loft_ollama": ("http://127.0.0.1:11437", "loft-qwen3-1.7b-base-f16"),   # Loft package, proxy mode on stock Ollama
       "loft_ollama_generic": ("http://127.0.0.1:11437", "loft-qwen3-1.7b-base-f16"),  # same, no model tokenizer
       "loft_native": ("http://127.0.0.1:11438", "loft-qwen3-1.7b-base")}       # Loft package, native mode
TIERED = ("colibri_tiered", "loft_ollama", "loft_ollama_generic", "loft_native")
SHORT_N = int(os.environ.get("BENCH_SHORT_PER_TASK", "0"))  # 0 = all 100 per task


def post(url, body, timeout=21600):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def get(url):
    return json.load(urllib.request.urlopen(url, timeout=60))


def footprint(pid):
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=60).stdout
    cur = peak = None
    for line in out.splitlines():
        for key in ("phys_footprint:", "phys_footprint_peak:"):
            if key in line:
                v, unit = line.split(key)[1].split()[:2]
                b = float(v) * {"KB": 2 ** 10, "MB": 2 ** 20, "GB": 2 ** 30}.get(unit, 1)
                if key == "phys_footprint:":
                    cur = b
                else:
                    peak = b
    return cur, peak


def serving_pids(which):
    ps = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout.splitlines()
    pids = []
    for line in ps:
        pid, cmd = line.strip().split(" ", 1)
        if which in ("stock", "loft_ollama", "loft_ollama_generic") and "ollama" in cmd and "serve" not in cmd and ("runner" in cmd or "mlx" in cmd):
            pids.append(int(pid))
        if which in ("colibri", "colibri_tiered") and ("c/qwen36" in cmd or "coli serve" in cmd):
            pids.append(int(pid))   # Colibri's engine + its API gateway
        if which.startswith("loft_ollama") and "loft.cli serve --ollama" in cmd:
            pids.append(int(pid))   # Loft's process (index, checker) + the Ollama runner above
        if which == "loft_native" and "loft.cli serve --hf" in cmd:
            pids.append(int(pid))
        if which == "colibri_tiered" and "loft.cli serve --openai" in cmd:
            pids.append(int(pid))   # the tier controller (index, scheduler, checker)
    return pids


def memory(which):
    tot_cur = tot_peak = 0
    for pid in serving_pids(which):
        c, p = footprint(pid)
        tot_cur += c or 0
        tot_peak += p or 0
    return {"footprint_bytes": tot_cur, "footprint_peak_bytes": tot_peak}


def ask(which, prompt, n_pred, num_ctx):
    url, model = CFG[which]
    t = time.perf_counter()
    if which == "colibri":  # Colibri's own OpenAI-style raw completion endpoint
        if n_pred == 0:
            n_pred = 1  # warm-up: process the chat once
        c = post(url + "/v1/completions", {"model": model, "prompt": prompt, "max_tokens": n_pred, "temperature": 0,
                                           "stop": ["\n"]}, timeout=14400)
        r = {"response": c["choices"][0]["text"], "usage": c.get("usage")}
        r["_latency_s"] = time.perf_counter() - t
        r["_telemetry_s"] = 0.0
        r["_latency_model_s"] = r["_latency_s"]
        r["_answer"] = r["response"].split("\n")[0].strip()
        return r
    opts = {"temperature": 0, "top_k": 1, "num_predict": n_pred, "stop": ["\n"], "num_ctx": num_ctx}
    r = post(url + "/api/generate", {"model": model, "prompt": prompt, "raw": True, "stream": False, "options": opts,
                                     "keep_alive": "30m"})
    r["_latency_s"] = time.perf_counter() - t
    # logging cost inside the server is timed there and excluded from the model's latency
    r["_telemetry_s"] = (r.get("tiermem") or r.get("loft") or {}).get("telemetry_s", 0.0) or 0.0
    r["_latency_model_s"] = r["_latency_s"] - r["_telemetry_s"]
    r["_answer"] = r.get("response", "").split("\n")[0].strip()
    return r


LIVE = "bench/results/live.json"


def live(**kw):
    """Progress for the live screen. Written atomically, read-only for the screen."""
    try:
        d = json.load(open(LIVE))
    except Exception:
        d = {}
    d.update(kw, t=time.time())
    json.dump(d, open(LIVE + ".tmp", "w"))
    os.replace(LIVE + ".tmp", LIVE)


def score(task, ans, gold):
    return {"em": em(ans, gold), "f1": f1(ans, gold)}


def main():
    which = sys.argv[1]
    sets = sys.argv[2:] or ["short", "long"]
    url, model = CFG[which]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    os.makedirs("bench/results", exist_ok=True)
    out_p = f"bench/results/{which}.json"
    res = json.load(open(out_p)) if os.path.exists(out_p) else {}
    if which != "stock":  # idle level of the serving process before any chat (stock: measured separately)
        res["idle_memory"] = memory(which)

    if "short" in sets:
        test = [s for s in json.load(open("bench/data/test_SEALED.json")) if s["task"] != "cont"]
        if SHORT_N:  # fixed subset: the first N sealed items of each task (same as R1's small test)
            test = [s for t_ in ("facts", "code", "squad") for s in [x for x in test if x["task"] == t_][:SHORT_N]]
        rows = []
        t_start = time.time()
        live(model=which, phase="short chats", done=0, total=len(test), correct=0, chat_tokens=None, started=t_start, note="")
        for i, s in enumerate(test):
            ctx, q = tok.decode(s["ctx"]), tok.decode(s["q"])
            n_ctx = 1024 * math.ceil((len(s["ctx"]) + len(s["q"]) + 64) / 1024)
            n_ctx = max(n_ctx, 2048)
            if which in TIERED:
                ask(which, ctx, 0, n_ctx)
            r = ask(which, ctx + q, 16, n_ctx)
            row = {"id": s["id"], "task": s["task"], "answer": r["_answer"], "gold": s["answers"],
                   "latency_s": r["_latency_s"], "latency_model_s": r["_latency_model_s"], "telemetry_s": r["_telemetry_s"],
                   **score(s["task"], r["_answer"], s["answers"])}
            if which in TIERED:
                tm = r.get("tiermem") or r.get("loft") or {}
                row.update(mode=tm.get("mode"), p_fetch=tm.get("p_fetch"), chunks=tm.get("chunks"), ssd_ms=tm.get("ssd_ms"))
                post(url + ("/loft/drop" if which.startswith("loft") else "/tiermem/drop"), {})
            rows.append(row)
            el = time.time() - t_start
            live(done=i + 1, correct=sum(r["em"] for r in rows), chat_tokens=len(s["ctx"]),
                 eta=el / (i + 1) * (len(test) - i - 1), last_answer=row["answer"], last_gold=s["answers"][0],
                 last_ok=bool(row["em"]))
            if (i + 1) % 25 == 0:
                print(time.strftime("%H:%M:%S"), which, f"short {i + 1}/{len(test)}", flush=True)
        res["short"] = {"rows": rows, "memory_after": memory(which)}
        json.dump(res, open(out_p, "w"), indent=1)

    if "long" in sets:
        chats = json.load(open(os.environ.get("BENCH_LONG", "bench/data/longtest2_SEALED.json")))
        res["long_set"] = os.environ.get("BENCH_LONG", "bench/data/longtest2_SEALED.json")
        # resume: keep chats already finished on this same sealed set (BENCH_RESUME=1)
        prev = res.get("long", []) if os.environ.get("BENCH_RESUME") and res.get("long_set") == os.environ.get("BENCH_LONG") else []
        prev_ids = {c["id"] for c in prev}
        out = list(prev)
        nq = sum(len(c["questions"]) for c in chats)
        t_start = time.time()
        done_q = sum(len(c["questions"]) for c in prev)
        correct_q = sum(q["em"] for c in prev for q in c["questions"])
        live(model=which, phase="long chats", done=done_q, total=nq, correct=correct_q, chat_tokens=None, started=t_start, eta=None)
        q_base = done_q
        for c in chats:
            if c["id"] in prev_ids:
                continue
            live(chat_tokens=c["n_tokens"], note=f"reading a {c['n_tokens']:,}-token chat")
            n_ctx = 1024 * math.ceil((c["n_tokens"] + 256) / 1024)
            t = time.perf_counter()
            r0 = ask(which, c["text"], 0 if which in TIERED else 1, n_ctx)  # store / warm the prompt cache
            ingest_s = time.perf_counter() - t
            ingest_tel = r0["_telemetry_s"]
            qrows = []
            for q in c["questions"]:
                r = ask(which, c["text"] + q["q"], 16, n_ctx)
                row = {"task": q["task"], "depth": q["depth"], "answer": r["_answer"], "gold": q["answers"],
                       "latency_s": r["_latency_s"], "latency_model_s": r["_latency_model_s"], "telemetry_s": r["_telemetry_s"],
                       **score(q["task"], r["_answer"], q["answers"])}
                if which in TIERED:
                    tm = r.get("tiermem") or r.get("loft") or {}
                    row.update(mode=tm.get("mode"), p_fetch=tm.get("p_fetch"), chunks=tm.get("chunks"), ssd_ms=tm.get("ssd_ms"))
                qrows.append(row)
                done_q += 1
                correct_q += row["em"]
                el = time.time() - t_start
                live(done=done_q, correct=correct_q, eta=el / (done_q - q_base) * (nq - done_q), note="answering questions",
                     last_answer=row["answer"], last_gold=q["answers"][0], last_ok=bool(row["em"]))
            mem = memory(which)
            if which in TIERED:
                mem["tiermem_stats"] = get(url + ("/loft/stats" if which.startswith("loft") else "/tiermem/stats"))
                post(url + ("/loft/drop" if which.startswith("loft") else "/tiermem/drop"), {})
            else:
                try:
                    mem["ollama_ps"] = get(url + "/api/ps")
                except Exception:
                    pass
            out.append({"id": c["id"], "n_tokens": c["n_tokens"], "num_ctx": n_ctx, "ingest_s": ingest_s - ingest_tel,
                        "ingest_telemetry_s": ingest_tel,
                        "questions": qrows, "memory": mem})
            acc = sum(r["em"] for r in qrows) / len(qrows)
            print(time.strftime("%H:%M:%S"), which, c["id"], c["n_tokens"], "tokens: EM", f"{acc:.0%}",
                  f"footprint {mem['footprint_bytes'] / 2**30:.2f} GB (peak {mem['footprint_peak_bytes'] / 2**30:.2f})", flush=True)
            res["long"] = out
            json.dump(res, open(out_p, "w"), indent=1)


if __name__ == "__main__":
    main()
