"""Same-harness baselines at an equal prompt budget (~2k tokens per question), real answers through Ollama.

  window   StreamingLLM-style: the first 4 tokens + the most recent ~2k tokens, nothing retrieved
  dense    vector-memory RAG (MemGPT/mem0-style archival search): embedding top-k only
  keyword  Loft's word index only
  loft     Loft chat defaults: words + meaning (embeddings) + previous-turn context

Sets: the sealed long-chat lookup set (bench/data/longtest2_SEALED.json, exact match, as in bench.py)
and the sealed follow-up set (bench/data/followup_test.json).

  python bench/baselines.py --set long --variant window
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from bench import em  # noqa: E402  (same exact-match scoring as the main benchmark)
import followup as F  # noqa: E402
from loft.checker import Checker  # noqa: E402
from loft.index import ChatIndex  # noqa: E402
from loft.proxy import Backend, ProxyLoft  # noqa: E402


class Never(Checker):
    def fetch(self, f):
        return False


def engine(variant, a):
    be = Backend(a.url, a.ollama, "ollama", ctx=a.ctx)
    kw = dict(tokenizer="Qwen/Qwen3-1.7B-Base", store_root="/tmp/loft_baselines", passthrough_tokens=0, context_tokens=48)
    if variant == "window":
        # equal budget: the window gets the tokens the others spend on recent + retrieved
        return ProxyLoft(be, recent=512 + 1536, budget=0, checker=Never(), **kw)
    if variant == "dense":
        ChatIndex.score_words = lambda self, query, exclude=(): [0.0] * self.n_chunks  # no keyword ranking
        kw.update(embed="nomic-embed-text", context_tokens=0)
    if variant == "loft":
        kw.update(embed="nomic-embed-text")
    return ProxyLoft(be, recent=512, budget=1536, always_fetch=True, **kw)


class Stock:
    """Plain Ollama with the whole chat in the prompt (full KV cache in RAM)."""

    def __init__(self, a):
        self.a, self.texts = a, {}
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")

    def encode(self, t):
        return self.tok(t, add_special_tokens=False)["input_ids"]

    def ingest(self, cid, ids, text=""):
        self.texts[cid] = (text, len(ids))

    def drop(self, cid):
        self.texts.pop(cid, None)

    def answer(self, cid, q_ids, max_new, stop):
        import urllib.request
        text, n = self.texts[cid]
        q = self.tok.decode(q_ids)
        body = {"model": self.a.ollama, "prompt": text + q, "raw": True, "stream": False, "keep_alive": "30m",
                "options": {"num_predict": max_new, "temperature": 0, "top_k": 1, "stop": stop,
                            "num_ctx": 1024 * ((n + len(q_ids) + max_new) // 1024 + 1)}}
        r = json.load(urllib.request.urlopen(urllib.request.Request(self.a.url + "/api/generate", json.dumps(body).encode(),
                                                                    {"Content-Type": "application/json"}), timeout=21600))
        out = r.get("response", "")
        for x in stop:
            out = out.split(x)[0]
        return out, {"prompt_tokens": n + len(q_ids)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["long", "followup"], required=True)
    ap.add_argument("--variant", choices=["window", "dense", "keyword", "loft", "stock"], required=True)
    ap.add_argument("--max-chat-tokens", type=int, default=0, help="skip chats longer than this (stock on 16 GB)")
    ap.add_argument("--ollama", default="qwen3-1.7b-base-f16")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--ctx", type=int, default=4096)
    a = ap.parse_args()
    eng = Stock(a) if a.variant == "stock" else engine(a.variant, a)
    rows = []
    if a.set == "long":
        for c in json.load(open(os.path.join(HERE, "data", "longtest2_SEALED.json"))):
            eng.ingest(c["id"], eng.encode(c["text"]), text=c["text"])
            for q in c["questions"]:
                t = time.perf_counter()
                text, info = eng.answer(c["id"], eng.encode(q["q"]), max_new=16, stop=["\n"])
                ans = text.split("\n")[0].strip()
                rows.append({"chat": c["id"], "ok": bool(em(ans, q["answers"])), "answer": ans,
                             "prompt_tokens": info.get("prompt_tokens"), "s": round(time.perf_counter() - t, 2)})
            eng.drop(c["id"])
    else:
        for c in json.load(open(os.path.join(HERE, "data", "followup_test.json"))):
            if a.max_chat_tokens and c["n_tokens"] > a.max_chat_tokens:
                continue
            base = eng.encode(c["text"])
            for kind, f, extra, q in F.questions(c):
                cid = f"{c['id']}-{f['key']}-{kind}"
                eng.ingest(cid, base + (eng.encode(extra) if extra else []), text=c["text"] + extra)
                t = time.perf_counter()
                text, info = eng.answer(cid, eng.encode(f"User: {q}\nAssistant:"), max_new=24, stop=["\nUser:", "\n\n"])
                ans = text.strip().split("\n")[0]
                rows.append({"chat": c["id"], "kind": kind, "ok": F.has(f["answer"], ans), "answer": ans,
                             "prompt_tokens": info.get("prompt_tokens"), "s": round(time.perf_counter() - t, 2)})
                eng.drop(cid)
    ok = sum(r["ok"] for r in rows)
    pt = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
    print(f"{a.set} {a.variant}: {ok}/{len(rows)} = {100 * ok / len(rows):.1f}%  avg prompt {sum(pt) / max(1, len(pt)):.0f} tok, "
          f"avg {sum(r['s'] for r in rows) / len(rows):.2f}s")
    if a.set == "followup":
        for k in ("direct", "paraphrase", "followup"):
            v = [r["ok"] for r in rows if r["kind"] == k]
            print(f"  {k}: {sum(v)}/{len(v)}")
    json.dump({"args": vars(a), "rows": rows}, open(os.path.join(HERE, "results", f"baseline_{a.set}_{a.variant}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
