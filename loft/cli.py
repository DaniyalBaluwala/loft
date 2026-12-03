"""Loft command line.

  loft ask notes.txt "What is the vault password?"     one question, one command (uses your local Ollama)
  loft                                                 terminal chat (Loft memory underneath)
  loft chat notes.txt                                  chat about a long file
  loft ask notes.txt "..." --compare                   also ask stock Ollama, side by side
  loft serve --ollama qwen3:8b                         Ollama-compatible server for apps
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.request

SUPPORT = ""  # donation link: added later
OLLAMA = "http://127.0.0.1:11434"


def _thanks(store):
    """One friendly note on the first run only. Never blocks; delete ~/.loft/.thanked to see it again."""
    root = os.path.expanduser(store)
    flag = os.path.join(root, ".thanked")
    if os.path.exists(flag):
        return
    print("Thanks for trying Loft! It's free and open source (AGPL-3.0).\n"
          + (f"If it saves you RAM, you can support it here: {SUPPORT}\n" if SUPPORT else "")
          + "Companies shipping it in a product: see COMMERCIAL.md.\n", file=sys.stderr, flush=True)
    os.makedirs(root, exist_ok=True)
    open(flag, "w").close()


def _die(msg):
    print(f"loft: {msg}", file=sys.stderr)
    sys.exit(1)


def _local_ollama_model(url):
    """First LOCAL model in Ollama (cloud models are skipped: they would send your text off the machine)."""
    try:
        tags = json.load(urllib.request.urlopen(url + "/api/tags", timeout=5)).get("models", [])
    except Exception:
        _die(f"can't reach Ollama at {url}. Start the Ollama app (or `ollama serve`), or use --hf MODEL.")
    local = [m["name"] for m in tags if "cloud" not in m["name"] and m.get("remote_host") is None and m.get("size", 1) > 0
             and "embed" not in m["name"] and ((m.get("details") or {}).get("family") or "").lower() not in ("bert", "nomic-bert")]
    if not local:
        _die("no local model in Ollama. Pull one first, e.g. `ollama pull qwen3:4b`.")
    return local[0]


def _add_model_args(p, required=False, chat=False):
    g = p.add_mutually_exclusive_group(required=required)
    g.add_argument("--ollama", metavar="MODEL", help="a model in your Ollama (default: the first local one)")
    g.add_argument("--hf", metavar="MODEL", help="native mode: Loft runs this Hugging Face model itself")
    g.add_argument("--openai", metavar="MODEL", help="a model on an OpenAI-style /v1/completions server")
    p.add_argument("--backend-url", default=None, help="server for --ollama/--openai (default Ollama on :11434)")
    p.add_argument("--ctx", type=int, default=4096, help="context the backend runs with (small = little RAM)")
    p.add_argument("--tokenizer", default=None, help="the model's Hugging Face tokenizer (optional)")
    p.add_argument("--device", default=None, help="native mode: cuda | mps | cpu (default: best available)")
    p.add_argument("--store", default="~/.loft", help="where chats are kept on disk")
    # chat keeps more of the recent turns and leaves short conversations untouched; ask/serve use the benchmarked settings
    p.add_argument("--recent", type=int, default=512 if chat else 28, help="tokens at the end of the chat always kept in RAM")
    p.add_argument("--budget", type=int, default=1536 if chat else 256, help="tokens of the chat brought back per question")
    p.add_argument("--embed", default="auto" if chat else "none", metavar="MODEL",
                   help="local Ollama embedding model to also search the chat by meaning, e.g. nomic-embed-text "
                        "(auto = use one if installed, none = keywords only)")
    p.add_argument("--fetch", choices=["auto", "always"], default="always" if chat else "auto",
                   help="always bring back matching parts of the chat, or let the checker decide (auto)")
    p.add_argument("--repeat-penalty", type=float, default=1.1 if chat else None,
                   help="discourage the model from repeating itself (1.0 = off)")
    p.add_argument("--passthrough", type=int, default=2048 if chat else 0,
                   help="chats up to N tokens are sent unchanged (0 = always tier)")
    p.add_argument("--reload-tau", type=float, default=None, help="native mode: full KV reload when answer confidence < tau")


def _embed_model(a):
    """--embed: a model name, none, or auto (the first embedding model installed in the local Ollama, if any)."""
    e = (getattr(a, "embed", None) or "none").strip()
    if e.lower() in ("none", "off", "0", ""):
        return None
    url = (a.backend_url if a.ollama and a.backend_url else None) or OLLAMA
    try:
        tags = json.load(urllib.request.urlopen(url + "/api/tags", timeout=5)).get("models", [])
    except Exception:
        return None if e == "auto" else _die(f"--embed {e}: can't reach Ollama at {url}")
    names = [m["name"] for m in tags]
    if e != "auto":
        if not any(n == e or n.split(":")[0] == e for n in names):
            _die(f"embedding model {e} isn't in Ollama. Get it with: ollama pull {e}")
        return e
    fam = lambda m: ((m.get("details") or {}).get("family") or "").lower()
    for m in tags:
        n = m["name"].lower()
        if "cloud" not in n and ("embed" in n or "minilm" in n or "bge" in n or fam(m) in ("bert", "nomic-bert")):
            return m["name"]
    return None


def _engine(a):
    if getattr(a, "budget", None) and getattr(a, "max_tokens", None) and a.cmd == "chat":
        # keep the whole prompt + reply inside the backend's context window
        a.budget = max(256, min(a.budget, a.ctx - a.recent - a.max_tokens - 256))
    a.embed_model = _embed_model(a)
    common = dict(recent=a.recent, budget=a.budget, always_fetch=a.fetch == "always", embed=a.embed_model,
                  context_tokens=48 if a.cmd == "chat" else 0,
                  repeat_penalty=a.repeat_penalty if a.repeat_penalty and a.repeat_penalty != 1.0 else None)
    if a.hf:
        from .native import NativeLoft
        print(f"loading {a.hf} ...", file=sys.stderr, flush=True)
        return NativeLoft(a.hf, store_root=a.store + "/kv", device=a.device, reload_tau=a.reload_tau,
                          embed_url=OLLAMA, **common)
    from .proxy import Backend, ProxyLoft
    kind = "openai" if a.openai else "ollama"
    url = a.backend_url or (OLLAMA if kind == "ollama" else "http://127.0.0.1:8000")
    model = a.openai or a.ollama or _local_ollama_model(url)
    a.ollama = a.ollama or (model if kind == "ollama" else None)
    rp = common.pop("repeat_penalty")
    return ProxyLoft(Backend(url, model, kind, ctx=a.ctx, repeat_penalty=rp), tokenizer=a.tokenizer,
                     store_root=a.store + "/text", passthrough_tokens=a.passthrough, **common)


def _prompt(q, raw):
    return q if raw else f"\nQuestion: {q.strip()}\nAnswer:"


def _load_chat(eng, path):
    try:
        text = open(os.path.expanduser(path), encoding="utf-8", errors="replace").read()
    except OSError as e:
        _die(str(e))
    if not text.endswith("\n"):
        text += "\n"
    ids = eng.encode(text)
    cid = hashlib.sha256(text.encode()).hexdigest()[:16]
    t = time.perf_counter()
    eng.ingest(cid, ids, text=text)
    return cid, text, len(ids), time.perf_counter() - t


def _stock(a, text, q):
    """The same question to stock Ollama with the whole chat (for --compare)."""
    url = a.backend_url or OLLAMA
    prompt = text + _prompt(q, a.raw)
    n_ctx = 1024 * math.ceil((len(prompt) / 3 + a.max_tokens + 64) / 1024)
    body = {"model": a.ollama, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "10m",
            "options": {"num_predict": a.max_tokens, "temperature": 0, "top_k": 1, "num_ctx": max(4096, n_ctx)}}
    t = time.perf_counter()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/api/generate", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=3600))
    return _first_line(r.get("response", "")), time.perf_counter() - t


def _first_line(t):
    return t.strip().split("\n")[0].strip()


def _answer(eng, cid, a, q):
    stop = None if a.raw else ["\n"]
    t = time.perf_counter()
    text, info = eng.answer(cid, eng.encode(_prompt(q, a.raw)), max_new=a.max_tokens, stop=stop)
    return (text.strip() if a.raw else _first_line(text)), time.perf_counter() - t, info


def _report(eng, cid, a, q, n_tok):
    ans, dt, info = _answer(eng, cid, a, q)
    print(ans)
    s = eng.sessions[cid]
    ram = sum(eng.resident_bytes(s).get(k, 0) for k in ("index", "window_kv"))
    print(f"  [loft {dt:.1f}s · model saw {info.get('prompt_tokens', '?')} of {n_tok:,} tokens · "
          f"chat state in RAM {ram / 2**20:.1f} MB]", file=sys.stderr)
    if a.compare:
        if not a.ollama:
            print("  [--compare needs an Ollama model]", file=sys.stderr)
            return
        print("  [stock Ollama: reading the whole chat ...]", file=sys.stderr, flush=True)
        sans, sdt = _stock(a, s.text, q)
        print(f"  [stock {sdt:.1f}s] {sans}", file=sys.stderr)


def cmd_ask(a):
    eng = _engine(a)
    cid, _, n, _ = _load_chat(eng, a.file)
    _report(eng, cid, a, a.question, n)


def cmd_chat(a):
    from .tui import ChatUI
    ChatUI(a, _engine).run(preload=a.file)


def cmd_serve(a):
    from .server import serve
    serve(_engine(a), a.host, a.port)


def main():
    ap = argparse.ArgumentParser(prog="loft", description="Tiered chat memory for local LLMs: the chat lives on the SSD, not in RAM.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n", 2)[2])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ask", help="ask one question about a long text file")
    p.add_argument("file")
    p.add_argument("question")
    p = [p]
    c = sub.add_parser("chat", help="terminal chat with Loft memory (this is what plain `loft` opens)")
    c.add_argument("file", nargs="?", default=None, help="optional text file to load into the conversation")
    for x in (p[0], c):
        _add_model_args(x, chat=x is c)
        x.add_argument("--compare", action="store_true", help="also ask stock Ollama with the whole text and show both")
    p[0].add_argument("--raw", action="store_true", help="send the question as-is (no 'Question: ... Answer:' wrapper)")
    p[0].add_argument("--max-tokens", type=int, default=64)
    c.add_argument("--max-tokens", type=int, default=1024)
    c.add_argument("--temperature", type=float, default=0.0)
    c.add_argument("--no-logo", action="store_true", help="don't show the logo at start")

    s = sub.add_parser("serve", help="run an Ollama-compatible server for apps")
    _add_model_args(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=11435)

    argv = sys.argv[1:]
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv = ["chat"] + argv  # plain `loft` opens the chat
    a = ap.parse_args(argv)
    _thanks(a.store)
    {"ask": cmd_ask, "chat": cmd_chat, "serve": cmd_serve}[a.cmd](a)


if __name__ == "__main__":
    main()
