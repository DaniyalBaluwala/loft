"""loft serve ...   (see README)"""
import argparse


SUPPORT = ""  # donation link: added later


def _thanks(store):
    """One friendly note on the first run only. Never blocks; delete ~/.loft/.thanked to see it again."""
    import os
    root = os.path.expanduser(store)
    flag = os.path.join(root, ".thanked")
    if os.path.exists(flag):
        return
    print("Thanks for trying Loft! It's free and open source (AGPL-3.0).\n"
          + (f"If it saves you RAM, you can support it here: {SUPPORT}\n" if SUPPORT else "")
          + "Companies shipping it in a product: see COMMERCIAL.md.\n", flush=True)
    os.makedirs(root, exist_ok=True)
    open(flag, "w").close()


def main():
    ap = argparse.ArgumentParser(prog="loft", description="Tiered chat memory for local LLMs: the chat lives on the SSD, not in RAM.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run an Ollama-compatible server with Loft memory")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--hf", metavar="MODEL", help="native mode: a Hugging Face model id or path (Loft runs the model)")
    g.add_argument("--ollama", metavar="MODEL", help="proxy mode: a model in your Ollama (e.g. qwen3:8b)")
    g.add_argument("--openai", metavar="MODEL", help="proxy mode: a model on an OpenAI-style /v1/completions server")
    s.add_argument("--backend-url", default=None, help="server for proxy mode (default Ollama http://127.0.0.1:11434)")
    s.add_argument("--ctx", type=int, default=4096, help="proxy mode: context size the backend runs with (small = little RAM)")
    s.add_argument("--tokenizer", default=None, help="proxy mode: Hugging Face tokenizer of the model (optional, more precise chunks)")
    s.add_argument("--device", default=None, help="native mode: cuda | mps | cpu (default: best available)")
    s.add_argument("--store", default="~/.loft", help="where chats are kept on disk")
    s.add_argument("--recent", type=int, default=28, help="tokens at the end of the chat always kept in RAM")
    s.add_argument("--budget", type=int, default=256, help="tokens of the chat brought back per question")
    s.add_argument("--passthrough", type=int, default=0,
                   help="chats up to this many tokens are sent unchanged (identical to no Loft); 0 = always tier")
    s.add_argument("--reload-tau", type=float, default=None,
                   help="native mode: reload the whole chat KV from SSD when the answer's min token prob < tau")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=11435)
    a = ap.parse_args()

    _thanks(a.store)
    from .server import serve
    if a.hf:
        from .native import NativeLoft
        eng = NativeLoft(a.hf, store_root=a.store + "/kv", device=a.device, recent=a.recent, budget=a.budget,
                         reload_tau=a.reload_tau)
    else:
        from .proxy import Backend, ProxyLoft
        kind = "ollama" if a.ollama else "openai"
        url = a.backend_url or ("http://127.0.0.1:11434" if kind == "ollama" else "http://127.0.0.1:8000")
        eng = ProxyLoft(Backend(url, a.ollama or a.openai, kind, ctx=a.ctx), tokenizer=a.tokenizer,
                        store_root=a.store + "/text", recent=a.recent, budget=a.budget, passthrough_tokens=a.passthrough)
    serve(eng, a.host, a.port)


if __name__ == "__main__":
    main()
