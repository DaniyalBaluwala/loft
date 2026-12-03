"""`loft`: a terminal chat with Loft memory underneath.

Every turn (and any file you /load) becomes part of one long conversation that Loft keeps on the SSD;
the model only ever sees the start, the recent turns and the parts that match your message.
"""
import hashlib
import json
import os
import time
import urllib.request

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

AQUA, BLUE, DIM = "#00b894", "#257de0", "grey50"
PREAMBLE = "The following is a conversation between a user and a helpful, accurate assistant.\n"
COMMANDS = {
    "/load": "add a text file to the conversation (e.g. /load notes.txt)",
    "/stats": "what Loft keeps in RAM vs on the SSD",
    "/compare": "toggle: also ask stock Ollama with the whole conversation",
    "/models": "list your local Ollama models",
    "/model": "switch model (e.g. /model qwen3:8b)",
    "/clear": "start a new conversation",
    "/save": "save the conversation to a file",
    "/help": "show commands",
    "/exit": "quit",
}


def _kv_bytes_per_token(url, model):
    """Best effort: KV cache size per token from Ollama's model metadata (2 x layers x kv_heads x head_dim x 2 bytes)."""
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(
            url + "/api/show", json.dumps({"model": model}).encode(), {"Content-Type": "application/json"}), timeout=10))
        mi = r.get("model_info", {})
        arch = mi.get("general.architecture", "")
        g = lambda k: mi.get(f"{arch}.{k}")
        layers, kvh = g("block_count"), g("attention.head_count_kv")
        hd = g("attention.key_length") or (g("embedding_length") // g("attention.head_count") if g("attention.head_count") else None)
        if isinstance(kvh, list):
            kvh = max(kvh)
        return 2 * layers * kvh * hd * 2 if layers and kvh and hd else None
    except Exception:
        return None


def _fmt_bytes(b):
    return f"{b / 2**30:.1f} GB" if b >= 2**30 else f"{b / 2**20:.1f} MB" if b >= 2**20 else f"{b / 2**10:.0f} KB"


class ChatUI:
    def __init__(self, args, make_engine):
        self.a, self.make_engine = args, make_engine
        self.con = Console(highlight=False)
        self.compare = bool(getattr(args, "compare", False))
        self._start_engine()

    # ---------------------------------------------------------------- engine / conversation
    def _start_engine(self):
        with self.con.status(f"[{DIM}]starting Loft ...", spinner="dots"):
            self.eng = self.make_engine(self.a)
        be = getattr(self.eng, "be", None)
        self.model = be.model if be else self.a.hf
        self.url = be.url if be else None
        self.kv_tok = _kv_bytes_per_token(self.url, self.model) if be and be.kind == "ollama" else (
            getattr(self.eng, "store", None) and self.eng.store.bytes_per_token)
        self._new_conversation()

    def _new_conversation(self):
        self.cid = hashlib.sha256(f"{time.time()}".encode()).hexdigest()[:16]
        self.eng.ingest(self.cid, self.eng.encode(PREAMBLE), text=PREAMBLE)
        self.turns = 0

    @property
    def s(self):
        return self.eng.sessions[self.cid]

    def _append(self, text):
        self.eng.append(self.cid, self.eng.encode(text), text=text)

    # ---------------------------------------------------------------- UI
    def logo(self):
        """The Loft logo, on terminals wide enough for it (skip with --no-logo)."""
        if getattr(self.a, "no_logo", False) or self.con.width < 70:
            return
        art = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.txt")).read().rstrip("\n")
        self.con.print(Text(art, style=AQUA))  # Text, not markup: the art contains [ ] characters

    def banner(self):
        self.logo()
        t = Text()
        t.append("◆ Loft", style=f"bold {AQUA}")
        t.append("  chat memory on the SSD, not in RAM\n\n", style=DIM)
        t.append("model   ", style=DIM)
        t.append(f"{self.model}", style="bold")
        t.append("  (local)\n" if self.url else "  (native)\n", style=DIM)
        t.append("memory  ", style=DIM)
        t.append(f"{os.path.expanduser(self.a.store)}\n", style="")
        t.append("search  ", style=DIM)
        em = getattr(self.a, "embed_model", None)
        if em:
            t.append(f"words + meaning ({em})\n", style="")
        else:
            t.append("words only", style="")
            t.append("  (for search by meaning: ollama pull nomic-embed-text)\n", style=DIM)
        t.append("\n/load a file · /stats · /compare · /help · Ctrl+D to quit", style=DIM)
        self.con.print(Panel(t, border_style=AQUA, padding=(1, 2)))

    def status_line(self, dt, info):
        s = self.s
        ram = sum(self.eng.resident_bytes(s).get(k, 0) for k in ("index", "window_kv"))
        saw = info.get("prompt_tokens")
        parts = [f"⚡ {dt:.1f}s", f"model read {saw:,} of {s.n:,} tokens" if saw else f"short chat, sent whole ({s.n:,} tokens)",
                 f"chat in RAM {_fmt_bytes(ram)}"]
        if self.kv_tok and s.n > 2048:
            parts.append(f"full KV would be {_fmt_bytes(self.kv_tok * s.n)}")
        mode = info.get("mode")
        if mode == "fetch":
            parts.append(f"pulled {info.get('chunks', 0)} chunks from SSD")
        self.con.print("  " + " · ".join(parts), style=DIM)

    def help(self):
        tb = Table.grid(padding=(0, 2))
        for k, v in COMMANDS.items():
            tb.add_row(Text(k, style=f"bold {AQUA}"), Text(v, style=DIM))
        self.con.print(tb)

    # ---------------------------------------------------------------- commands
    def cmd(self, line):
        c, _, arg = line.strip().partition(" ")
        arg = arg.strip()
        if c in ("/exit", "/quit"):
            raise EOFError
        if c == "/help":
            return self.help()
        if c == "/clear":
            self.eng.drop(self.cid)
            self._new_conversation()
            return self.con.print("  new conversation", style=DIM)
        if c == "/compare":
            if not self.url:
                return self.con.print("  /compare needs an Ollama model", style="yellow")
            self.compare = not self.compare
            return self.con.print(f"  compare with stock Ollama: {'on' if self.compare else 'off'}", style=DIM)
        if c == "/load":
            return self.load(arg)
        if c == "/stats":
            return self.stats()
        if c == "/save":
            path = os.path.expanduser(arg or "loft_conversation.txt")
            open(path, "w").write(self.s.text)
            return self.con.print(f"  saved to {path}", style=DIM)
        if c == "/models":
            return self.models()
        if c == "/model":
            if not arg:
                return self.con.print(f"  current model: {self.model}", style=DIM)
            if self.a.hf:
                self.a.hf = arg
            else:
                self.a.ollama = arg
            self._start_engine()
            return self.con.print(f"  switched to {self.model} (new conversation)", style=DIM)
        self.con.print(f"  unknown command {c}. /help lists them.", style="yellow")

    def load(self, path):
        p = os.path.expanduser(path)
        if not path or not os.path.isfile(p):
            return self.con.print(f"  no such file: {path or '(give a path)'}", style="yellow")
        text = open(p, encoding="utf-8", errors="replace").read()
        with self.con.status(f"[{DIM}]storing {os.path.basename(p)} ...", spinner="dots"):
            t = time.perf_counter()
            self._append(f"\n[The user shared the file {os.path.basename(p)}:]\n{text}\n[End of file.]\n")
        n = len(self.eng.encode(text))
        self.con.print(f"  ✓ loaded {os.path.basename(p)}: {n:,} tokens in {time.perf_counter() - t:.1f}s, now on the SSD",
                       style=AQUA)

    def stats(self):
        s = self.s
        r = self.eng.resident_bytes(s)
        tb = Table(show_header=False, box=None, padding=(0, 2))
        tb.add_row("conversation", f"{s.n:,} tokens")
        tb.add_row("kept in RAM", _fmt_bytes(sum(r.get(k, 0) for k in ("index", "window_kv"))))
        if self.kv_tok:
            tb.add_row("full KV cache would be", _fmt_bytes(self.kv_tok * s.n))
        tb.add_row("on the SSD", os.path.expanduser(self.a.store))
        tb.add_row("model", self.model)
        self.con.print(Panel(tb, title="Loft memory", border_style=AQUA, expand=False))

    def models(self):
        try:
            ms = json.load(urllib.request.urlopen((self.url or "http://127.0.0.1:11434") + "/api/tags", timeout=5))["models"]
        except Exception:
            return self.con.print("  can't reach Ollama", style="yellow")
        for m in ms:
            cloud = "cloud" in m["name"]
            self.con.print(f"  {'•' if m['name'] != self.model else '◆'} {m['name']}"
                           + ("  (cloud: leaves your machine)" if cloud else ""), style="yellow" if cloud else "")

    # ---------------------------------------------------------------- one turn
    def turn(self, msg):
        q = f"User: {msg.strip()}\nAssistant:"
        with self.con.status(f"[{DIM}]thinking ...", spinner="dots"):
            t = time.perf_counter()
            text, info = self.eng.answer(self.cid, self.eng.encode(q), max_new=self.a.max_tokens,
                                         stop=["\nUser:", "\nuser:", "\n\n\n"], temperature=self.a.temperature)
            dt = time.perf_counter() - t
        ans = text.strip() or "…"
        if ans.count("```") % 2:  # answer hit the length limit inside a code block: close it
            ans += "\n```"
        self.con.print(Text("◆ ", style=f"bold {AQUA}"), end="")
        self.con.print(Markdown(ans))
        self.status_line(dt, info)
        if self.compare:
            self.stock(q)
        self._append(f"{q} {ans}\n")
        self.turns += 1

    def stock(self, q):
        prompt = self.s.text + q
        body = {"model": self.model, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "10m",
                "options": {"num_predict": self.a.max_tokens, "temperature": 0, "top_k": 1, "stop": ["\nUser:"],
                            "num_ctx": max(4096, 1024 * (len(prompt) // 3000 + 2))}}
        with self.con.status(f"[{DIM}]stock Ollama is reading the whole conversation ...", spinner="dots"):
            t = time.perf_counter()
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                self.url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
            dt = time.perf_counter() - t
        ans = r.get("response", "").split("\nUser:")[0].strip()
        self.con.print(Text(f"  stock Ollama ({dt:.1f}s): ", style=f"bold {BLUE}") + Text(ans or "…"))

    # ---------------------------------------------------------------- loop
    def run(self, preload=None):
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import WordCompleter
        from prompt_toolkit.formatted_text import HTML
        from prompt_toolkit.history import FileHistory

        self.banner()
        if preload:
            self.load(preload)
        os.makedirs(os.path.expanduser(self.a.store), exist_ok=True)
        ps = PromptSession(history=FileHistory(os.path.join(os.path.expanduser(self.a.store), ".history")),
                           completer=WordCompleter(list(COMMANDS), sentence=True))
        while True:
            try:
                line = ps.prompt(HTML(f'<style fg="{AQUA}"><b>› </b></style>'))
            except KeyboardInterrupt:
                continue
            except EOFError:
                break
            if not line.strip():
                continue
            try:
                if line.startswith("/"):
                    self.cmd(line)
                else:
                    self.turn(line)
            except EOFError:
                break
            except Exception as e:  # keep the chat alive on backend errors
                self.con.print(f"  error: {e}", style="red")
        self.con.print("  bye. Your conversation stays in " + os.path.expanduser(self.a.store), style=DIM)
