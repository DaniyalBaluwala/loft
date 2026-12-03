"""Proxy mode: Loft in front of a model server you already run - Ollama, llama.cpp server,
LM Studio, vLLM, Colibri (anything with Ollama's /api/generate or an OpenAI-style /v1/completions).

The server never sees the whole long chat. Loft keeps the chat on the SSD with a small index in RAM
and sends the server only: the first few tokens + the parts of the chat that match the question +
the last few tokens + the question. The server can therefore run with a small context (num_ctx),
so its KV cache stays small no matter how long the chat gets.
"""
import json
import math
import os
import time
import urllib.request

from .checker import Checker, features
from .index import ChatIndex, PieceTokenizer
from .loops import stop_loop


class Backend:
    def __init__(self, url, model, kind="ollama", ctx=4096, timeout=3600, repeat_penalty=None):
        self.url, self.model, self.kind, self.ctx, self.timeout = url.rstrip("/"), model, kind, ctx, timeout
        self.repeat_penalty = repeat_penalty

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=self.timeout))

    def complete(self, prompt, max_tokens, stop=None, top_logprobs=0, temperature=0.0):
        """-> (text, first-token top probabilities, min probability of the kept tokens)"""
        text, top, lps = self._complete(prompt, max_tokens, stop, top_logprobs, temperature)
        cut = min([text.find(x) for x in (stop or []) if x and x in text] or [len(text)])
        kept, n = [], 0  # confidence over the tokens before the stop string only
        for tok, lp in lps:
            if n >= cut:
                break
            n += len(tok)
            kept.append(lp)
        text = text[:cut]
        text = stop_loop(text) or text
        return text, top, min([math.exp(x) for x in kept] or [1.0])

    def _stream_until(self, body, stop):
        """Ollama ignores `stop` in raw mode, so stream and hang up as soon as a stop string appears
        (closing the connection makes Ollama stop generating): no time wasted on text that is thrown away."""
        body = dict(body, stream=True)
        req = urllib.request.Request(self.url + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        text = ""
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:
                if not line.strip():
                    continue
                d = json.loads(line)
                piece = d.get("response", "")
                text += piece
                if any(x in text for x in stop) or d.get("done"):
                    break
                if "\n" in piece or len(text) % 64 < len(piece):  # loop guard: stop a model that repeats itself
                    cut = stop_loop(text)
                    if cut is not None:
                        return cut, [], []
        return text, [], []

    def _complete(self, prompt, max_tokens, stop, top_logprobs, temperature):
        if self.kind == "ollama":
            body = {"model": self.model, "prompt": prompt, "raw": True, "stream": False, "keep_alive": "30m",
                    "options": {"num_predict": max_tokens, "temperature": temperature, "top_k": 1 if not temperature else 40,
                                "num_ctx": self.ctx, **({"stop": stop} if stop else {}),
                                **({"repeat_penalty": self.repeat_penalty, "repeat_last_n": 256} if self.repeat_penalty else {})}}
            if top_logprobs:
                body.update(logprobs=True, top_logprobs=min(top_logprobs, 20))
            if stop and not top_logprobs:
                return self._stream_until(body, stop)
            r = self._post("/api/generate", body)
            lps = r.get("logprobs") or []
            top = [math.exp(x["logprob"]) for x in (lps[0].get("top_logprobs") or [])] if lps else []
            return r.get("response", ""), top, [(x.get("token", ""), x["logprob"]) for x in lps]
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature,
                **({"stop": stop} if stop else {}), **({"repeat_penalty": self.repeat_penalty} if self.repeat_penalty else {})}
        if top_logprobs:
            body["logprobs"] = top_logprobs
        r = self._post("/v1/completions", body)
        ch = r["choices"][0]
        lp = ch.get("logprobs") or {}
        tops = lp.get("top_logprobs") or []
        top = [math.exp(v) for v in tops[0].values()] if tops and tops[0] else []
        pairs = [(t, v) for t, v in zip(lp.get("tokens") or [], lp.get("token_logprobs") or []) if v is not None]
        return ch.get("text", ""), top, pairs


class Session:
    def __init__(self, chat_id, text, ids, index):
        self.chat_id, self.text, self.ids, self.index = chat_id, text, ids, index

    @property
    def n(self):
        return len(self.ids)


class ProxyLoft:
    def __init__(self, backend, tokenizer=None, store_root="~/.loft/text", sink=4, recent=28, budget=256, chunk=32,
                 neighbours=True, checker=None, passthrough_tokens=0, vocab_size=150000, always_fetch=False,
                 embed=None, context_tokens=0, context_weight=0.5, repeat_penalty=None):
        self.be = backend
        if repeat_penalty:
            backend.repeat_penalty = repeat_penalty
        if tokenizer:
            try:
                from transformers import AutoTokenizer
            except ImportError:
                raise SystemExit("loft: --tokenizer needs the tokenizer extra: pip install 'loft-llm[tokenizer]' "
                                 "(or leave out --tokenizer: Loft then splits text itself)")
            self.tok = AutoTokenizer.from_pretrained(tokenizer)
            self._enc = lambda t: self.tok(t, add_special_tokens=False)["input_ids"]
        else:
            self.tok = PieceTokenizer()
            self._enc = self.tok.encode
        self.name = "loft-" + backend.model.replace(":", "-")
        self.root = os.path.expanduser(store_root)
        os.makedirs(self.root, exist_ok=True)
        self.sink_n, self.recent_n, self.budget, self.chunk = sink, recent, budget, chunk
        self.neighbours, self.passthrough, self.vocab = neighbours, passthrough_tokens, vocab_size
        self.checker = checker or Checker.load()
        self.always_fetch = always_fetch  # skip the checker: always bring back matching parts (chat mode)
        self.context_tokens, self.context_weight = context_tokens, context_weight
        self.embedder = None
        if embed:
            from .index import Embedder
            self.embedder = Embedder(embed, backend.url if backend.kind == "ollama" else "http://127.0.0.1:11434")
        self.sessions = {}
        self.stats = {"bytes_written": 0, "bytes_read": 0}

    def encode(self, text):
        return self._enc(text)

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def ingest(self, chat_id, ids, text=""):
        t0 = time.perf_counter()
        p = os.path.join(self.root, f"{chat_id}.txt")
        with open(p, "w") as f:  # the chat itself lives on the SSD; RAM keeps ids + index
            f.write(text)
        self.stats["bytes_written"] += len(text.encode())
        s = Session(chat_id, text, list(ids), ChatIndex(ids, self.chunk, self.decode, self.embedder))
        self.sessions[chat_id] = s
        return s, {"ingest_s": time.perf_counter() - t0, "tokens": len(ids)}

    def append(self, chat_id, new_ids, text=""):
        s = self.sessions[chat_id]
        s.ids += list(new_ids)
        s.text += text
        s.index.extend(new_ids)
        with open(os.path.join(self.root, f"{chat_id}.txt"), "a") as f:
            f.write(text)
        return s

    def drop(self, chat_id):
        self.sessions.pop(chat_id, None)
        p = os.path.join(self.root, f"{chat_id}.txt")
        if os.path.exists(p):
            os.remove(p)

    def resident_bytes(self, s):
        return {"index": s.index.bytes_in_ram()}

    def query(self, s, q_text, context=None):
        """What to search the chat for: the question, plus (at a lower weight) the turn just before it,
        so a vague follow-up ("what was their name again?") still finds what the previous turn was about.
        context: that turn's text; None = the last `context_tokens` tokens of the chat (0 = off: right for
        one-off questions, where the end of the chat is unrelated and would only take retrieval space)."""
        if context is None:
            context = self.decode(s.ids[-self.context_tokens:]) if self.context_tokens else ""
        return [(q_text, 1.0)] + ([(context, self.context_weight)] if context and context.strip() else [])

    def answer(self, chat_id, q_ids, max_new=64, stop=None, temperature=0.0, context=None):
        s = self.sessions[chat_id]
        t0 = time.perf_counter()
        q_text = self.decode(q_ids)
        if s.n <= self.passthrough:  # short chat: send it unchanged (identical to using the server directly)
            text, _, _ = self.be.complete(s.text + q_text, max_new, stop, temperature=temperature)
            return text.strip(), {"mode": "passthrough", "latency_s": time.perf_counter() - t0}
        rs = max(self.sink_n, s.n - self.recent_n)
        rs -= rs % self.chunk if rs > self.chunk else 0
        rs = max(rs, min(self.sink_n, s.n))
        exclude = set(range(rs // self.chunk, s.index.n_chunks))
        head, tail = self.decode(s.ids[:self.sink_n]), self.decode(s.ids[rs:])
        cheap_prompt = head + tail + q_text
        top, f = [], None
        if not self.always_fetch:
            _, top, _ = self.be.complete(cheap_prompt, 1, stop, top_logprobs=32)
            f = features(s.index, q_ids, top, self.vocab, exclude)
        if top and not self.checker.fetch(f):
            text, _, conf = self.be.complete(cheap_prompt, max_new, stop, temperature=temperature)
            info = {"mode": "cheap", "prompt_tokens": self.sink_n + s.n - rs + len(q_ids)}
        else:  # fetch (also when the server gives no logprobs: always fetch)
            pick = s.index.pick(self.query(s, q_text, context), exclude, self.budget, self.neighbours)
            body = []
            for c in pick:
                body += s.ids[max(c * self.chunk, self.sink_n):min((c + 1) * self.chunk, rs)]
            prompt = head + self.decode(body) + tail + q_text
            text, _, conf = self.be.complete(prompt, max_new, stop, temperature=temperature)
            info = {"mode": "fetch", "chunks": len(pick), "prompt_tokens": self.sink_n + len(body) + s.n - rs + len(q_ids)}
        info.update(p_fetch=self.checker.p_fetch(f) if f else None, latency_s=time.perf_counter() - t0, conf=conf)
        return text.strip(), info
