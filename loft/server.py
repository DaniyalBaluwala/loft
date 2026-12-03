"""Ollama-compatible HTTP server, so any app that talks to Ollama can use Loft unchanged
(point it at http://127.0.0.1:11435 instead of :11434, or `OLLAMA_HOST=127.0.0.1:11435 ollama run <name>`).

Ollama's API is stateless: every request carries the whole conversation. Loft recognises the
conversation it already stored (longest stored prefix of the prompt), stores only what is new,
and answers the new part with the tiered memory.
  /api/generate : num_predict=0 just stores the prompt; otherwise prompt = stored chat + question
  /api/chat     : all messages except the last = the conversation; the last = the question
Endpoints: /api/version /api/tags /api/show /api/ps /api/generate /api/chat /loft/stats /loft/drop
"""
import hashlib
import json
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()


def _now():
    return datetime.now(timezone.utc).isoformat()


class App:
    def __init__(self, engine):
        self.e = engine
        self.stats = {"requests": 0, "cheap": 0, "fetch": 0, "passthrough": 0, "stored_tokens": 0}

    def find(self, text):
        best = None
        for s in self.e.sessions.values():
            if s.text and text.startswith(s.text) and (best is None or len(s.text) > len(best.text)):
                best = s
        return best

    def ensure(self, conv):
        s = self.find(conv)
        if s is None:
            ids = self.e.encode(conv)
            s, _ = self.e.ingest(hashlib.sha256(conv.encode()).hexdigest()[:16], ids, text=conv)
            self.stats["stored_tokens"] += len(ids)
        elif len(conv) > len(s.text):
            extra = conv[len(s.text):]
            ids = self.e.encode(extra)
            self.e.append(s.chat_id, ids, text=extra)
            self.stats["stored_tokens"] += len(ids)
        return s

    def generate(self, prompt, opts, conversation=None, context=None):
        n_pred = int(opts.get("num_predict", 256))
        stop = opts.get("stop")
        stop = [stop] if isinstance(stop, str) else stop
        temp = float(opts.get("temperature", 0.0) or 0.0)
        if conversation is not None:
            s, question = (self.ensure(conversation) if conversation else None), prompt
        else:
            s = self.find(prompt)
            if s is not None:
                question = prompt[len(s.text):]
            elif n_pred == 0:
                s, question = self.ensure(prompt), ""
            else:  # unknown prompt: store all but its last 64 tokens, the rest is the question
                ids = self.e.encode(prompt)
                cut = max(0, len(ids) - 64)
                conv = self.e.decode(ids[:cut])
                s = self.ensure(conv) if cut else None
                question = prompt[len(conv):] if cut else prompt
            if n_pred > 0 and s is not None:
                qids = self.e.encode(question)
                head = s.text + self.e.decode(qids[:-64])
                if len(qids) > 512 and prompt.startswith(head):  # long new part = new conversation: store all but its last 64 tokens
                    s = self.ensure(head)
                    question = prompt[len(s.text):]
        info = {"mode": "stored"}
        text = ""
        if n_pred > 0:
            q = self.e.encode(question)
            if s is None:  # nothing to remember: plain generation
                s, _ = self.e.ingest(hashlib.sha256(question.encode()).hexdigest()[:16], q[:1], text="")
                q = q[1:] or q
            kw = {"context": context} if context else {}
            text, info = self.e.answer(s.chat_id, q, max_new=n_pred, stop=stop, temperature=temp, **kw)
            self.stats[info["mode"]] = self.stats.get(info["mode"], 0) + 1
        self.stats["requests"] += 1
        info["resident_bytes"] = self.e.resident_bytes(s) if s else {}
        return text, info

    def chat_split(self, msgs):
        """(conversation text, question text) for a list of chat messages, using the model's chat
        template when one is available."""
        tok = getattr(self.e, "tok", None)
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            conv = tok.apply_chat_template(msgs[:-1], tokenize=False) if len(msgs) > 1 else ""
            full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if full.startswith(conv):
                return conv, full[len(conv):]
        conv = "".join(f"{m.get('role', 'user')}: {m.get('content', '')}\n" for m in msgs[:-1])
        last = msgs[-1] if msgs else {}
        return conv, f"{last.get('role', 'user')}: {last.get('content', '')}\nassistant:"


def make_handler(app):
    e = app.e

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _json(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _stream(self, chunks):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for c in chunks:
                self.wfile.write((json.dumps(c) + "\n").encode())
                self.wfile.flush()

        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            if self.path.startswith("/api/version"):
                return self._json({"version": "0.0.0-loft"})
            if self.path.startswith("/api/tags") or self.path.startswith("/api/ps"):
                return self._json({"models": [{"name": e.name, "model": e.name, "modified_at": _now(), "size": 0,
                                               "digest": "loft", "details": {"format": "loft"}}]})
            if self.path.startswith("/loft/stats"):
                return self._json({"requests": app.stats, "chats": len(e.sessions),
                                   "resident_bytes": {sid: e.resident_bytes(s) for sid, s in e.sessions.items()}})
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            p = self.path
            if p.startswith("/loft/drop"):
                with LOCK:
                    for sid in list(e.sessions):
                        e.drop(sid)
                return self._json({"dropped": True})
            if p.startswith("/api/show"):
                return self._json({"modelfile": f"# {e.name}: tiered chat memory (Loft)", "template": "{{ .Prompt }}",
                                   "capabilities": ["completion"], "details": {"format": "loft"}})
            if not (p.startswith("/api/generate") or p.startswith("/api/chat")):
                return self._json({"error": "not found"}, 404)
            opts = dict(body.get("options") or {})
            stream = body.get("stream", True)
            t0 = time.perf_counter_ns()
            with LOCK:
                if p.startswith("/api/chat"):
                    msgs = body.get("messages") or []
                    conv, q = app.chat_split(msgs)
                    # the previous user message helps vague follow-ups find what they refer to
                    prev = next((m.get("content", "") for m in reversed(msgs[:-1]) if m.get("role") == "user"), "")
                    text, info = app.generate(q, opts, conversation=conv, context=prev)
                else:
                    text, info = app.generate(body.get("prompt", ""), opts)
            base = {"model": e.name, "created_at": _now()}
            final = dict(base, done=True, done_reason="stop", total_duration=time.perf_counter_ns() - t0, loft=info)
            if p.startswith("/api/chat"):
                msg = {"role": "assistant", "content": text}
                if stream:
                    return self._stream([dict(base, message=msg, done=False),
                                         dict(final, message={"role": "assistant", "content": ""})])
                return self._json(dict(final, message=msg))
            if stream:
                return self._stream([dict(base, response=text, done=False), dict(final, response="")])
            return self._json(dict(final, response=text))

    return H


def serve(engine, host="127.0.0.1", port=11435):
    app = App(engine)
    print(f"Loft ({engine.name}) listening on http://{host}:{port}  (Ollama-compatible API)", flush=True)
    ThreadingHTTPServer((host, port), make_handler(app)).serve_forever()
