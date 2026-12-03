"""Native mode: Loft runs the model itself (any Hugging Face causal LM with standard attention;
CUDA, Apple Silicon (MPS) or CPU).

Per chat:
  ingest  : read the chat once, stream its FULL KV cache to the SSD, keep only the first few
            "sink" tokens and the most recent tokens of KV in RAM, drop the rest.
  answer  : 1. cheap pass   - the question against sink + recent KV only
            2. checker      - is that enough? (match with the index + the model's uncertainty)
            3. retrieval    - if not: re-read the best-matching chunks (by text) + recent + question
            4. full reload  - optional (reload_tau): if the retrieval answer is unsure, load the whole
                              stored KV back from the SSD (exact: identical to never having dropped it)
"""
import gc
import math
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from .checker import Checker, features
from .index import ChatIndex
from .loops import stop_loop
from .scheduler import SSDScheduler
from .store import KVStore


def _layers(cache):
    if hasattr(cache, "layers"):
        return [(L.keys, L.values) for L in cache.layers]
    if hasattr(cache, "key_cache"):
        return list(zip(cache.key_cache, cache.value_cache))
    return [(k, v) for k, v in cache]


def default_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Session:
    def __init__(self, chat_id, ids):
        self.chat_id, self.ids = chat_id, list(ids)
        self.index = self.sink = self.recent = None
        self.recent_start = 0
        self.text = ""

    @property
    def n(self):
        return len(self.ids)


class NativeLoft:
    def __init__(self, model, store_root="~/.loft/kv", device=None, dtype=None, sink=4, recent=28, budget=256,
                 chunk=32, prefill_window=512, neighbours=True, reload_tau=None, checker=None, keep_kv_on_ssd=True,
                 always_fetch=False, repeat_penalty=None, embed=None, embed_url="http://127.0.0.1:11434", context_tokens=0, context_weight=0.5):
        self.dev = device or default_device()
        dtype = dtype or (torch.bfloat16 if self.dev in ("cuda", "mps") else torch.float32)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.dev).eval()
        self.name = "loft-" + model.rstrip("/").split("/")[-1].lower()
        mc = self.model.config
        mc = getattr(mc, "text_config", mc)
        self.L, self.H = mc.num_hidden_layers, mc.num_key_value_heads
        self.hd = getattr(mc, "head_dim", None) or mc.hidden_size // mc.num_attention_heads
        self.dtype = dtype
        self.vocab = mc.vocab_size
        self.sink_n, self.recent_n, self.budget, self.window = sink, recent, budget, prefill_window
        self.neighbours, self.reload_tau, self.keep_kv = neighbours, reload_tau, keep_kv_on_ssd
        self.store = KVStore(os.path.expanduser(store_root), self.L, self.H, self.hd,
                             torch.tensor([], dtype=dtype).element_size(), chunk)
        self.sched = SSDScheduler(workers=4)
        self.checker = checker or Checker.load()
        self.always_fetch, self.repeat_penalty = always_fetch, repeat_penalty
        self.context_tokens, self.context_weight = context_tokens, context_weight
        self.embedder = None
        if embed:
            from .index import Embedder
            self.embedder = Embedder(embed, embed_url)
        self.sessions = {}
        self.weight_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids):
        return self.tok.decode(list(ids))

    def _free(self):
        gc.collect()
        if self.dev == "mps":
            torch.mps.empty_cache()
        elif self.dev == "cuda":
            torch.cuda.empty_cache()

    def kv_bytes(self, n):
        return n * self.store.bytes_per_token

    def resident_bytes(self, s):
        return {"window_kv": self.kv_bytes(self.sink_n + s.n - s.recent_start), "index": s.index.bytes_in_ram(),
                "full_kv_if_kept_in_ram": self.kv_bytes(s.n)}

    # ------------------------------------------------------------------ ingest
    @torch.no_grad()
    def ingest(self, chat_id, ids, text=""):
        t0 = time.perf_counter()
        s = Session(chat_id, ids)
        s.text = text
        self.store.delete(chat_id)
        cache = DynamicCache()
        for a in range(0, len(ids), self.window):
            b = min(len(ids), a + self.window)
            self.model(input_ids=torch.tensor([ids[a:b]], device=self.dev), past_key_values=cache, use_cache=True,
                       logits_to_keep=1)
            if self.keep_kv:
                self.store.write(chat_id, [(k[:, :, a:b], v[:, :, a:b]) for k, v in _layers(cache)], start_token=a)
        s.index = ChatIndex(ids, self.store.chunk, self.tok.decode, self.embedder)
        kv = _layers(cache)
        tail = max(0, len(ids) - self.recent_n)
        tail -= tail % self.store.chunk
        tail = max(tail, min(self.sink_n, len(ids)))
        s.recent_start = tail
        # stage the small resident pieces on the CPU while the big prefill buffers are released;
        # otherwise (on Apple GPUs) they pin the whole prefill heap and the process never shrinks
        sink = [(k[:, :, :self.sink_n].cpu(), v[:, :, :self.sink_n].cpu()) for k, v in kv]
        recent = [(k[:, :, tail:].cpu(), v[:, :, tail:].cpu()) for k, v in kv]
        del cache, kv
        self._free()
        s.sink = [(k.to(self.dev), v.to(self.dev)) for k, v in sink]
        s.recent = [(k.to(self.dev), v.to(self.dev)) for k, v in recent]
        self.sessions[chat_id] = s
        return s, {"ingest_s": time.perf_counter() - t0, "tokens": len(ids)}

    def drop(self, chat_id):
        self.sessions.pop(chat_id, None)
        self.store.delete(chat_id)
        self._free()

    # ------------------------------------------------------------------ helpers
    def _window_cache(self, s):
        cache = DynamicCache()
        for l in range(self.L):
            cache.update(torch.cat([s.sink[l][0], s.recent[l][0]], 2), torch.cat([s.sink[l][1], s.recent[l][1]], 2), l)
        return cache, self.sink_n + s.n - s.recent_start

    def _fwd(self, ids, cache, pos0, cpos0):
        return self.model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache, use_cache=True,
                          position_ids=torch.arange(pos0, pos0 + len(ids), device=self.dev)[None],
                          cache_position=torch.arange(cpos0, cpos0 + len(ids), device=self.dev))

    def _generate(self, out, pos0, cpos0, max_new, stop, temperature=0.0):
        cache, gen, conf = out.past_key_values, [], 1.0
        lg = out.logits[0, -1].float()
        for i in range(max_new):
            if self.repeat_penalty and gen:  # same rule as llama.cpp / Ollama repeat_penalty over the last 256 tokens
                idx = torch.tensor(sorted(set(gen[-256:])), device=lg.device)
                v = lg[idx]
                lg[idx] = torch.where(v > 0, v / self.repeat_penalty, v * self.repeat_penalty)
            p = lg.softmax(-1)
            if temperature and temperature > 0:
                nxt = int(torch.multinomial((lg / temperature).softmax(-1), 1))
            else:
                nxt = int(lg.argmax())
            gen.append(nxt)
            text = self.tok.decode(gen, skip_special_tokens=True)
            if (stop and any(x in text for x in stop)) or nxt == self.tok.eos_token_id:
                break
            if i % 8 == 7 and stop_loop(text) is not None:
                break
            conf = min(conf, float(p[nxt]))
            o = self._fwd([nxt], cache, pos0 + i, cpos0 + i)
            cache, lg = o.past_key_values, o.logits[0, -1].float()
        text = self.tok.decode(gen, skip_special_tokens=True)
        for x in stop or []:
            text = text.split(x)[0]
        return stop_loop(text) or text, conf

    # ------------------------------------------------------------------ answer
    @torch.no_grad()
    def query(self, s, q_text, context=None):
        """The question, plus (lower weight) the end of the chat before it, so vague follow-ups still match."""
        if context is None:
            context = self.tok.decode(s.ids[-self.context_tokens:]) if self.context_tokens else ""
        return [(q_text, 1.0)] + ([(context, self.context_weight)] if context and context.strip() else [])

    def answer(self, chat_id, q_ids, max_new=64, stop=None, temperature=0.0, context=None):
        s = self.sessions[chat_id]
        t0 = time.perf_counter()
        exclude = set(range(s.recent_start // self.store.chunk, math.ceil(s.n / self.store.chunk)))
        cache, m = self._window_cache(s)
        cheap = self._fwd(q_ids, cache, s.n, m)
        probs = cheap.logits[0, -1].float().softmax(-1)
        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum())
        f = features(s.index, q_ids, probs.topk(64).values.tolist(), self.vocab, exclude, entropy=ent)
        fetch = self.always_fetch or self.checker.fetch(f)
        info = {"mode": "fetch" if fetch else "cheap", "p_fetch": self.checker.p_fetch(f), "chunks": 0}
        if not fetch:
            text, conf = self._generate(cheap, s.n + len(q_ids), m + len(q_ids), max_new, stop, temperature)
        else:
            del cheap, cache
            q_text = self.tok.decode(q_ids)
            pick = s.index.pick(self.query(s, q_text, context), exclude, self.budget, self.neighbours)
            ids = s.index.ids
            body = []
            for c in pick:
                body += ids[max(c * self.store.chunk, self.sink_n):min((c + 1) * self.store.chunk, s.recent_start)].tolist()
            prompt = ids[:self.sink_n].tolist() + body + ids[s.recent_start:].tolist() + list(q_ids)
            out = self.model(input_ids=torch.tensor([prompt], device=self.dev), use_cache=True)
            text, conf = self._generate(out, len(prompt), len(prompt), max_new, stop, temperature)
            info.update(stage="retrieval", chunks=len(pick), prompt_tokens=len(prompt), conf=conf)
            del out
            if self.keep_kv and self.reload_tau is not None and conf < self.reload_tau:
                self._free()
                kv = self.store.read_all(chat_id, s.n, self.dtype, self.dev, self.sched)
                full = DynamicCache()
                for l in range(self.L):
                    full.update(kv[l][0], kv[l][1], l)
                del kv
                out = self._fwd(q_ids, full, s.n, s.n)
                text, conf = self._generate(out, s.n + len(q_ids), s.n + len(q_ids), max_new, stop, temperature)
                info.update(stage="full_reload", conf=conf)
                del out, full
        info["latency_s"] = time.perf_counter() - t0
        self._free()
        return text.strip(), info

    # ------------------------------------------------------------------ multi-turn
    @torch.no_grad()
    def append(self, chat_id, new_ids, text=""):
        """Add new turns without loading the whole chat: the new tokens attend to sink + recent,
        their KV goes to the SSD and the recent window slides forward."""
        s = self.sessions[chat_id]
        if not new_ids:
            return s
        cache, m = self._window_cache(s)
        self._fwd(list(new_ids), cache, s.n, m)
        kv = _layers(cache)
        tail = [(torch.cat([r[0], k[:, :, m:]], 2), torch.cat([r[1], v[:, :, m:]], 2)) for r, (k, v) in zip(s.recent, kv)]
        if self.keep_kv:
            self.store.write(chat_id, tail, start_token=s.recent_start)
        s.ids += list(new_ids)
        s.text += text
        s.index.extend(new_ids)
        keep = max(s.recent_start, s.n - self.recent_n)
        keep -= keep % self.store.chunk
        off = keep - s.recent_start
        s.recent = [(k[:, :, off:].clone(), v[:, :, off:].clone()) for k, v in tail]
        s.recent_start = keep
        del cache, kv, tail
        self._free()
        return s
