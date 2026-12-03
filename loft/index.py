"""The part of a chat that stays in RAM: its token ids and a tiny per-chunk index.

A chat is cut into fixed-size chunks (default 32 tokens). For every chunk we keep the set of
token ids and the set of word stems it contains (decoded with a few tokens of overlap on each side, so a
word cut by a chunk boundary still matches). A question is matched against the chunks with
IDF-weighted overlap. Optionally (--embed) each chunk also gets a small embedding vector from a local
embedding model, so questions that use different words than the chat ("my teeth" vs "dentist")
still find it; the two rankings are fused.
"""
import json
import math
import re
import urllib.request
from collections import Counter

import numpy as np

WORD = re.compile(r"[a-z0-9_]+")
ROLE = re.compile(r"(?im)^\s*(user|assistant|system|human|ai)\s*:\s*")
_SUFFIX = (("sses", "ss"), ("ies", "y"), ("ing", ""), ("ed", ""), ("ly", ""), ("s", ""))


def stem(w):
    """Drop one common suffix (parked/parking -> park, passwords -> password, replies -> reply).
    No truncation: names and identifiers that share a prefix must stay distinct."""
    if w.isdigit() or len(w) <= 3:
        return w
    for suf, rep in _SUFFIX:
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            w = w[:len(w) - len(suf)] + rep
            break
    return w


STOP = set("""a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have having he her here
hers herself him himself his how i if in into is it its itself just let me more most my myself no nor not now of off on
once only or other our ours out over own same she should so some such than that the their theirs them then there these
they this those through to too under until up very was we were what when where which while who whom why will with would
you your yours yourself again also okay ok sure yes yeah thanks thank please hi hello user assistant remind tell know
think say said get got one""".split())


def words(text):
    return {stem(w) for w in WORD.findall(text.lower())}


def content_words(text):
    """words() without function words: used for the extra context, where "her"/"sure"/"thanks" would only add noise."""
    return {stem(w) for w in WORD.findall(text.lower()) if (len(w) > 1 or w.isdigit()) and w not in STOP}


class PieceTokenizer:
    """Fallback tokenizer when no model tokenizer is available (proxy mode without --tokenizer):
    words, numbers, punctuation and whitespace runs, losslessly re-joinable."""

    PIECE = re.compile(r"\s*[A-Za-z_]+|\s*\d|\s*[^\sA-Za-z_\d]|\s+")
    eos_token_id = None

    def __init__(self):
        self.vocab, self.inv = {}, []

    def encode(self, text):
        out = []
        for p in self.PIECE.findall(text):
            if p not in self.vocab:
                self.vocab[p] = len(self.inv)
                self.inv.append(p)
            out.append(self.vocab[p])
        return out

    def decode(self, ids, **_):
        return "".join(self.inv[i] for i in ids)


class Embedder:
    """Chunk/query vectors from a local Ollama embedding model (e.g. nomic-embed-text). Nothing leaves the machine."""

    def __init__(self, model, url="http://127.0.0.1:11434"):
        self.model, self.url = model, url.rstrip("/")
        m = model.lower()
        self.qp, self.dp = (("search_query: ", "search_document: ") if "nomic" in m else
                            ("Represent this sentence for searching relevant passages: ", "") if "mxbai" in m else ("", ""))

    def _embed(self, texts):
        out = []
        for i in range(0, len(texts), 64):
            body = {"model": self.model, "input": texts[i:i + 64], "keep_alive": "30m", "truncate": True}
            req = urllib.request.Request(self.url + "/api/embed", json.dumps(body).encode(), {"Content-Type": "application/json"})
            out += json.load(urllib.request.urlopen(req, timeout=600))["embeddings"]
        v = np.asarray(out, dtype=np.float32)
        return (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)).astype(np.float16)

    def docs(self, texts):
        return self._embed([self.dp + t for t in texts])

    def query(self, text):
        return self._embed([self.qp + text])[0].astype(np.float32)


class ChatIndex:
    OVERLAP = 8
    RRF_K = 60
    NEIGHBOURS = (0, 1)  # the match and the chunk after it (which usually holds the answer)

    def __init__(self, token_ids, chunk, decode, embedder=None):
        self.chunk, self.decode, self.embedder = chunk, decode, embedder
        self.ids = np.zeros(0, dtype=np.int64)
        self.n_tokens = self.n_chunks = 0
        self.sets, self.wsets, self.df, self.wdf = [], [], Counter(), Counter()
        self.emb = None
        self.extend(token_ids)

    def extend(self, new_ids):
        """Add tokens at the end. Only the last chunks are recomputed, so a 128k chat
        doesn't rebuild its whole index every turn."""
        new_ids = list(new_ids)
        if not new_ids and self.n_tokens:
            return
        first = max(0, self.n_tokens // self.chunk - 1)  # the chunk before also overlaps into the new tokens
        self.ids = np.concatenate([self.ids, np.asarray(new_ids, dtype=np.int64)])
        self.n_tokens = len(self.ids)
        self.n_chunks = math.ceil(self.n_tokens / self.chunk)
        for c in range(first, len(self.sets)):
            self.df.subtract(self.sets[c])
            self.wdf.subtract(self.wsets[c])
        del self.sets[first:], self.wsets[first:]
        o, texts = self.OVERLAP, []
        for c in range(first, self.n_chunks):
            s = set(self.ids[c * self.chunk:(c + 1) * self.chunk].tolist())
            t = self.decode(self.ids[max(0, c * self.chunk - o):(c + 1) * self.chunk + o].tolist())
            w = words(t)
            self.sets.append(s)
            self.wsets.append(w)
            self.df.update(s)
            self.wdf.update(w)
            texts.append(t)
        self.df += Counter()  # drop zero counts
        self.wdf += Counter()
        if self.embedder is not None and texts:
            v = self.embedder.docs(texts)
            self.emb = v if self.emb is None else np.concatenate([self.emb[:first], v])

    def bytes_in_ram(self):
        return int(self.ids.nbytes + sum(len(s) for s in self.sets) * 8
                   + sum(sum(len(w) + 49 for w in s) for s in self.wsets)
                   + (self.emb.nbytes if self.emb is not None else 0))

    CONTEXT_WORDS = 4
    DENSE_CONTEXT = 0.0  # weight of the previous turn's own vector in the fusion (0 = keywords only)

    def _weights(self, query, exclude=()):
        """query: text, or [(text, weight), ...]: the question (weight 1) plus e.g. the previous turn at a
        lower weight. From the extra texts only the few most distinctive words count, so a long previous
        turn can't drown out the question."""
        qs = [(query, 1.0)] if isinstance(query, str) else query
        wt, inside = {}, None
        for text, w in qs:
            ws = [x for x in (words(text) if w >= 1.0 else content_words(text)) if x in self.wdf]
            if w < 1.0:  # only words that also occur outside the excluded (recent) part can find anything
                if inside is None:
                    inside = Counter(x for c in exclude if c < len(self.wsets) for x in self.wsets[c])
                ws = sorted((x for x in ws if self.wdf[x] > inside[x]), key=lambda x: self.wdf[x] - inside[x])
                ws = ws[:self.CONTEXT_WORDS]
            for x in ws:
                wt[x] = max(wt.get(x, 0.0), w)
        return wt

    def score_words(self, query, exclude=()):
        n = self.n_chunks
        idf = {x: w * math.log((n + 1) / (self.wdf[x] + 0.5)) for x, w in self._weights(query, exclude).items()}
        q = set(idf)
        return [(-1.0 if c in exclude else sum(idf[x] for x in q & s)) for c, s in enumerate(self.wsets)]

    def score(self, query_ids, exclude=()):
        q, n = set(query_ids), len(self.sets)
        return [(-1.0 if c in exclude else sum(math.log((n + 1) / (self.df[t] + 0.5)) for t in q & s))
                for c, s in enumerate(self.sets)]

    def query_idf_total(self, query_ids):
        n = len(self.sets)
        return sum(math.log((n + 1) / (self.df[t] + 0.5)) for t in set(query_ids) if t in self.df) or 1e-6

    def rank(self, query, exclude=()):
        """Chunks best first: keyword ranking alone, or fused with the embedding ranking (reciprocal rank fusion)."""
        sc = self.score_words(query, exclude)
        kw = [c for c in sorted(range(len(sc)), key=lambda c: -sc[c]) if sc[c] > 0]
        if self.emb is None:
            return kw
        qs = [(query, 1.0)] if isinstance(query, str) else query
        fused = Counter()
        n = self.n_chunks  # a keyword hit counts by how much of the question it matched (weak partial matches count little)
        qtot = sum(w * math.log((n + 1) / (self.wdf[x] + 0.5)) for x, w in self._weights(query, exclude).items()) or 1e-6
        for r, c in enumerate(kw[:200]):
            fused[c] += min(1.0, sc[c] / qtot) / (self.RRF_K + r)
        emb = self.emb.astype(np.float32)
        for text, w in qs:  # each text gets its own vector: a long previous turn must not blur the question
            w *= self.DENSE_CONTEXT if w < 1.0 else 1.0
            if not text.strip() or not w:
                continue
            sim = emb @ self.embedder.query(ROLE.sub("", text).strip() or text)
            for c in exclude:
                if c < len(sim):
                    sim[c] = -9
            for r, c in enumerate(int(c) for c in np.argsort(-sim)[:200] if sim[c] > -9):
                fused[c] += w / (self.RRF_K + r)
        return [c for c, _ in fused.most_common()]

    def pick(self, query, exclude, budget_tokens, neighbours=True):
        """Best-matching chunks plus their neighbours (the chunk after usually holds the answer, the one
        before the start of the sentence), up to budget_tokens, in chat order."""
        n = max(1, budget_tokens // self.chunk)
        pick = []
        for c in self.rank(query, exclude):
            for cc in ([c + d for d in self.NEIGHBOURS] if neighbours else [c]):
                if len(pick) < n and cc not in pick and cc not in exclude and 0 <= cc < self.n_chunks:
                    pick.append(cc)
            if len(pick) >= n:
                break
        return sorted(pick)
