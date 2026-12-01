"""The part of a chat that stays in RAM: its token ids and a tiny per-chunk index.

A chat is cut into fixed-size chunks (default 32 tokens). For every chunk we keep the set of
token ids and the set of words it contains (decoded with a few tokens of overlap on each side, so a
word cut by a chunk boundary still matches). A question is matched against the chunks with
IDF-weighted overlap. This is all that is needed to decide WHICH part of a long chat to bring back.
"""
import math
import re
from collections import Counter

import numpy as np

WORD = re.compile(r"[a-z0-9_]+")


def words(text):
    return set(WORD.findall(text.lower()))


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


class ChatIndex:
    OVERLAP = 8

    def __init__(self, token_ids, chunk, decode):
        self.chunk = chunk
        self.ids = np.asarray(token_ids, dtype=np.int64)
        self.n_tokens = len(self.ids)
        self.n_chunks = math.ceil(self.n_tokens / chunk)
        self.sets = [set(self.ids[c * chunk:(c + 1) * chunk].tolist()) for c in range(self.n_chunks)]
        self.df = Counter(t for s in self.sets for t in s)
        o = self.OVERLAP
        self.wsets = [words(decode(self.ids[max(0, c * chunk - o):(c + 1) * chunk + o].tolist()))
                      for c in range(self.n_chunks)]
        self.wdf = Counter(w for s in self.wsets for w in s)

    def bytes_in_ram(self):
        return int(self.ids.nbytes + sum(len(s) for s in self.sets) * 8
                   + sum(sum(len(w) + 49 for w in s) for s in self.wsets))

    def score_words(self, query_text, exclude=()):
        n = self.n_chunks
        q = {w for w in words(query_text) if w in self.wdf}
        idf = {w: math.log((n + 1) / (self.wdf[w] + 0.5)) for w in q}
        return [(-1.0 if c in exclude else sum(idf[w] for w in q & s)) for c, s in enumerate(self.wsets)]

    def score(self, query_ids, exclude=()):
        q, n = set(query_ids), len(self.sets)
        return [(-1.0 if c in exclude else sum(math.log((n + 1) / (self.df[t] + 0.5)) for t in q & s))
                for c, s in enumerate(self.sets)]

    def query_idf_total(self, query_ids):
        n = len(self.sets)
        return sum(math.log((n + 1) / (self.df[t] + 0.5)) for t in set(query_ids) if t in self.df) or 1e-6

    def pick(self, query_text, exclude, budget_tokens, neighbours=True):
        """Best-matching chunks (plus the chunk right after each, which usually holds the answer),
        up to budget_tokens, in chat order."""
        sc = self.score_words(query_text, exclude)
        order = [c for c in sorted(range(len(sc)), key=lambda c: -sc[c]) if sc[c] > 0]
        n = max(1, budget_tokens // self.chunk)
        pick = []
        for c in order:
            for cc in ([c, c + 1] if neighbours else [c]):
                if len(pick) < n and cc not in pick and cc not in exclude and cc < self.n_chunks:
                    pick.append(cc)
            if len(pick) >= n:
                break
        return sorted(pick)
