"""The checker: decides per question whether the small in-RAM window is enough, or whether to bring
back parts of the chat from the SSD.

A tiny logistic regression (supervised, not RL) over signals available BEFORE any SSD read:
how strongly the question matches some stored chunk, how much of its vocabulary occurs in the
chat, how uncertain the model is about its next token with only the small window, and chat length.
"""
import json
import math
import os

import numpy as np

FEATURES = ("match_best", "match_cov", "entropy", "max_prob", "log_len")
DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checker_default.json")


def features(index, q_ids, top_probs, vocab_size=150000, exclude=(), entropy=None):
    """top_probs: probabilities of the most likely next tokens with only the small window in context
    (full distribution in native mode, top-k logprobs from a server in proxy mode; the missing tail
    is spread uniformly over the vocabulary)."""
    sc = index.score(q_ids, exclude)
    tot = index.query_idf_total(q_ids)
    ps = sorted((p for p in top_probs if p > 0), reverse=True)
    ent = -sum(p * math.log(p) for p in ps)
    tail = max(0.0, 1 - sum(ps))
    if tail > 1e-9:
        ent += -tail * math.log(tail / max(1, vocab_size - len(ps)))
    if entropy is not None:  # exact entropy of the full distribution (native mode)
        ent = entropy
    cov = sum(math.log((index.n_chunks + 1) / (index.df[t] + 0.5)) for t in set(q_ids) if t in index.df)
    return {"match_best": max(sc) / tot if sc else 0.0, "match_cov": cov / tot if tot else 0.0,
            "entropy": ent, "max_prob": ps[0] if ps else 0.0, "log_len": math.log(index.n_tokens + 1)}


class Checker:
    def __init__(self, w=None, b=0.0, mu=None, sd=None, threshold=0.5):
        k = len(FEATURES)
        self.w = np.zeros(k) if w is None else np.asarray(w, float)
        self.b, self.threshold = float(b), float(threshold)
        self.mu = np.zeros(k) if mu is None else np.asarray(mu, float)
        self.sd = np.ones(k) if sd is None else np.asarray(sd, float)

    def p_fetch(self, f):
        x = (np.array([f[k] for k in FEATURES]) - self.mu) / self.sd
        return float(1 / (1 + np.exp(-(x @ self.w + self.b))))

    def fetch(self, f):
        return self.p_fetch(f) >= self.threshold

    def fit(self, feats, labels, l2=1e-2, steps=3000, lr=0.1):
        X = np.array([[f[k] for k in FEATURES] for f in feats])
        y = np.asarray(labels, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        w, b = np.zeros(X.shape[1]), 0.0
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(X @ w + b)))
            g = p - y
            w -= lr * (X.T @ g / len(y) + l2 * w)
            b -= lr * g.mean()
        self.w, self.b = w, b
        return self

    def save(self, path):
        json.dump({"features": FEATURES, "w": self.w.tolist(), "b": self.b, "mu": self.mu.tolist(),
                   "sd": self.sd.tolist(), "threshold": self.threshold}, open(path, "w"), indent=1)

    @classmethod
    def load(cls, path=DEFAULT):
        d = json.load(open(path))
        assert tuple(d["features"]) == FEATURES
        return cls(d["w"], d["b"], d["mu"], d["sd"], d["threshold"])
