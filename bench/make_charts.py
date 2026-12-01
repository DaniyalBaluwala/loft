"""Charts + numbers for the README, from bench/results/*.json.   python bench/make_charts.py

Fairness: every model is compared on the SAME questions. Short chats: the questions all compared
models answered (the first 20 sealed questions per task). Long chats: the chats every model finished
(Loft + Colibri was stopped before the 6th, 30k-token chat, so long-chat comparisons use 5 chats).
"""
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES, OUT = os.path.join(HERE, "results"), os.path.join(os.path.dirname(HERE), "docs")
GB = 2 ** 30
M = [("stock", "Stock Ollama", "#257de0"), ("loft_ollama", "Loft on Ollama", "#00b894"),
     ("loft_native", "Loft native", "#6a4ce2"), ("colibri_tiered", "Loft + Colibri", "#f47230")]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = (f"<style>text{{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif}}.tick{{font-size:11px;fill:{INK2}}}"
         f".val{{font-size:11px;font-weight:600;fill:{INK}}}.cat{{font-size:12px;fill:{INK}}}.ttl{{font-size:14px;font-weight:650;fill:{INK}}}"
         f".sub{{font-size:11px;fill:{INK2}}}</style>")


def load(k):
    p = os.path.join(RES, f"{k}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    idle = os.path.join(RES, f"{k}_idle.json")
    if os.path.exists(idle):  # settled idle measured separately (the in-run sample can catch the load transient)
        d["idle_memory"] = json.load(open(idle))
    return d


D = {k: load(k) for k, _, _ in M}
MS = [m for m in M if D[m[0]]]
SHORT_IDS = set.intersection(*[{r["id"] for r in D[k]["short"]["rows"]} for k, _, _ in MS if D[k].get("short")])
LONG_IDS = set.intersection(*[{c["id"] for c in D[k]["long"]} for k, _, _ in MS])


def acc(rows):
    return sum(r["em"] for r in rows) / len(rows) if rows else None


def short_acc(k, all_=False):
    return acc([r for r in D[k]["short"]["rows"] if all_ or r["id"] in SHORT_IDS])


def long_acc(k, all_=False):
    return acc([q for c in D[k]["long"] if all_ or c["id"] in LONG_IDS for q in c["questions"]])


def by_size(k, f):
    out = []
    for lo, hi in ((0, 10000), (10000, 22000), (22000, 40000)):
        cs = [c for c in D[k]["long"] if lo <= c["n_tokens"] < hi and c["id"] in LONG_IDS]
        out.append(sum(f(c) for c in cs) / len(cs) if cs else None)
    return out


def extra_ram(k):
    idle = D[k]["idle_memory"]["footprint_bytes"]
    return by_size(k, lambda c: (c["memory"]["footprint_bytes"] - idle) / GB)


def secs(k):
    return by_size(k, lambda c: st.median(q.get("latency_model_s", q["latency_s"]) for q in c["questions"]))


def svg(W, H, body, title, sub):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{STYLE}'
            f'<rect width="{W}" height="{H}" fill="#fff" rx="8"/>'
            f'<text x="20" y="26" class="ttl">{title}</text><text x="20" y="44" class="sub">{sub}</text>{body}</svg>')


def legend(models, x, y):
    o, cx = [], x
    for _, n, c in models:
        o.append(f'<rect x="{cx}" y="{y-9}" width="10" height="10" rx="2" fill="{c}"/><text x="{cx+15}" y="{y}" class="cat">{n}</text>')
        cx += 22 + 7.2 * len(n)
    return "".join(o)


def rbar(x, y0, y1, w, color):
    h = y0 - y1
    if h <= 0:
        return ""
    r = min(4, h)
    return f'<path d="M{x},{y0} V{y1+r} Q{x},{y1} {x+r},{y1} H{x+w-r} Q{x+w},{y1} {x+w},{y1+r} V{y0} Z" fill="{color}"/>'


def chart_accuracy():
    W, H, l, r, t, b = 720, 330, 50, 20, 80, 40
    pw, ph = W - l - r, H - t - b
    Y = lambda v: t + ph * (1 - v)
    groups = [(f"Short chats ({len(SHORT_IDS)} questions)", {k: short_acc(k) for k, _, _ in MS}),
              (f"Long chats, 7k–30k tokens ({sum(len(c['questions']) for c in D['stock']['long'] if c['id'] in LONG_IDS)} questions)",
               {k: long_acc(k) for k, _, _ in MS})]
    o = [legend(MS, l, 66)]
    for v in (0, .25, .5, .75, 1):
        o.append(f'<line x1="{l}" x2="{W-r}" y1="{Y(v)}" y2="{Y(v)}" stroke="{GRID if v else AXIS}"/>'
                 f'<text x="{l-6}" y="{Y(v)+4}" text-anchor="end" class="tick">{v:.0%}</text>')
    gw, bw = pw / 2, 52
    for gi, (name, vals) in enumerate(groups):
        cx = l + gw * (gi + .5)
        ks = [m for m in MS if vals.get(m[0]) is not None]
        for j, (k, _, c) in enumerate(ks):
            x = cx + (j - (len(ks) - 1) / 2) * (bw + 4) - bw / 2
            o.append(rbar(x, Y(0), Y(vals[k]), bw, c))
            o.append(f'<text x="{x+bw/2}" y="{Y(vals[k])-6}" text-anchor="middle" class="val">{vals[k]:.0%}</text>')
        o.append(f'<text x="{cx}" y="{H-14}" text-anchor="middle" class="cat">{name}</text>')
    return svg(W, H, "".join(o), "Right answers", "Same model (Qwen3-1.7B, unquantized), same sealed questions for every system")


def chart_lines(fn, ymax, yfmt, title, sub, models, label_min=None, note=None, end_values=False):
    W, H, l, r, t, b = 760, 320, 56, 190, 80, 44
    pw, ph = W - l - r, H - t - b
    xs = [7, 16, 30]
    X = lambda n: l + pw * (n - 5) / (31 - 5)
    Y = lambda v: t + ph * (1 - v / ymax)
    o = [legend(models, l, 66)]
    for i in range(5):
        v = ymax * i / 4
        o.append(f'<line x1="{l}" x2="{W-r}" y1="{Y(v)}" y2="{Y(v)}" stroke="{GRID if i else AXIS}"/>'
                 f'<text x="{l-6}" y="{Y(v)+4}" text-anchor="end" class="tick">{yfmt(v)}</text>')
    for n in xs:
        o.append(f'<text x="{X(n)}" y="{H-24}" text-anchor="middle" class="tick">~{n},000 tokens</text>')
    o.append(f'<text x="{l + pw / 2}" y="{H-8}" text-anchor="middle" class="tick">length of the chat</text>')
    used, ends = {}, []
    series = [(n, c, [(X(x), Y(min(max(v, 0), ymax)), v) for x, v in zip(xs, fn(k)) if v is not None]) for k, n, c in models]
    for n, c, pts in series:
        o.append(f'<polyline points="{" ".join(f"{a:.1f},{b_:.1f}" for a, b_, _ in pts)}" fill="none" stroke="{c}" stroke-width="2"/>')
    for n, c, pts in sorted(series, key=lambda s: min(p[1] for p in s[2])):
        for a, b_, v in pts:
            o.append(f'<circle cx="{a}" cy="{b_}" r="4" fill="{c}" stroke="#fff" stroke-width="2"/>')
            if (label_min is not None and v < label_min) or end_values:
                continue
            ly = b_ - 9
            while any(abs(ly - y0) < 13 for y0 in used.get(round(a), [])):
                ly -= 13
            used.setdefault(round(a), []).append(ly)
            o.append(f'<text x="{a}" y="{ly}" text-anchor="middle" class="val">{yfmt(v)}</text>')
        ends.append([pts[-1][1], f"{n}: +{yfmt(pts[-1][2])}" if end_values else n])
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 14)
    over = ends[-1][0] - (Y(0) - 4) if ends else 0  # keep the lowest label above the axis text
    if over > 0:
        for i in range(len(ends) - 1, -1, -1):
            lim = (Y(0) - 4) if i == len(ends) - 1 else ends[i + 1][0] - 14
            ends[i][0] = min(ends[i][0], lim)
    for yv, n in ends:
        o.append(f'<text x="{X(30)+12}" y="{yv+4}" class="cat">{n}</text>')
    if note:
        o.append(f'<text x="{(X(7) + X(16)) / 2}" y="{Y(0) - 10}" text-anchor="middle" class="val">{note}</text>')
    return svg(W, H, "".join(o), title, sub)


def chart_scaling():
    """Calculated, not measured: KV cache size = 2 x layers x kv_heads x head_dim x 2 bytes per token."""
    W, H, l, r, t, b = 720, 320, 56, 150, 80, 44
    pw, ph = W - l - r, H - t - b
    per_tok = 2 * 32 * 8 * 128 * 2  # Llama-3.1-8B, 16-bit KV
    xmax, ymax = 131072, 18
    X = lambda n: l + pw * n / xmax
    Y = lambda v: t + ph * (1 - v / ymax)
    o = [legend([M[0], M[1]], l, 66)]
    for v in range(0, ymax + 1, 6):
        o.append(f'<line x1="{l}" x2="{W-r}" y1="{Y(v)}" y2="{Y(v)}" stroke="{GRID if v else AXIS}"/>'
                 f'<text x="{l-6}" y="{Y(v)+4}" text-anchor="end" class="tick">{v} GB</text>')
    for n in (0, 32768, 65536, 98304, 131072):
        o.append(f'<text x="{X(n)}" y="{H-24}" text-anchor="middle" class="tick">{n // 1024}k</text>')
    o.append(f'<text x="{l + pw / 2}" y="{H-8}" text-anchor="middle" class="tick">length of the chat (tokens)</text>')
    stock = [(n, n * per_tok / GB) for n in range(0, xmax + 1, 4096)]
    loft = 4096 * per_tok / GB
    o.append(f'<polyline points="{" ".join(f"{X(n):.1f},{Y(v):.1f}" for n, v in stock)}" fill="none" stroke="{M[0][2]}" stroke-width="2"/>')
    o.append(f'<line x1="{X(0)}" x2="{X(xmax)}" y1="{Y(loft)}" y2="{Y(loft)}" stroke="{M[1][2]}" stroke-width="2"/>')
    for n in (32768, 65536, 131072):
        v = n * per_tok / GB
        o.append(f'<circle cx="{X(n)}" cy="{Y(v)}" r="4" fill="{M[0][2]}" stroke="#fff" stroke-width="2"/>'
                 f'<text x="{X(n) - (0 if n < xmax else 0)}" y="{Y(v) - 9}" text-anchor="{"middle" if n < xmax else "end"}" class="val">{v:.0f} GB</text>')
    o.append(f'<text x="{X(xmax)+10}" y="{Y(16)+4}" class="cat">Stock</text>'
             f'<text x="{X(xmax)+10}" y="{Y(loft)+4}" class="cat">Loft: {loft:.1f} GB</text>')
    return svg(W, H, "".join(o), "Chat memory as chats grow: 8B model (calculated)",
               "Llama-3.1-8B, 16-bit KV cache. Stock keeps it all in RAM; Loft keeps a fixed 4,096-token working context")


def main():
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "accuracy.svg"), "w").write(chart_accuracy())
    ymax = max(4.0, max(v for k, _, _ in MS for v in extra_ram(k) if v is not None) * 1.15)
    open(os.path.join(OUT, "ram.svg"), "w").write(chart_lines(
        extra_ram, ymax, lambda v: f"{v:.1f} GB", "Extra RAM the chat needs (measured)",
        "Process memory while answering, minus the same process with no chat (macOS phys_footprint)", MS, end_values=True))
    fast = [m for m in MS if m[0] != "colibri_tiered"]
    open(os.path.join(OUT, "speed.svg"), "w").write(chart_lines(
        secs, max(160, max(v for k, _, _ in fast for v in secs(k) if v) * 1.1), lambda v: f"{v:.0f} s",
        "Seconds per question (measured, median)", "Stock re-reads the whole chat when its prompt cache misses; Loft reads ~330 tokens",
        fast, label_min=10, note="all ~1–2 s here"))
    open(os.path.join(OUT, "scaling.svg"), "w").write(chart_scaling())
    summary = {}
    for k, n, _ in MS:
        big = max((c for c in D[k]["long"] if c["id"] in LONG_IDS), key=lambda c: c["n_tokens"])
        summary[k] = {"name": n, "short_common": short_acc(k), "long_common": long_acc(k),
                      "short_all": short_acc(k, True), "n_short_all": len(D[k]["short"]["rows"]),
                      "long_all": long_acc(k, True), "n_long_chats": len(D[k]["long"]),
                      "extra_ram_gb": extra_ram(k), "secs": secs(k),
                      "footprint_longest_gb": big["memory"]["footprint_bytes"] / GB,
                      "peak_gb": big["memory"]["footprint_peak_bytes"] / GB,
                      "idle_gb": D[k]["idle_memory"]["footprint_bytes"] / GB}
    summary["_sets"] = {"short_common": len(SHORT_IDS), "long_common_chats": sorted(LONG_IDS)}
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
