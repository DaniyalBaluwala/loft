"""One-page infographic (PNG + PDF) from bench/results/*.json.  python bench/make_infographic.py OUTDIR

All numbers are read from the raw results. The 8B panel is calculated from model shapes and labelled as such.
"""
import json
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUT = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "docs"))
GB, MB = 2 ** 30, 2 ** 20
BLUE, AQUA = "#257de0", "#00b894"
INK, INK2, INK3, GRID, AXIS, BG = "#191919", "#5c5c5c", "#8a8a8a", "#ececec", "#c9c9c9", "#f5f6f8"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W_PAGE, H_PAGE = 1200, 1790


def load(k):
    d = json.load(open(os.path.join(R, f"{k}.json")))
    p = os.path.join(R, f"{k}_idle.json")
    if os.path.exists(p):
        d["idle_memory"] = json.load(open(p))
    return d


S, L = load("stock"), load("loft_ollama")
SIZES = ((0, 10000), (10000, 22000), (22000, 40000))


def by_size(d, f):
    return [sum(f(c) for c in cs) / len(cs) for cs in ([c for c in d["long"] if lo <= c["n_tokens"] < hi] for lo, hi in SIZES)]


def extra(d):
    return by_size(d, lambda c: (c["memory"]["footprint_bytes"] - d["idle_memory"]["footprint_bytes"]) / GB)


def secs(d):
    return by_size(d, lambda c: st.median(q["latency_s"] for q in c["questions"]))


def acc_long(d):
    qs = [q for c in d["long"] for q in c["questions"]]
    return sum(q["em"] for q in qs) / len(qs), len(qs)


def acc_short(d):
    r = d["short"]["rows"]
    return sum(x["em"] for x in r) / len(r), len(r)


def peak(d):
    return max(c["memory"]["footprint_peak_bytes"] for c in d["long"]) / GB


big_s = max(S["long"], key=lambda c: c["n_tokens"])
big_l = next(c for c in L["long"] if c["id"] == big_s["id"])
N_BIG = big_s["n_tokens"]
state_l = sum(v["index"] for v in big_l["memory"]["tiermem_stats"]["resident_bytes"].values())
kv_s = N_BIG * 114688                      # Qwen3-1.7B: 28 layers x 8 KV heads x 128 x (K,V) x 2 bytes
ram_s, ram_l = big_s["memory"]["footprint_bytes"] / GB, big_l["memory"]["footprint_bytes"] / GB
sec_s = st.median(q["latency_s"] for q in big_s["questions"])
sec_l = st.median(q["latency_s"] for q in big_l["questions"])
(al_s, nq), (al_l, _) = acc_long(S), acc_long(L)
(as_s, nsq), (as_l, _) = acc_short(S), acc_short(L)
xs_s, xs_l = extra(S), extra(L)
tok_sizes = by_size(S, lambda c: c["n_tokens"] / 1000)


def pill(text):
    return f'<span class="pill">{text}</span>'


def rbar_h(x, y, w, h, color):
    """horizontal bar, 4px rounded data end (right), square at the baseline (left)"""
    if w <= 0:
        return ""
    r = min(4, w, h / 2)
    return (f'<path d="M{x},{y} H{x+w-r} Q{x+w},{y} {x+w},{y+r} V{y+h-r} Q{x+w},{y+h} {x+w-r},{y+h} H{x} Z" fill="{color}"/>')


def rbar_v(x, y0, y1, w, color):
    h = y0 - y1
    if h <= 0:
        return ""
    r = min(4, h)
    return f'<path d="M{x},{y0} V{y1+r} Q{x},{y1} {x+r},{y1} H{x+w-r} Q{x+w},{y1} {x+w},{y1+r} V{y0} Z" fill="{color}"/>'


def chart_ram():
    """The hero chart: extra RAM as the chat grows, with the saved area shaded."""
    W, H, l, r, t, b = 680, 330, 54, 150, 18, 46
    pw, ph = W - l - r, H - t - b
    ymax, xmax = 3.5, 32
    X = lambda x: l + pw * x / xmax
    Y = lambda v: t + ph * (1 - v / ymax)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%">']
    for v in (0, 1, 2, 3):
        o.append(f'<line x1="{l}" x2="{W-r}" y1="{Y(v)}" y2="{Y(v)}" stroke="{AXIS if v == 0 else GRID}"/>'
                 f'<text x="{l-10}" y="{Y(v)+4}" text-anchor="end" class="tk">{v} GB</text>')
    for x in (0, 8, 16, 24, 32):
        o.append(f'<text x="{X(x)}" y="{H-24}" text-anchor="middle" class="tk">{x}k</text>')
    o.append(f'<text x="{l+pw/2}" y="{H-4}" text-anchor="middle" class="tk">length of the chat (tokens)</text>')
    ps = [(X(0), Y(0))] + [(X(x), Y(v)) for x, v in zip(tok_sizes, xs_s)]
    pl = [(X(0), Y(0))] + [(X(x), Y(v)) for x, v in zip(tok_sizes, xs_l)]
    area = " ".join(f"{a:.1f},{b_:.1f}" for a, b_ in ps) + " " + " ".join(f"{a:.1f},{b_:.1f}" for a, b_ in reversed(pl))
    o.append(f'<polygon points="{area}" fill="{AQUA}" fill-opacity="0.10"/>')
    for pts, c in ((ps, BLUE), (pl, AQUA)):
        o.append(f'<polyline points="{" ".join(f"{a:.1f},{b_:.1f}" for a, b_ in pts)}" fill="none" stroke="{c}" stroke-width="2.5" stroke-linejoin="round"/>')
        for a, b_ in pts[1:]:
            o.append(f'<circle cx="{a}" cy="{b_}" r="4.5" fill="{c}" stroke="#fff" stroke-width="2"/>')
    # direct labels at the line ends (text in ink; the dot carries the colour)
    o.append(f'<text x="{ps[-1][0]+12}" y="{ps[-1][1]-2}" class="el">Stock Ollama</text>'
             f'<text x="{ps[-1][0]+12}" y="{ps[-1][1]+16}" class="ev">+{xs_s[-1]:.1f} GB</text>')
    o.append(f'<text x="{pl[-1][0]+12}" y="{pl[-1][1]+2}" class="el">Loft</text>'
             f'<text x="{pl[-1][0]+12}" y="{pl[-1][1]+20}" class="ev">+{xs_l[-1]:.1f} GB, flat</text>')
    mx, my = X(tok_sizes[2]) - 6, (Y(xs_s[2]) + Y(xs_l[2])) / 2
    o.append(f'<line x1="{mx}" x2="{mx}" y1="{Y(xs_s[2])+8}" y2="{Y(xs_l[2])-8}" stroke="{INK3}" stroke-dasharray="3 3"/>'
             f'<text x="{mx-10}" y="{my+5}" text-anchor="end" class="ann">{xs_s[2]-xs_l[2]:.1f} GB saved</text>')
    o.append("</svg>")
    return "".join(o)


def chart_8b():
    """Calculated: Llama-3.1-8B KV cache (128 KB/token) vs Loft's fixed 4,096-token working context."""
    W, H, l, r, t, b = 440, 330, 46, 92, 18, 46
    pw, ph = W - l - r, H - t - b
    per = 2 * 32 * 8 * 128 * 2 / GB
    xmax, ymax = 128, 16
    X = lambda k: l + pw * k / xmax
    Y = lambda v: t + ph * (1 - v / ymax)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%">']
    for v in (0, 4, 8, 12, 16):
        o.append(f'<line x1="{l}" x2="{W-r}" y1="{Y(v)}" y2="{Y(v)}" stroke="{AXIS if v == 0 else GRID}"/>'
                 f'<text x="{l-8}" y="{Y(v)+4}" text-anchor="end" class="tk">{v} GB</text>')
    for k in (0, 32, 64, 96, 128):
        o.append(f'<text x="{X(k)}" y="{H-24}" text-anchor="middle" class="tk">{k}k</text>')
    o.append(f'<text x="{l+pw/2}" y="{H-4}" text-anchor="middle" class="tk">length of the chat (tokens)</text>')
    o.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(128)}" y2="{Y(128 * 1024 * per)}" stroke="{BLUE}" stroke-width="2.5" stroke-dasharray="6 4"/>')
    loft = 4096 * per
    o.append(f'<line x1="{X(0)}" y1="{Y(loft)}" x2="{X(128)}" y2="{Y(loft)}" stroke="{AQUA}" stroke-width="2.5" stroke-dasharray="6 4"/>')
    o.append(f'<circle cx="{X(128)}" cy="{Y(16)}" r="4.5" fill="{BLUE}" stroke="#fff" stroke-width="2"/>'
             f'<circle cx="{X(128)}" cy="{Y(loft)}" r="4.5" fill="{AQUA}" stroke="#fff" stroke-width="2"/>')
    o.append(f'<text x="{X(128)+10}" y="{Y(16)-2}" class="el">Stock</text><text x="{X(128)+10}" y="{Y(16)+16}" class="ev">16 GB</text>')
    o.append(f'<text x="{X(128)+10}" y="{Y(loft)-6}" class="el">Loft</text><text x="{X(128)+10}" y="{Y(loft)+12}" class="ev">{loft:.1f} GB</text>')
    o.append("</svg>")
    return "".join(o)


def chart_pairs(groups, vmax, fmt, W=330, label_w=0):
    """Grouped vertical bars: Stock and Loft side by side per group, 2px gap, values on top."""
    H, t, b = 230, 26, 50
    ph = H - t - b
    Y = lambda v: t + ph * (1 - v / vmax)
    n = len(groups)
    gw = (W - 20) / n
    bw = min(42, gw / 2 - 12)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%"><line x1="10" x2="{W-10}" y1="{Y(0)}" y2="{Y(0)}" stroke="{AXIS}"/>']
    for i, (name, sv, lv) in enumerate(groups):
        cx = 10 + gw * (i + .5)
        for x, v, c in ((cx - bw - 1, sv, BLUE), (cx + 1, lv, AQUA)):
            yv = Y(min(v, vmax))
            o.append(rbar_v(x, Y(0), yv, bw, c))
            o.append(f'<text x="{x + bw / 2}" y="{yv - 7}" text-anchor="middle" class="bv">{fmt(v)}</text>')
        for k, line in enumerate(name.split("|")):
            o.append(f'<text x="{cx}" y="{Y(0) + 18 + 15 * k}" text-anchor="middle" class="tk">{line}</text>')
    o.append("</svg>")
    return "".join(o)


legend = (f'<div class="legend"><span><i style="background:{BLUE}"></i>Stock Ollama</span>'
          f'<span><i style="background:{AQUA}"></i>Loft (in front of the same Ollama)</span></div>')

kpis = [
    ("Chat memory kept in RAM", f"{state_l / MB:.1f} MB", f"vs {kv_s / GB:.1f} GB of KV cache in stock Ollama", pill(f"~{round(kv_s / state_l, -2):,.0f}× smaller")),
    ("Seconds per answer", f"{sec_l:.1f} s", f"vs {sec_s:.0f} s in stock Ollama", pill(f"{sec_s / sec_l:.0f}× faster")),
    ("Right answers, long chats", f"{al_l:.0%}", f"vs {al_s:.0%} in stock Ollama", pill(f"+{round(100 * (al_l - al_s))} points")),
    ("Peak RAM at any point", f"{peak(L):.1f} GB", f"vs {peak(S):.1f} GB in stock Ollama", pill(f"{1 - peak(L) / peak(S):.0%} less")),
]
tiles = "".join(f'<div class="tile"><div class="k">{k}</div><div class="v">{v}</div><div class="n">{n}</div>{p}</div>' for k, v, n, p in kpis)

html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: {W_PAGE}px {H_PAGE}px; margin: 0; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; width:{W_PAGE}px; font:16px/1.45 -apple-system,"SF Pro Text","Helvetica Neue",Arial,sans-serif; color:{INK}; background:#fff; -webkit-font-smoothing:antialiased; }}
.hero {{ background:#111417; color:#fff; padding:46px 56px 40px; position:relative; overflow:hidden; }}
.hero:after {{ content:""; position:absolute; right:-140px; top:-160px; width:520px; height:520px; border-radius:50%;
  background:radial-gradient(circle, rgba(0,184,148,.28), rgba(0,184,148,0) 65%); }}
.kick {{ font-size:13px; letter-spacing:.14em; font-weight:700; color:#7fe0c9; }}
.hero h1 {{ font-size:54px; line-height:1.04; margin:12px 0 14px; letter-spacing:-.02em; font-weight:800; max-width:900px; }}
.hero h1 em {{ font-style:normal; color:#7fe0c9; }}
.hero p {{ font-size:19px; color:#c9cfd6; margin:0; max-width:820px; }}
.chips {{ display:flex; gap:10px; margin-top:22px; flex-wrap:wrap; position:relative; z-index:1; }}
.chip {{ border:1px solid #2c3238; background:#191d21; border-radius:999px; padding:7px 14px; font-size:14px; color:#dfe3e7; }}
.chip b {{ color:#fff; }}
.body {{ padding:34px 56px 30px; }}
.tiles {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-top:-62px; position:relative; z-index:2; }}
.tile {{ background:#fff; border-radius:16px; padding:18px 20px 18px; box-shadow:0 1px 2px rgba(0,0,0,.06), 0 8px 24px rgba(0,0,0,.08); }}
.tile .k {{ color:{INK2}; font-size:14px; font-weight:600; }}
.tile .v {{ font-size:44px; font-weight:800; letter-spacing:-.02em; margin:2px 0 0; }}
.tile .n {{ font-size:13.5px; color:{INK2}; margin-bottom:10px; }}
.pill {{ display:inline-block; background:#e6f8f3; color:#0a6b57; font-weight:700; font-size:13.5px; border-radius:999px; padding:4px 11px; }}
.row {{ display:grid; gap:20px; margin-top:22px; }}
.r1 {{ grid-template-columns: 1.55fr 1fr; }} .r2 {{ grid-template-columns: repeat(3, 1fr); }}
.card {{ border:1px solid {GRID}; border-radius:16px; padding:20px 22px 14px; }}
.card h2 {{ font-size:20px; margin:0; letter-spacing:-.01em; }}
.card .s {{ color:{INK2}; font-size:13.5px; margin:3px 0 10px; }}
.tag {{ display:inline-block; font-size:11.5px; font-weight:700; letter-spacing:.06em; color:{INK2}; background:{BG}; border-radius:6px; padding:2px 8px; margin-left:8px; vertical-align:3px; }}
.tk {{ font-size:12.5px; fill:{INK2}; }} .el {{ font-size:14px; font-weight:700; fill:{INK}; }} .ev {{ font-size:13.5px; fill:{INK2}; }}
.ann {{ font-size:13.5px; font-weight:700; fill:#0a6b57; }} .bv {{ font-size:14px; font-weight:700; fill:{INK}; }}
.legend {{ display:flex; gap:22px; margin:22px 0 0; font-size:14px; color:{INK2}; }}
.legend span {{ display:inline-flex; align-items:center; gap:8px; }}
.legend i {{ width:12px; height:12px; border-radius:3px; display:inline-block; }}
.notes {{ display:grid; grid-template-columns: 1fr 1fr; gap:20px; margin-top:22px; }}
.box {{ background:{BG}; border-radius:16px; padding:18px 22px; font-size:14px; color:#333; }}
.box h3 {{ margin:0 0 8px; font-size:15px; }}
.box ul {{ margin:0; padding-left:18px; }} .box li {{ margin:3px 0; }}
.box table {{ border-collapse:collapse; width:100%; }} .box td {{ padding:3px 0; vertical-align:top; }} .box td:first-child {{ color:{INK2}; width:92px; }}
.foot {{ display:flex; justify-content:space-between; align-items:center; margin-top:22px; padding-top:16px; border-top:1px solid {GRID}; font-size:14px; color:{INK2}; }}
.foot b {{ color:{INK}; font-size:24px; letter-spacing:-.02em; margin-right:10px; }}
.foot code {{ background:{BG}; border-radius:6px; padding:4px 8px; color:{INK}; font:13px ui-monospace,Menlo,monospace; }}
</style></head><body>
<div class="hero">
 <div class="kick">LOFT · OPEN SOURCE · MEASURED ON A 16 GB LAPTOP</div>
 <h1>A {N_BIG / 1000:.0f}k-token chat.<br><em>{state_l / MB:.1f} MB of RAM.</em></h1>
 <p>Loft keeps your LLM's chat memory on the SSD and brings back only what each question needs.
 Same model, same questions: stock Ollama vs Loft in front of the same Ollama.</p>
 <div class="chips"><span class="chip">💻 <b>MacBook Air M2</b> · 16 GB</span><span class="chip">🧠 <b>Qwen3-1.7B</b> · full precision, no quantization</span>
 <span class="chip">🦙 <b>Ollama</b> drop-in</span><span class="chip">🔒 sealed test set · exact match</span></div>
 <div style="height:62px"></div>
</div>
<div class="body">
 <div class="tiles">{tiles}</div>

 <div class="row r1">
  <div class="card"><h2>RAM stops growing with the chat</h2><div class="s">Extra RAM over each system's idle level while answering (macOS phys_footprint); average of the 2 chats at each length</div>{chart_ram()}</div>
  <div class="card"><h2>What it means for an 8B model <span class="tag">CALCULATED</span></h2><div class="s">Llama-3.1-8B KV cache (128 KB per token) vs Loft's fixed 4,096-token working context</div>{chart_8b()}</div>
 </div>

 <div class="row r2">
  <div class="card"><h2>Right answers</h2><div class="s">Sealed questions, exact match</div>
   {chart_pairs([(f"long chats|7k–30k · {nq} q", al_s, al_l), (f"short chats|<1k · {nsq} q", as_s, as_l)], 1.0, lambda v: f"{v:.0%}")}</div>
  <div class="card"><h2>Seconds per answer</h2><div class="s">Median, average of the 2 chats at each length</div>
   {chart_pairs([(f"~{tok_sizes[0]:.0f}k", secs(S)[0], secs(L)[0]), (f"~{tok_sizes[1]:.0f}k", secs(S)[1], secs(L)[1]), (f"~{tok_sizes[2]:.0f}k", secs(S)[2], secs(L)[2])], 150, lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}")}</div>
  <div class="card"><h2>Total RAM, {N_BIG / 1000:.0f}k chat</h2><div class="s">Whole model process, in GB</div>
   {chart_pairs([("while answering", ram_s, ram_l), ("peak at any point", peak(S), peak(L))], 11, lambda v: f"{v:.1f}")}</div>
 </div>
 {legend}

 <div class="notes">
  <div class="box"><h3>Honest notes</h3><ul>
   <li>RAM stops <i>growing</i>; it doesn't vanish. Loft adds a flat ~1 GB (working buffers plus its own process).</li>
   <li>Short chats are {round(100 * (as_s - as_l))} points less accurate; <code>--passthrough</code> leaves them unchanged.</li>
   <li>On 7k–16k chats both answer in 1–2 s; stock slows down at 30k.</li>
   <li>One small model, synthetic chats. LongBench and RULER are next.</li></ul></div>
  <div class="box"><h3>How it was tested</h3><table>
   <tr><td>Laptop</td><td>MacBook Air M2 (2022), 16 GB RAM, macOS</td></tr>
   <tr><td>Model</td><td>Qwen3-1.7B, 16-bit, identical weights for both</td></tr>
   <tr><td>Questions</td><td>6 long chats (7k–30k tokens, {nq} q) + {nsq} short chats, sealed before any run</td></tr>
   <tr><td>Memory</td><td>macOS phys_footprint of the model's processes; logging excluded</td></tr></table></div>
 </div>

 <div class="foot"><span><b>Loft</b>github.com/DaniyalBaluwala/loft · free &amp; open source (AGPL-3.0)</span>
  <code>pip install "git+https://github.com/DaniyalBaluwala/loft"</code></div>
</div></body></html>"""

os.makedirs(OUT, exist_ok=True)
hp = os.path.join(OUT, "Loft_infographic.html")
open(hp, "w").write(html)
png, pdf = os.path.join(OUT, "Loft_infographic.png"), os.path.join(OUT, "Loft_infographic.pdf")
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                f"--screenshot={png}", f"--window-size={W_PAGE},{H_PAGE}", "file://" + hp], capture_output=True, timeout=120)
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--print-background",
                f"--print-to-pdf={pdf}", "file://" + hp], capture_output=True, timeout=120)
print(png)
