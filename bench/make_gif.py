"""docs/demo.gif from bench/results/demo_memory.json (real measurements, replayed as an animation)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "results", "demo_memory.json")))
S, L = D["stock"]["steps"], D["loft"]["steps"]
BLUE, AQUA, INK, INK2, GRID = "#257de0", "#00b894", "#191919", "#666666", "#e7e7e7"
SUB = 6  # frames between measured steps
N = len(S)

plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 11})
fig = plt.figure(figsize=(8, 4.5), dpi=100)
fig.patch.set_facecolor("white")


def lerp(a, b, f):
    return a + (b - a) * f


def frame(k):
    fig.clf()
    i, f = min(k // SUB, N - 1), (k % SUB) / SUB if k // SUB < N - 1 else 0
    j = min(i + 1, N - 1)
    tok = lerp(S[i]["tokens"], S[j]["tokens"], f)
    fig.text(0.04, 0.93, "Same model, same chat, growing", fontsize=15, weight="bold", color=INK)
    fig.text(0.04, 0.875, "Qwen3-1.7B, unquantized · 16 GB MacBook Air · real measurements, replayed",
             fontsize=9.5, color=INK2)
    fig.text(0.96, 0.92, f"chat: {tok:,.0f} tokens", fontsize=14, weight="bold", color=INK, ha="right")
    ax = fig.add_axes([0.08, 0.16, 0.55, 0.62])
    xs_s = [s["tokens"] / 1000 for s in S[:i + 1]] + [tok / 1000]
    ys_s = [s["extra_gb"] for s in S[:i + 1]] + [lerp(S[i]["extra_gb"], S[j]["extra_gb"], f)]
    xs_l = [s["tokens"] / 1000 for s in L[:i + 1]] + [tok / 1000]
    ys_l = [s["extra_gb"] for s in L[:i + 1]] + [lerp(L[i]["extra_gb"], L[j]["extra_gb"], f)]
    ymax = max(4, max(s["extra_gb"] for s in S) * 1.15)
    ax.plot(xs_s, ys_s, color=BLUE, lw=2.5)
    ax.plot(xs_l, ys_l, color=AQUA, lw=2.5)
    ax.scatter([xs_s[-1], xs_l[-1]], [ys_s[-1], ys_l[-1]], color=[BLUE, AQUA], s=40, zorder=3, edgecolor="white")
    ax.set_xlim(0, max(s["tokens"] for s in S) / 1000 * 1.03)
    ax.set_ylim(min(0, min(s["extra_gb"] for s in L)) - 0.1, ymax)
    ax.set_xlabel("chat length (thousand tokens)", color=INK2, fontsize=10)
    ax.set_ylabel("extra RAM (GB)", color=INK2, fontsize=10)
    ax.grid(axis="y", color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK2)
    # right: the two numbers people care about, right now
    def card(y, name, color, ram, secs):
        fig.text(0.68, y + 0.12, name, fontsize=12, weight="bold", color=color)
        fig.text(0.68, y + 0.04, f"+{ram:.1f} GB RAM", fontsize=17, weight="bold", color=INK)
        fig.text(0.68, y - 0.02, f"{secs:.1f} s to answer", fontsize=11, color=INK2)
    reset = next((m for m in range(1, N) if S[m]["extra_gb"] < S[m - 1]["extra_gb"] - 0.5), None)
    if reset is not None and reset <= i:
        rx, ry = S[reset]["tokens"] / 1000, S[reset]["extra_gb"]
        ax.annotate("Ollama reset its cache here\nand re-read the whole chat", xy=(rx, ry), xytext=(rx - 13, ry + 1.6),
                    fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    card(0.56, "Stock Ollama", BLUE, max(0, ys_s[-1]), S[i]["seconds"])
    card(0.20, "Loft on Ollama", AQUA, max(0, ys_l[-1]), L[i]["seconds"])


frames = N * SUB + 18  # hold the last frame
anim = FuncAnimation(fig, frame, frames=frames)
out = os.path.join(os.path.dirname(HERE), "docs", "demo.gif")
anim.save(out, writer=PillowWriter(fps=8))
print(out)
