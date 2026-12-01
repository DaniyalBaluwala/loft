"""Record a real growing-chat run for the demo GIF.

One chat grows from ~2k to ~30k tokens in steps. At every step the same question is asked, and the
serving processes' memory (macOS phys_footprint) and the answer time are measured.
  python bench/demo_memory.py stock   # stock Ollama, num_ctx 32768
  python bench/demo_memory.py loft    # Loft on Ollama (loft serve --ollama ... --port 11437)
Then: python bench/make_gif.py   -> docs/demo.gif (an animation of these measurements)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = 14


def main():
    which = sys.argv[1]
    chat = max(json.load(open(os.path.join(HERE, "data", "longtest2_SEALED.json"))), key=lambda c: c["n_tokens"])
    q = chat["questions"][0]
    text = chat["text"]
    out = []
    key = {"stock": "stock", "loft": "loft_ollama"}[which]
    url, model = bench.CFG[key]
    idle = bench.memory(key)
    for i in range(1, STEPS + 1):
        part = text[: len(text) * i // STEPS]
        # cut at a line end so every prefix is a clean chat
        cut = part.rfind("\n") + 1 or len(part)
        part = part[:cut]
        n_tok = round(chat["n_tokens"] * len(part) / len(text))
        if which == "loft":
            bench.post(url + "/api/generate", {"model": model, "prompt": part, "stream": False, "options": {"num_predict": 0}})
        t = time.perf_counter()
        r = bench.post(url + "/api/generate", {"model": model, "prompt": part + q["q"], "raw": True, "stream": False,
                                              "options": {"num_predict": 16, "temperature": 0, "top_k": 1, "num_ctx": 32768}})
        dt = time.perf_counter() - t
        m = bench.memory(key)
        out.append({"tokens": n_tok, "seconds": dt, "ram_gb": m["footprint_bytes"] / 2 ** 30,
                    "extra_gb": (m["footprint_bytes"] - idle["footprint_bytes"]) / 2 ** 30,
                    "answer": r.get("response", "").split("\n")[0].strip()})
        print(which, out[-1], flush=True)
    p = os.path.join(HERE, "results", "demo_memory.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d[which] = {"idle_gb": idle["footprint_bytes"] / 2 ** 30, "steps": out, "question": q["q"][-120:], "gold": q["answers"]}
    json.dump(d, open(p, "w"), indent=1)


if __name__ == "__main__":
    main()
