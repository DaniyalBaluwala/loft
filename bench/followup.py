"""Multi-turn follow-up test: does Loft find a detail mentioned many messages back?

Built after a user report ("a follow-up about a detail from 20 messages back was missed").
Long User/Assistant chats with personal details planted at random depths (plus distractors: the same
kind of detail about someone else), then each detail is asked about three ways:

  direct      shares words with the original message      "What's the name of my dentist?"
  paraphrase  shares no key word with it                   "Who's the doctor that looks after my teeth?"
  followup    the topic is only in the previous turn,      User: I need to call my dentist tomorrow.
              the question itself is vague                 User: What was their name again?

Two splits with different seeds: `dev` (used while fixing) and `test` (built before any fix, hashed,
only used for the reported numbers). Answers are made-up words/numbers a model cannot guess.

  python bench/followup.py build                       # writes bench/data/followup_{dev,test}.json
  python bench/followup.py retrieval --split dev       # is the answer in what Loft sends the model? (no model needed)
  python bench/followup.py e2e --split test --ollama qwen3-1.7b-base-f16   # real answers through Ollama
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
DATA = os.path.join(HERE, "data")

SYL = ["ka", "lo", "mi", "ren", "tor", "vex", "sul", "ban", "dri", "qua", "nel", "pho", "zim", "gar", "tul", "ves",
       "orn", "bel", "cyr", "dax", "fen", "hul", "jor", "kip", "lun", "mor", "nax", "pel", "rul", "sev", "tam", "wyl"]


def word(rng, n=None):
    return "".join(rng.choice(SYL) for _ in range(n or rng.choice([2, 3]))).capitalize()


# (key, statement, distractor, direct, paraphrase, setup, followup, value-maker)
FACTS = [
    ("dentist", "By the way, my dentist is Dr. {v}, I finally found one I like.",
     "My sister keeps telling me her dentist, Dr. {d}, is the best in town.",
     "What's the name of my dentist?", "Who's the doctor that looks after my teeth?",
     "I need to call my dentist tomorrow to move the cleaning.", "What was their name again?", "name"),
    ("wifi", "The wifi password at home is {v}, I always forget it.",
     "The wifi password at the office is {d}, not that it matters here.",
     "What's the wifi password at home?", "What do I type to get my laptop online at my place?",
     "My laptop keeps dropping the connection at home.", "Remind me what the password is?", "code"),
    ("parking", "I parked the car on level {v} of the Elm Street garage.",
     "Last week I had parked on level {d} at the mall.",
     "Which level of the Elm Street garage did I park on?", "Where did I leave my vehicle today?",
     "Okay, heading back to the car now.", "Which level was it on?", "num"),
    ("flight", "My flight to Lisbon is TP{v}, it leaves early.",
     "My brother's flight to Berlin is LH{d}.",
     "What's my flight number to Lisbon?", "Which plane am I catching for the Portugal trip?",
     "I'm packing for the Lisbon trip tonight.", "What's the number of it again?", "num"),
    ("landlord", "My landlord is {v}, he lives on the top floor.",
     "My old landlord back in college was {d}.",
     "What's my landlord's name?", "Who owns the apartment I rent?",
     "The heater in my apartment broke again.", "Who should I talk to about that, what's his name?", "name"),
    ("allergy", "Just so you know, I'm allergic to {v} fruit.",
     "My roommate can't eat {d} fruit either, but that's just a preference.",
     "What fruit am I allergic to?", "Which food makes me sick?",
     "I'm ordering dinner for everyone tonight.", "Anything I should avoid because of my allergy?", "name"),
    ("locker", "My gym locker combination is {v}.",
     "The bike lock combination is {d}, but I never use it.",
     "What's my gym locker combination?", "What digits open my storage spot at the fitness club?",
     "Heading to the gym after work.", "What's the code for my locker there?", "num"),
    ("review", "The quarterly review with my manager is at {v} on Thursday.",
     "The team lunch is at {d} on Friday.",
     "What time is the quarterly review?", "When do I present the numbers to my boss?",
     "I need to prep the slides for the quarterly review.", "When is it again?", "time"),
    ("puppy", "We named our new puppy {v}!",
     "The neighbours' dog is called {d}.",
     "What did we name our new puppy?", "What's the young dog we got called?",
     "The puppy chewed my shoes again this morning.", "Remind me what we named him?", "name"),
    ("novel", "My friend recommended a novel called The {v} Road.",
     "I didn't enjoy The {d} House at all.",
     "Which novel did my friend recommend?", "What book was I told I should read?",
     "I'm going to the bookstore later.", "What was that one my friend suggested?", "name"),
    ("codename", "The internal codename for the new app is {v}.",
     "The old app's codename was {d}, we retired it.",
     "What's the codename of the new app?", "What do we call the mobile product internally?",
     "I'm writing the launch email for the new app.", "What's its codename again?", "name"),
    ("hotel", "We're staying at the harbour hotel, room {v}.",
     "Last year we had room {d} at a different place.",
     "What's our room number at the harbour hotel?", "What number is on our door where we're sleeping this trip?",
     "I left my charger at the hotel this morning.", "Which room are we in?", "num"),
    ("crash", "The crash only happens when the cache is bigger than {v} MB.",
     "Memory use peaks around {d} MB in normal runs.",
     "Above what cache size does the crash happen?", "What threshold triggers the failure?",
     "I'm trying to reproduce that crash again.", "What was the threshold for it?", "num"),
    ("physio", "My physio appointment is on March {v}.",
     "My haircut is on April {d}.",
     "When is my physio appointment?", "When do I see the therapist for my back?",
     "My back is sore again today.", "When's my next appointment for that?", "day"),
    ("gift", "For mom's birthday I want to get her a {v} scarf.",
     "Dad already has a {d} scarf, so not that colour.",
     "What gift did I want to get for mom's birthday?", "What present was I planning for my mother?",
     "Mom's birthday is coming up soon.", "What did I say I'd get her?", "name"),
    ("staging", "The staging server listens on port {v}.",
     "Production uses port {d}, don't touch that one.",
     "Which port does the staging server listen on?", "Where does the test environment accept connections?",
     "I can't connect to staging from home.", "What port was it on?", "num"),
    ("plants", "Our neighbour {v} is watering the plants while we're away.",
     "Last summer {d} did it, but she moved.",
     "Who is watering the plants while we're away?", "Who's looking after the greenery during our trip?",
     "I should bring something back for whoever's watering the plants.", "What's her name?", "name"),
    ("plate", "My new licence plate is {v}.",
     "The rental had plate {d}.",
     "What's my new licence plate?", "What's printed on the tag of my vehicle?",
     "I have to register my car for the parking permit.", "What's the plate number?", "code"),
]

TOPICS = ["sourdough bread", "python decorators", "budget travel", "marathon training", "home composting",
          "learning the guitar", "kubernetes deployments", "watercolor painting", "tax deductions", "chess openings",
          "indoor climbing", "rust lifetimes", "meal prepping", "film photography", "houseplant care",
          "sql indexes", "public speaking", "bike maintenance", "japanese grammar", "home espresso",
          "react state management", "sleep hygiene", "camping gear", "git rebasing", "podcast editing",
          "saving for retirement", "bird watching", "linear algebra", "knitting patterns", "time management"]
OPEN = ["Can you explain {t} to me?", "I've been getting into {t}. Where should I start?",
        "What are common mistakes with {t}?", "Give me a few tips on {t}.", "How do people usually approach {t}?",
        "Is {t} worth the effort for a beginner?", "What's the most important thing about {t}?"]
SENT = ["With {t}, the basics matter more than any single trick.", "Most people overcomplicate {t} at first.",
        "A good routine makes {t} much easier to stick with.", "Start small and build up as you get comfortable.",
        "It helps to keep notes so you can see what changed over time.", "Don't worry about doing it perfectly the first time.",
        "There are plenty of free resources online that cover this well.", "Consistency usually beats intensity here.",
        "If something feels off, step back and check the fundamentals.", "Experienced people still revisit the basics regularly.",
        "Try one change at a time so you know what actually helped.", "Budget a little time each week rather than one long session.",
        "Community forums are useful when you get stuck on {t}.", "Measure your progress, even roughly.",
        "The tools matter less than how often you practise.", "Many beginners skip this step and regret it later.",
        "Read the documentation once, even if it seems dry.", "Ask someone more experienced to look at your work.",
        "Expect a plateau after the first few weeks; it passes.", "Keep it fun, or you won't keep doing it."]
ACK = ["Got it, I'll remember that.", "Noted!", "Thanks for letting me know.", "Okay, good to know.", "Sure, noted."]
FOLLOW_ACK = "Sure, I can help with that."


def value(rng, kind):
    if kind == "name":
        return word(rng)
    if kind == "num":
        return str(rng.randint(1000, 9999)) if rng.random() < 0.7 else str(rng.randint(11, 99))
    if kind == "code":
        return word(rng, 2) + str(rng.randint(10, 99))
    if kind == "time":
        return f"{rng.randint(1, 11)}:{rng.choice(['05', '15', '25', '35', '45', '55'])}"
    if kind == "day":
        return str(rng.randint(2, 28))


def filler_turn(rng):
    t = rng.choice(TOPICS)
    a = " ".join(rng.choice(SENT).format(t=t) for _ in range(rng.randint(4, 9)))
    return f"User: {rng.choice(OPEN).format(t=t)}\nAssistant: {a}\n"


def build_chat(rng, n_tokens, tok, cid):
    facts = rng.sample(FACTS, k=len(FACTS))
    est = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    turns = []
    while sum(est(t) for t in turns[-50:]) * len(turns) / max(1, min(50, len(turns))) < n_tokens:
        turns.append(filler_turn(rng))
    used, qs = set(), []
    for f in facts:
        v = value(rng, f[7])
        while v in used:
            v = value(rng, f[7])
        d = value(rng, f[7])
        while d in used or d == v:
            d = value(rng, f[7])
        used |= {v, d}
        pos = rng.randint(int(0.03 * len(turns)), int(0.85 * len(turns)))
        dpos = rng.randint(int(0.03 * len(turns)), int(0.9 * len(turns)))
        qs.append({"key": f[0], "answer": v, "distractor": d, "pos": pos,
                   "direct": f[3], "paraphrase": f[4], "setup": f[5], "followup": f[6]})
        turns.insert(dpos, f"User: {f[2].format(d=d)}\nAssistant: {rng.choice(ACK)}\n")
        turns.insert(pos, f"User: {f[1].format(v=v)}\nAssistant: {rng.choice(ACK)}\n")
    text = "The following is a conversation between a user and a helpful, accurate assistant.\n" + "".join(turns)
    n = est(text)
    for q in qs:
        q["depth"] = round(est(text[:text.index(q["answer"])]) / n, 3)
    return {"id": cid, "n_tokens": n, "text": text, "facts": qs}


def cmd_build(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B-Base")
    plan = {"dev": (424242, [16000, 32000]), "test": (909090, [32000, 128000])}
    for split, (seed, lens) in plan.items():
        out = os.path.join(DATA, f"followup_{split}.json")
        if os.path.exists(out):
            print("exists, not rebuilding:", out)
            continue
        rng = random.Random(seed)
        chats = [build_chat(rng, L, tok, f"{split}-{i}") for i, L in enumerate(lens)]
        json.dump(chats, open(out, "w"))
        h = hashlib.sha256(open(out, "rb").read()).hexdigest()
        open(out + ".sha256", "w").write(h)
        print(split, [c["n_tokens"] for c in chats], "questions:", sum(3 * len(c["facts"]) for c in chats), h[:12])


def has(ans, text):
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(ans.lower())}(?![A-Za-z0-9])", text.lower()) is not None


def questions(chat):
    """(kind, fact, extra turn appended before the question, question text)"""
    for f in chat["facts"]:
        yield "direct", f, "", f["direct"]
        yield "paraphrase", f, "", f["paraphrase"]
        yield "followup", f, f"User: {f['setup']}\nAssistant: {FOLLOW_ACK}\n", f["followup"]


class Capture:
    """Stands in for the model server: records the prompt Loft would send."""
    kind, model, url, ctx = "capture", "capture", None, 4096

    def complete(self, prompt, max_tokens, stop=None, top_logprobs=0, temperature=0.0, **kw):
        self.last = prompt
        return "", [], 1.0


def make_engine(a, backend):
    from loft.index import ChatIndex
    from loft.proxy import ProxyLoft
    if a.dense_context is not None:
        ChatIndex.DENSE_CONTEXT = a.dense_context
    if a.neighbours:
        ChatIndex.NEIGHBOURS = tuple(int(x) for x in a.neighbours.split(","))
    kw = dict(tokenizer="Qwen/Qwen3-1.7B-Base", store_root="/tmp/loft_followup", recent=a.recent, budget=a.budget,
              passthrough_tokens=a.passthrough, **({} if a.old else {"context_tokens": 48}))
    kw.update(json.loads(a.engine_kw or "{}"))
    eng = ProxyLoft(backend, **kw)
    if eng.embedder is not None:  # the bench re-ingests the same chat per question: cache chunk vectors by text
        import numpy as np
        cache, docs = {}, eng.embedder.docs

        def cached(texts):
            miss = [t for t in dict.fromkeys(texts) if t not in cache]
            if miss:
                cache.update(zip(miss, docs(miss)))
            return np.stack([cache[t] for t in texts])
        eng.embedder.docs = cached
    return eng


def run(a, backend, ask):
    chats = json.load(open(os.path.join(DATA, f"followup_{a.split}.json")))
    eng = make_engine(a, backend)
    rows = []
    for c in chats:
        base_ids = eng.encode(c["text"])
        for kind, f, extra, q in questions(c):
            if a.kinds and kind not in a.kinds.split(","):
                continue
            cid = f"{c['id']}-{f['key']}-{kind}"
            ids = base_ids + (eng.encode(extra) if extra else [])
            eng.ingest(cid, ids, text=c["text"] + extra)
            r = ask(eng, cid, f"User: {q}\nAssistant:", f, q, extra)
            r.update(chat=c["id"], n_tokens=c["n_tokens"], kind=kind, key=f["key"], depth=f["depth"])
            rows.append(r)
            eng.drop(cid)
    return rows


def summarize(rows, title):
    print(f"\n{title}")
    by = {}
    for r in rows:
        by.setdefault((r["chat"], r["kind"]), []).append(r["ok"])
        by.setdefault(("ALL", r["kind"]), []).append(r["ok"])
    chats = sorted({k[0] for k in by if k[0] != "ALL"}) + ["ALL"]
    print(f"{'chat':>8} " + " ".join(f"{k:>11}" for k in ("direct", "paraphrase", "followup")))
    for ch in chats:
        cells = []
        for k in ("direct", "paraphrase", "followup"):
            v = by.get((ch, k), [])
            cells.append(f"{sum(v):>3}/{len(v):<3}{100 * sum(v) / max(1, len(v)):4.0f}%")
        print(f"{ch:>8} " + " ".join(cells))
    tot = [r["ok"] for r in rows]
    print(f"   total {sum(tot)}/{len(tot)} = {100 * sum(tot) / max(1, len(tot)):.1f}%")


def cmd_retrieval(a):
    be = Capture()

    def ask(eng, cid, q, f, qtext, extra):
        kw = {"context": extra} if a.context else {}
        _, info = eng.answer(cid, eng.encode(q), max_new=16, stop=["\nUser:"], **kw)
        sent = be.last[:-len(q)] if be.last.endswith(q) else be.last
        return {"ok": has(f["answer"], sent), "distractor_only": has(f["distractor"], sent) and not has(f["answer"], sent),
                "prompt_tokens": info.get("prompt_tokens")}

    rows = run(a, be, ask)
    summarize(rows, f"RETRIEVAL ({a.split}): answer is in what Loft sends the model   [{a.label}]")
    pt = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
    print(f"   prompt tokens sent: avg {sum(pt) / max(1, len(pt)):.0f}, max {max(pt or [0])}")
    save(a, rows, "retrieval")


def cmd_e2e(a):
    from loft.proxy import Backend
    be = Backend(a.url, a.ollama, "ollama", ctx=a.ctx)

    def ask(eng, cid, q, f, qtext, extra):
        kw = {"context": extra} if a.context else {}
        t = time.perf_counter()
        text, info = eng.answer(cid, eng.encode(q), max_new=a.max_tokens, stop=["\nUser:", "\n\n"], **kw)
        ans = text.strip().split("\n")[0]
        return {"ok": has(f["answer"], ans), "answer": ans, "mode": info.get("mode"),
                "prompt_tokens": info.get("prompt_tokens"), "s": round(time.perf_counter() - t, 2)}

    rows = run(a, be, ask)
    summarize(rows, f"END TO END ({a.split}, {a.ollama}): answer correct   [{a.label}]")
    s = [r["s"] for r in rows]
    modes = {}
    for r in rows:
        modes[r["mode"]] = modes.get(r["mode"], 0) + 1
    print(f"   avg {sum(s) / len(s):.2f}s per answer, modes {modes}")
    save(a, rows, "e2e")


def save(a, rows, what):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    p = os.path.join(HERE, "results", f"followup_{what}_{a.split}_{a.label}.json")
    json.dump({"args": vars(a), "rows": rows}, open(p, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "retrieval", "e2e"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--label", default="run")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--recent", type=int, default=512)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--passthrough", type=int, default=2048)
    ap.add_argument("--engine-kw", default="")
    ap.add_argument("--dense-context", type=float, default=None)
    ap.add_argument("--neighbours", default="", help="e.g. 0,1 (old) or 0,1,-1 (new)")
    ap.add_argument("--old", action="store_true", help="engine without the new options (run against the old code)")
    ap.add_argument("--context", action="store_true", help="pass the previous turn to answer(context=...)")
    ap.add_argument("--ollama", default="qwen3-1.7b-base-f16")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=24)
    a = ap.parse_args()
    {"build": cmd_build, "retrieval": cmd_retrieval, "e2e": cmd_e2e}[a.cmd](a)


if __name__ == "__main__":
    main()
