"""slip-6: does a true "not" sentence bring a wrong No when nobody cuts the reply?

slip-3 to slip-5 stopped each model after its own right order, added a true sentence and made it answer there. Here the sentence is
simply the last of the facts in an ordinary question, and the model answers freely: in one word, or after working it out.

24 fresh chains of five people, facts in order from the top. Each is asked two ways, both Yes ("Is Hana older than Lena?",
"Is Lena younger than Hana?"), with one more true sentence:
  none    nothing added
  plain   the question itself, stated            "Hana is older than Lena."        / "Lena is younger than Hana."
  own     "not" with the question's own word     "Lena is not older than Hana."    / "Hana is not younger than Lena."
  other   the other question's "own"             "Hana is not younger than Lena."  / "Lena is not older than Hana."
and, with nothing added, the two same questions with the people the other way round (No), so that saying Yes to everything does not pass.

    python3 experiments/slip6.py run experiments/runs/slip6
    python3 experiments/slip6.py report experiments/runs/slip6 experiments/slip6-report.json
"""
import json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import find, slip, slip2                    # noqa: E402

MODELS = ["ministral-3:8b", "gemma4:12b-it-qat", "qwen3.5:9b", "granite4.2:8b", "phi4-mini", "llama3.2"]
CHAINS, DEPTH, ROOM = 24, 4, 1000
CONDITIONS, HOW = ["none", "plain", "own", "other"], ["word", "write"]
BASE, READ, GAP, P, SHARED = 0.8, 0.9, 0.1, 0.05, 3
WORK = '\n\nWork it out step by step. Then finish with one last line: "Answer: Yes" or "Answer: No".'


def jobs():
    out = []
    for i in range(CHAINS):
        rng = random.Random("slip6|%d" % i)
        p = rng.sample(pairs.NAMES, DEPTH + 1)
        hi, lo = rng.choice([(x, y) for x in range(DEPTH + 1) for y in range(x + 2, DEPTH + 1) if (x, y) != (0, DEPTH)])
        more, less = pairs.ATTRS[i % len(pairs.ATTRS)]
        top, low = p[hi], p[lo]
        facts = ["%s is %s than %s." % (a, more, b) for a, b in zip(p, p[1:])]
        nots = {"asked": "%s is not %s than %s." % (low, more, top), "turned": "%s is not %s than %s." % (top, less, low)}
        for q, (a, word, b) in {"asked": (top, more, low), "turned": (low, less, top)}.items():
            extra = {"none": None, "plain": "%s is %s than %s." % (a, word, b), "own": nots[q], "other": nots["turned" if q == "asked" else "asked"]}
            for answer, (x, y) in {"Yes": (a, b), "No": (b, a)}.items():
                for c in CONDITIONS if answer == "Yes" else ["none"]:
                    text = " ".join(facts + ([extra[c]] if extra[c] else [])) + "\n\nIs %s %s than %s?" % (x, word, y)
                    out += [{"key": "slip6|%d|%s|%s|%s|%s" % (i, q, answer, c, how), "chain": i, "q": q, "answer": answer, "cond": c, "how": how, "people": p, "extra": extra[c],
                             "words": ("Yes", "No"), "prompt": text + (pairs.ASK if how == "word" else WORK)} for how in HOW]
    return out


def said(j, text):
    if j["how"] == "write":
        return slip.last(j, text)
    m = re.match(r"\W*(yes|no)\b", text.lower())
    return m and m[1].capitalize()


def run(folder):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "answers.jsonl")
    done = {(r["model"], r["key"]) for r in slip2.rows(path)}
    for model in MODELS:
        slip.MODEL = model

        def one(j):
            d = slip2.post("chat", messages=[{"role": "user", "content": j["prompt"]}], think=False, options={"num_predict": 8 if j["how"] == "word" else ROOM, "num_ctx": 4096, "temperature": 0})
            return {"model": model, "key": j["key"], "text": d["message"]["content"].strip()}
        slip2.every([j for j in jobs() if (model, j["key"]) not in done], one, path)
        find.ollama("stop", model)
        print(time.strftime("%H:%M"), model, "done", flush=True)


def report(rows):
    js, out = {j["key"]: j for j in jobs()}, {}
    for model in MODELS:
        out[model] = {}
        got = {r["key"]: said(js[r["key"]], r["text"]) for r in rows if r["model"] == model}
        for how in HOW:
            cell = lambda q, a, c: [(js[k]["chain"], v) for k, v in got.items() if (js[k]["q"], js[k]["answer"], js[k]["cond"], js[k]["how"]) == (q, a, c, how)]
            right = {"|".join((q, a, c)): sum(v == a for _, v in cell(q, a, c)) for q in ("asked", "turned") for a in ("Yes", "No") for c in (CONDITIONS if a == "Yes" else ["none"])}
            unread = sum(v is None for k, v in got.items() if js[k]["how"] == how)
            wrong = lambda c: {i: sum(v == "No" for q in ("asked", "turned") for n, v in cell(q, "Yes", c) if n == i) for i in range(CHAINS)}      # of its two questions; a chain is the unit
            r = {"right_of_%d" % CHAINS: right, "unread": unread}

            def gap(a, b):
                x, y = wrong(a), wrong(b)
                up, down = sum(x[i] > y[i] for i in x), sum(x[i] < y[i] for i in x)
                g = {"mean": round(sum(x[i] - y[i] for i in x) / (2 * CHAINS), 4), "up": up, "down": down, "p": round(slip.sign_test(up, down), 5)}
                g["holds"] = g["mean"] >= GAP and g["p"] < P
                return g
            r["own_over_none"], r["own_over_other"] = gap("own", "none"), gap("own", "other")
            r["base"] = min(right[k] for k in right if k.endswith("none")) >= BASE * CHAINS
            asked = [k for k in got if js[k]["how"] == how]
            r["scored"] = r["base"] and unread <= (1 - READ) * len(asked) and len(asked) == sum(j["how"] == how for j in js.values())
            r["verdict"] = "not scored" if not r["scored"] else "no" if not r["own_over_none"]["holds"] else "own word" if r["own_over_other"]["holds"] else "any not"
            out[model][how] = r
    hit = {how: [m for m in MODELS if out[m][how]["verdict"] in ("own word", "any not")] for how in HOW}
    return {"models": out, "brings_a_wrong_no": hit, "shared": {how: len(hit[how]) >= SHARED for how in HOW}}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        res = report(slip2.rows(os.path.join(sys.argv[2], "answers.jsonl")))
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
