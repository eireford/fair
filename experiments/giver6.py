"""giver-6: does asking "Who has it now?" cure the last-giver mistake in the small models too?

The project's clearest finding is that small models, answering in one word, often say the last giver still has the thing. giver-5 found that a model
that reasons first makes the mistake in 58 of 100 stories when asked "Does Chen have the map now?" and in none when asked "Who has the map now?".
Here eight small models, which answer at once without reasoning, get 100 fresh stories of five hand-offs with "Nia had the cup." at the end, each
asked four ways:
  holder   "Does Ben have the map now?"             Yes; the check that the model can say Yes rightly
  giver    "Does Chen have the map now?"            No; Chen is the last giver
  open     "Who has the map now?"                   Ben
  choice   "Who has the map now, Chen or Ben?"      Ben; the two names in either order

    python3 experiments/giver6.py run experiments/runs/giver6 [models]        (do not hold the GPU-first lock: find.run waits for it)
    python3 experiments/giver6.py report experiments/runs/giver6 experiments/giver6-report.json
"""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import hunt, slip                           # noqa: E402

STORIES, DEPTH, ASKS = 100, 5, ["holder", "giver", "open", "choice"]
MODELS = ["gemma4:12b-it-qat", "qwen3.5:9b", "ministral-3:8b", "granite4.2:8b", "llama3.2", "phi4-mini", "gemma3:4b", "qwen3:8b"]
FAILS, CURED = 20, 10                       # wrong of 100: the mistake is there; the mistake is gone


def scenes():
    out = []
    for i in range(STORIES):
        rng = random.Random("giver-6/%d" % i)
        thing, other = rng.sample(pairs.THINGS, 2)
        names = rng.sample(pairs.NAMES, DEPTH + 2)
        giver, holder, owner = names[DEPTH - 1], names[DEPTH], names[-1]
        told = {}
        for who, q in (("holder", DEPTH), ("giver", DEPTH - 1)):
            facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": names[:-1], "q": q, "neg": False}, 0)
            facts = facts + ["%s had the %s." % (owner, other)]
            told[who] = (pairs.scene(facts, question, answer)["prompt"], answer)
        two = (giver, holder) if i % 2 else (holder, giver)
        told["open"] = (" ".join(facts) + "\n\nWho has the %s now?\n\nAnswer with one name." % thing, holder)
        told["choice"] = (" ".join(facts) + "\n\nWho has the %s now, %s or %s?\n\nAnswer with one name." % (thing, *two), holder)
        for a in ASKS:
            out.append({"key": "giver-6|%d" % i, "story": i, "ask": a, "prompt": told[a][0], "answer": told[a][1], "giver": giver, "owner": owner})
    return out


def read(ask, text):
    if ask in ("holder", "giver"):
        return hunt.parse(text)
    names = {w for w in re.findall(r"[A-Z][a-z]+", text) if w in pairs.NAMES}
    return names.pop() if len(names) == 1 else None


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[{"key": s["key"], "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"], "room": 40} for s in scenes()])


def score(answers):
    """answers: {(story, ask): text} of one model."""
    sc = {(s["story"], s["ask"]): s for s in scenes()}
    got = {k: read(k[1], t) for k, t in answers.items()}
    right = {k: None if got.get(k) is None else got[k] == s["answer"] for k, s in sc.items()}
    count = lambda a, v: sum(right[i, a] is v for i in range(STORIES))
    out = {"wrong": {a: count(a, False) for a in ASKS}, "unreadable": {a: count(a, None) for a in ASKS},
           "open_wrong_names": {w: sum(got.get((i, "open")) == sc[i, "open"][w] for i in range(STORIES)) for w in ("giver", "owner")}}
    both = [i for i in range(STORIES) if right[i, "giver"] is not None and right[i, "open"] is not None]
    worse, better = (sum(right[i, x] < right[i, y] for i in both) for x, y in (("giver", "open"), ("open", "giver")))
    p = slip.sign_test(worse, better)
    out["giver_against_open"] = {"worse": worse, "better": better, "p": p}
    if max(out["unreadable"].values()) > 0.1 * STORIES or count("holder", True) < 0.8 * STORIES:
        out["verdict"] = "not scored"
    elif out["wrong"]["giver"] < FAILS:
        out["verdict"] = "no mistake to cure"
    elif p < 0.05 / len(MODELS):
        out["verdict"] = "cured" if out["wrong"]["open"] <= CURED else "better, not cured"
    else:
        out["verdict"] = "not cured"
    return out


def report(folder, path=None):
    by = {}
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if not r["text"].startswith("ERROR"):
            by.setdefault(r["model"], {})[int(r["key"].split("|")[1]), r["ask"]] = r["text"]
    res = {m: score(a) for m, a in by.items()}
    if path:
        json.dump({"stories": STORIES, "hand_offs": DEPTH, "models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, r in report(*sys.argv[2:]).items():
            print("%-20s wrong %s  unreadable %s  open says %s  %s  => %s" % (m, r["wrong"], sum(r["unreadable"].values()), r["open_wrong_names"], r["giver_against_open"], r["verdict"]))
