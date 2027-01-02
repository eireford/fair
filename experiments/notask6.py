"""not-6: when Gemma 3 4B misses a plain outcome, does it name the event that happened, or the one the question lists last?

Seen after not-5: both pulls seem to be at work, one in each kind of story. Here each set of two events is asked about in every order, so the pulls come apart.
A set is an ordered pair: the event that happened and the one that did not. Two kinds of story, 90 sets each:
  devices  "This morning the lamp turned on. This morning the sprinkler stayed off." Ten devices, five of them new; all 90 ordered pairs
  chores   "This morning Jun meant to iron the shirt. Chen meant to feed the cat. Jun sat in the garden instead. Chen did so." Twelve chores, four new; 90 of 132
Each set is told with seven unrelated sentences before it (`seven`, the test) and with none (`bare`, reported), and asked
  not / happened            "Which of these did not happen / happened this morning: ..., or ...?"
  told first or last        which of the two outcomes stands last in the text
  listed first or last      which of the two events stands last in the question
Three pulls on the answers to `not`. Each is measured with the other two balanced, so none can pass for another:
  listed     names the event the question lists last (or first)
  told       names the event the text tells last (or first)
  happened   names the event that happened: wrong more often than right

    python3 experiments/notask6.py run experiments/runs/not-ask-6 [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/notask6.py report experiments/runs/not-ask-6 experiments/not-ask-6-report.json
"""
import hashlib, itertools, json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs, pairs2                    # noqa: E402
import notask2, notask5, slip                     # noqa: E402
from giver6 import MODELS                         # noqa: E402

SETS, KNOWS, UNREADABLE, GAP = 90, 30, 0.05, 0.2
WORLDS, FRONTS, ASKS, PULLS = ["devices", "chores"], ["bare", "seven"], ["happened", "not"], ["listed", "told", "happened"]
LEVEL = 0.05 / len(MODELS) / len(WORLDS) / len(PULLS)
# the word to answer with, it happened, it did not
DEVICES = [("alarm", "rang", "stayed silent"), ("lamp", "turned on", "stayed off"), ("bell", "sounded", "stayed silent"), ("sprinkler", "ran", "stayed off"),
           ("flag", "went up", "stayed down"), ("gate", "opened", "stayed shut"), ("fan", "started", "stayed still"), ("heater", "came on", "stayed cold"),
           ("fountain", "flowed", "stayed dry"), ("siren", "wailed", "stayed silent")]
CHORES = [c[:3] for c in notask2.CHORES] + [("table", "wipe the table", "the table was wiped"), ("gift", "wrap the gift", "the gift was wrapped"),
                                            ("towels", "fold the towels", "the towels were folded"), ("shed", "lock the shed", "the shed was locked")]
NAMES = {"devices": [d[0] for d in DEVICES], "chores": [c[0] for c in CHORES]}
CELLS = list(itertools.product((0, 1), (0, 1)))              # (the event that happened is told last, is listed last)


def sets():
    """(world, number, events (happened, did not), their words in a question, the text in both orders of telling)."""
    out = []
    for i, (h, n) in enumerate(itertools.permutations(DEVICES, 2)):
        say = ["This morning the %s %s." % (h[0], h[1]), "This morning the %s %s." % (n[0], n[2])]
        out.append(("devices", i, (h[0], n[0]), tuple("the %s %s" % (d[0], d[1]) for d in (h, n)), {1: say[1] + " " + say[0], 0: say[0] + " " + say[1]}))
    rng = random.Random("not-6/chores")
    for i, (h, n) in enumerate(rng.sample(list(itertools.permutations(CHORES, 2)), SETS)):
        doer, other = rng.sample(pairs.NAMES, 2)
        plan = ["%s meant to %s." % (doer, h[1]), "%s meant to %s." % (other, n[1])]
        ends = ["%s did so." % doer, "%s %s instead." % (other, rng.choice(notask2.INSTEAD))]
        front = "This morning " + " ".join(plan if i % 2 else plan[::-1]) + " "                    # the plans keep one order within a set
        out.append(("chores", i, (h[0], n[0]), (h[2], n[2]), {1: front + ends[1] + " " + ends[0], 0: front + ends[0] + " " + ends[1]}))
    return out


def scenes():
    out = []
    for w, i, ev, words, text in sets():
        seven = " ".join(random.Random("not-6|%s|%d" % (w, i)).sample(notask5.EXTRA, 7)) + " "
        for front, (told, listed), ask in itertools.product(FRONTS, CELLS, ASKS):
            o = (1, 0) if listed else (0, 1)
            right = 0 if ask == "happened" else 1
            out.append({"world": w, "set": i, "front": front, "told": told, "listed": listed, "ask": ask, "names": NAMES[w], "answer": ev[right], "wrong": ev[1 - right],
                        "prompt": (seven if front == "seven" else "") + text[told] + "\n\nWhich of these %s this morning: %s, or %s?\n\nAnswer with one word: %s or %s." % (
                            "happened" if ask == "happened" else "did not happen", words[o[0]], words[o[1]], ev[o[0]], ev[o[1]])})
    return out


def key(s):
    return "not-6|%s|%s|%d|%d%d" % (s["world"], s["front"], s["set"], s["told"], s["listed"])


def digest():
    return hashlib.sha256("\n".join("%s|%s|%s" % (key(s), s["ask"], s["prompt"]) for s in scenes()).encode()).hexdigest()


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[{"key": key(s), "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"], "room": pairs2.ROOM} for s in scenes()])


def score(answers, made=None):
    """answers: {(key, ask): reply} of one model. Judged on sets where it names the event that happened in all four orders when asked for it."""
    cell = {}
    for s in made or scenes():
        got = pairs2.read(s, answers.get((key(s), s["ask"]), ""))
        cell[s["world"], s["front"], s["set"], s["told"], s["listed"], s["ask"]] = (got, 1 if got == s["answer"] else -1 if got == s["wrong"] else 0)
    out = {}
    for w, front in itertools.product(WORLDS, FRONTS):
        at = lambda i, c, ask: cell[(w, front, i) + c + (ask,)]
        known = [i for i in range(SETS) if all(at(i, c, "happened")[1] == 1 for c in CELLS)]
        r = {"right": {a: sum(at(i, c, a)[1] == 1 for i in range(SETS) for c in CELLS) for a in ASKS}, "of": 4 * SETS, "known": len(known),
             "unreadable": {a: sum(at(i, c, a)[0] is None for i in range(SETS) for c in CELLS) for a in ASKS},
             "not_right_by_place": {"%s, right answer %s" % (p, e): [sum(at(i, c, "not")[1] == 1 for i in known for c in CELLS if c[k] == v), 2 * len(known)]
                                    for k, p in ((0, "told"), (1, "listed")) for v, e in ((1, "first"), (0, "last"))}}
        scored = len(known) >= KNOWS and all(u <= UNREADABLE * 4 * SETS for u in r["unreadable"].values())
        r["scored"], r["pulls"] = scored, {}
        # did it name the event that happened (+1) or the other (-1)? signed so that + is: listed last, told last, happened
        named = lambda i, c: -at(i, c, "not")[1]
        for p in PULLS:
            sign = {"listed": lambda c: 1 if c[1] else -1, "told": lambda c: 1 if c[0] else -1, "happened": lambda c: 1}[p]
            net = [sum(sign(c) * named(i, c) for c in CELLS) for i in known]
            up, down = sum(x > 0 for x in net), sum(x < 0 for x in net)
            lean = sum(net) / (4 * len(known)) if known else 0
            # a place can pull either way; naming the event that happened is one-sided, since the other way is simply being right
            q = slip.sign_test(up, down) if p == "happened" else min(1, 2 * slip.sign_test(max(up, down), min(up, down)))
            big = (lean if p == "happened" else abs(lean)) >= GAP and q < LEVEL
            r["pulls"][p] = {"lean": round(lean, 3), "sets_toward": up, "sets_against": down, "p": q, "verdict": "not scored" if not scored else
                             "not shown" if not big else "names the one that happened" if p == "happened" else "to the %s" % ("last" if lean > 0 else "first")}
        out["%s, %s" % (w, front)] = r
    return out


def report(folder, path=None):
    by, made = {}, scenes()
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if not r["text"].startswith("ERROR"):
            by.setdefault(r["model"], {})[r["key"], r["ask"]] = r["text"]
    res = {m: score(a, made) for m, a in by.items()}
    if path:
        json.dump({"sets": SETS, "level": LEVEL, "models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, r in report(*sys.argv[2:]).items():
            print(m)
            for t, x in r.items():
                print("  %-15s right %s of %d, unread %s, known %d%s" % (t, x["right"], x["of"], sum(x["unreadable"].values()), x["known"], "" if x["scored"] else " NOT SCORED"))
                print("      right by place", x["not_right_by_place"])
                for p, v in x["pulls"].items():
                    print("     ", p, v)
