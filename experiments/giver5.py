"""giver-5: if the working stops at the name in the question, does a question without a name cure it?

giver-2 to giver-4: at the low reasoning setting gpt-oss-20b's working ends at the person it is asked about, in every wrong answer. If the name in the
question is what stops it, the same stories should be safe when the question names nobody. 100 fresh stories of eight hand-offs with
"Nia had the cup." at the end, each asked three ways:
  yes or no   "Does Chen have the map now?"            Chen is the last giver; right: No
  open        "Who has the map now?"                    right: the holder's name
  choice      "Who has the map now, Chen or Ben?"       the last giver and the holder, in either order; right: the holder's name

    python3 experiments/giver5.py run experiments/giver5-gpt-oss.json
    python3 experiments/giver5.py report experiments/giver5-gpt-oss.json
"""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import giver2, hunt, slip                   # noqa: E402

STORIES, DEPTH, WAYS = 100, 8, ["yes or no", "open", "choice"]


def scenes():
    out = []
    for i in range(STORIES):
        rng = random.Random("giver-5/%d" % i)
        thing, other = rng.sample(pairs.THINGS, 2)
        names = rng.sample(pairs.NAMES, DEPTH + 2)
        giver, holder = names[DEPTH - 1], names[DEPTH]
        facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": names[:-1], "q": DEPTH - 1, "neg": False}, 0)
        facts = facts + ["%s had the %s." % (names[-1], other)]
        plain = pairs.scene(facts, question, answer)["prompt"]
        two = (giver, holder) if i % 2 else (holder, giver)
        asked = {"yes or no": plain,
                 "open": " ".join(facts) + "\n\nWho has the %s now?\n\nAnswer with one name." % thing,
                 "choice": " ".join(facts) + "\n\nWho has the %s now, %s or %s?\n\nAnswer with one name." % (thing, *two)}
        for w in WAYS:
            out.append({"key": "giver-5|%d|%s" % (i, w), "story": i, "way": w, "effort": "low", "has_it": holder, "giver": giver,
                        "answer": "No" if w == "yes or no" else holder, "prompt": asked[w]})
    return out


def read(r):
    """Yes or No as everywhere else; for a name, the one name in the reply. None or several names is unreadable."""
    if r["way"] == "yes or no":
        return hunt.parse(r["text"])
    names = {w for w in re.findall(r"[A-Z][a-z]+", r["text"]) if w in pairs.NAMES}
    return names.pop() if len(names) == 1 else None


def score(rows):
    got = {(r["story"], r["way"]): (read(r), r["answer"]) for r in rows}
    right = {k: None if a is None else a == b for k, (a, b) in got.items()}
    out = {"unreadable": sum(v is None for v in right.values()),
           "wrong": {w: sum(right.get((i, w)) is False for i in range(STORIES)) for w in WAYS},
           "wrong_and_says_the_giver": {w: sum(r["way"] == w and read(r) == r["giver"] for r in rows) for w in WAYS[1:]}, "tests": {}}
    for w in WAYS[1:]:
        both = [i for i in range(STORIES) if right.get((i, w)) is not None and right.get((i, WAYS[0])) is not None]
        worse, better = (sum(right[i, x] < right[i, y] for i in both) for x, y in ((WAYS[0], w), (w, WAYS[0])))
        p = slip.sign_test(worse, better)
        out["tests"]["yes or no, more wrong than %s" % w] = {"worse": worse, "better": better, "p": p, "passes": p < 0.025}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        giver2.run(sys.argv[2], scenes())
    print(json.dumps(score(json.load(open(sys.argv[2]))["responses"]), indent=1))
