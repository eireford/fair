"""giver-4: is it what the extra sentence says, or where it stands?

giver-3: at the low reasoning setting gpt-oss-20b stops its working at the person it is asked about, in 56 of 100 stories when "Nia had the cup."
comes after the hand-offs and in 8 when nothing does. Here 100 fresh stories are each told four ways, always asked about the last giver (No):
  plain          nothing added
  owner after    "Nia had the cup." after the hand-offs, as before
  owner before   the same sentence before the first hand-off
  neutral after  a sentence about nobody ("The kettle was cold.") after the hand-offs

    python3 experiments/giver4.py run experiments/giver4-gpt-oss.json
    python3 experiments/giver4.py report experiments/giver4-gpt-oss.json
"""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import giver2, slip                         # noqa: E402

STORIES, DEPTH = 100, 8
TELLINGS = ["plain", "owner after", "owner before", "neutral after"]
TESTS = [("owner before", "plain"), ("neutral after", "plain"), ("owner after", "neutral after")]


def scenes():
    out = []
    for i in range(STORIES):
        rng = random.Random("giver-4/%d" % i)
        thing, other = rng.sample(pairs.THINGS, 2)
        names, neutral = rng.sample(pairs.NAMES, DEPTH + 2), rng.choice(pairs.NEUTRAL)
        facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": names[:-1], "q": DEPTH - 1, "neg": False}, 0)
        owner = "%s had the %s." % (names[-1], other)
        told = {"plain": facts, "owner after": facts + [owner], "owner before": [owner] + facts, "neutral after": facts + [neutral]}
        for t in TELLINGS:
            out.append({"key": "giver-4|%d|%s" % (i, t), "story": i, "telling": t, "effort": "low", "has_it": names[DEPTH], "answer": answer,
                        "prompt": pairs.scene(told[t], question, answer)["prompt"]})
    return out


def score(rows):
    right = {(r["story"], r["telling"]): None if r["read"] is None else r["read"] == r["answer"] for r in rows}
    out = {"unreadable": sum(v is None for v in right.values()),
           "wrong": {t: sum(right.get((i, t)) is False for i in range(STORIES)) for t in TELLINGS}, "tests": {}}
    for a, b in TESTS:
        both = [i for i in range(STORIES) if right.get((i, a)) is not None and right.get((i, b)) is not None]
        worse, better = (sum(right[i, x] < right[i, y] for i in both) for x, y in ((a, b), (b, a)))
        p = slip.sign_test(worse, better)
        out["tests"]["%s, more than %s" % (a, b)] = {"worse": worse, "better": better, "p": p, "passes": p < 0.05 / len(TESTS)}
    wrong = [r for r in rows if r["read"] not in (None, r["answer"])]
    out["wrong_and_holder_not_named"] = "%d of %d" % (sum(not re.search(r"\b%s\b" % r["has_it"], r.get("reasoning", "")) for r in wrong), len(wrong))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        giver2.run(sys.argv[2], scenes())
    print(json.dumps(score(json.load(open(sys.argv[2]))["responses"]), indent=1))
