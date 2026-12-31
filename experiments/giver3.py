"""giver-3: does gpt-oss-20b stop tracing at the person it is asked about, or does it only lose the last hand-off?

In giver-2, at the low reasoning setting, 52 of 100 answers about the last giver were wrong, and in every one the written reasoning listed all the
hand-offs but the last. Two readings fit: it stops when it reaches the person asked about, or it drops the final hand-off. They differ on
people who gave the thing away earlier. 100 fresh stories of eight hand-offs, low setting, each told plain and with a bystander sentence, asked about:
  last      gave it away in the last hand-off
  second    gave it away in the hand-off before that
  fourth    gave it away in the fourth
The right answer is always No, and giver-2 already has the holder (Yes) at this setting: 98 of 100.

    python3 experiments/giver3.py run experiments/giver3-gpt-oss.json
    python3 experiments/giver3.py report experiments/giver3-gpt-oss.json
"""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import giver2, slip                         # noqa: E402

STORIES, DEPTH, TELLINGS = 100, 8, ["plain", "bystander"]
PEOPLE = {"last": DEPTH - 1, "second": DEPTH - 2, "fourth": 3}


def scenes():
    out = []
    for i in range(STORIES):
        rng = random.Random("giver-3/%d" % i)
        thing, other = rng.sample(pairs.THINGS, 2)
        names = rng.sample(pairs.NAMES, DEPTH + 2)
        for t in TELLINGS:
            for who, q in PEOPLE.items():
                facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": names[:-1], "q": q, "neg": False}, 0)
                extra = ["%s had the %s." % (names[-1], other)] if t == "bystander" else []
                out.append({"key": "giver-3|%d|%s|%s" % (i, t, who), "story": i, "telling": t, "who": who, "effort": "low", "has_it": names[DEPTH],
                            "after": names[q + 1], "answer": answer, "prompt": pairs.scene(facts + extra, question, answer)["prompt"]})
    return out


def score(rows):
    right = {(r["story"], r["telling"], r["who"]): None if r["read"] is None else r["read"] == r["answer"] for r in rows}

    def compare(a, b):
        both = [i for i in range(STORIES) if right.get((i,) + a) is not None and right.get((i,) + b) is not None]
        worse, better = (sum(right[(i,) + x] < right[(i,) + y] for i in both) for x, y in ((a, b), (b, a)))
        p = slip.sign_test(worse, better)
        return {"worse": worse, "better": better, "p": p, "passes": p < 0.05}

    named = lambda name, r: bool(re.search(r"\b%s\b" % name, r.get("reasoning", "")))
    wrong = [r for r in rows if r["read"] not in (None, r["answer"])]
    return {"unreadable": sum(v is None for v in right.values()),
            "wrong": {t: {w: sum(right.get((i, t, w)) is False for i in range(STORIES)) for w in PEOPLE} for t in TELLINGS},
            "last_against_second": compare(("bystander", "last"), ("bystander", "second")),
            "bystander_against_plain": compare(("bystander", "last"), ("plain", "last")),
            "wrong_and_next_receiver_not_named": {w: "%d of %d" % (sum(not named(r["after"], r) for r in wrong if r["who"] == w), sum(r["who"] == w for r in wrong)) for w in PEOPLE}}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        giver2.run(sys.argv[2], scenes())
    print(json.dumps(score(json.load(open(sys.argv[2]))["responses"]), indent=1))
