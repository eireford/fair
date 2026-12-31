"""giver-1: does gpt-oss-20b say that whoever just gave the thing away still has it?

frontier-gpt-oss-1 got 172 of 174 scenes right. Both misses were the same kind: eight hand-offs, then one sentence about somebody else, and a
question about the last giver. Two misses are a lead. This asks the same kind of question on fresh scenes, with two comparisons fixed beforehand.

Each of 80 new stories (nine people, eight hand-offs) is told twice: as it is (plain), and with "Nia had the cup." after it (bystander). Each
telling is asked about three people, in separate requests:
  holder    has it now (Yes)
  giver     gave it away in the last hand-off (No)
  earlier   gave it away in the fourth hand-off (No): just as wrong an answer, but not the last giver

    HOSTED_MODEL=ollama:gpt-oss:20b python3 experiments/giver.py run experiments/giver-gpt-oss.json
    python3 experiments/giver.py report experiments/giver-gpt-oss.json
    python3 experiments/giver.py sample
"""
import json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402
import frontier, hunt, slip       # noqa: E402

STORIES, DEPTH = 80, 8
TELLINGS = ["plain", "bystander"]
PEOPLE = {"holder": DEPTH, "giver": DEPTH - 1, "earlier": DEPTH // 2 - 1}


def scenes():
    out = []
    for i in range(STORIES):
        rng = random.Random("giver-1/%d" % i)
        thing, other = rng.sample(pairs.THINGS, 2)
        names = rng.sample(pairs.NAMES, DEPTH + 2)
        for telling in TELLINGS:
            for who, q in PEOPLE.items():
                facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": names[:-1], "q": q, "neg": False}, 0)
                if telling == "bystander":
                    facts = facts + ["%s had the %s." % (names[-1], other)]
                assert answer == ("Yes" if who == "holder" else "No")
                out.append({"key": "giver-1|%d|%s|%s" % (i, telling, who), "story": i, "telling": telling, "who": who, "answer": answer,
                            "prompt": pairs.scene(facts, question, answer)["prompt"]})
    return out


def run(path):
    rows = frontier.earlier(path)
    done = {r["key"] for r in rows}
    for n, (s, text) in enumerate(frontier.ask_all([s for s in scenes() if s["key"] not in done])):
        rows.append(dict(s, text=text, read=hunt.parse(text)))
        if n % 10 == 9 or len(rows) == len(scenes()):
            json.dump({"model": frontier.MODEL, "when": time.strftime("%Y-%m-%d"), "system_prompt": frontier.SYSTEM,
                       "note": "a short run; behaviour only; not part of the dataset's tables", "responses": rows}, open(path, "w"), indent=1)


def compare(right, a, b):
    """Stories wrong on a and right on b, the reverse, and the one-sided sign test. An unreadable reply (None) leaves the story out."""
    both = [i for i in range(STORIES) if right.get((i,) + a) is not None and right.get((i,) + b) is not None]
    worse = sum(not right[(i,) + a] and right[(i,) + b] for i in both)
    better = sum(right[(i,) + a] and not right[(i,) + b] for i in both)
    p = slip.sign_test(worse, better)
    return {"worse": worse, "better": better, "p": p, "passes": p < 0.05}


def score(rows):
    right = {(r["story"], r["telling"], r["who"]): None if r["read"] is None else r["read"] == r["answer"] for r in rows}
    out = {"unreadable": sum(v is None for v in right.values()), "right": {}, "giver_against_earlier": {}}
    for t in TELLINGS:
        out["right"][t] = {w: sum(right.get((i, t, w)) is True for i in range(STORIES)) for w in PEOPLE}
        c = compare(right, (t, "giver"), (t, "earlier"))
        c["base_ok"] = out["right"][t]["holder"] >= 0.8 * STORIES
        c["passes"] = c["passes"] and c["base_ok"]
        out["giver_against_earlier"][t] = c
    out["bystander_against_plain"] = compare(right, ("bystander", "giver"), ("plain", "giver"))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    if sys.argv[1] == "sample":
        for s in scenes()[:6]:
            print(s["telling"], s["who"], "|", s["prompt"].replace("\n", " / "), "=>", s["answer"])
    else:
        print(json.dumps(score(json.load(open(sys.argv[2]))["responses"]), indent=1))
