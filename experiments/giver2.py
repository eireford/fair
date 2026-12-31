"""giver-2: does more reasoning stop gpt-oss-20b from saying the last giver still has the thing?

giver-1 confirmed the failure: with a sentence about somebody else after eight hand-offs, 8 of 80 answers about the last giver were wrong and none
of 80 about an earlier giver. This model lets the person asking set how much it reasons (low, medium, high; medium is the default and is what
giver-1 used) and its reasoning can be read. So: 100 fresh stories, all with the bystander sentence, asked about the last giver and the holder at
each of the three settings. The reasoning is kept in the file.

    python3 experiments/giver2.py run experiments/giver2-gpt-oss.json
    python3 experiments/giver2.py report experiments/giver2-gpt-oss.json
    python3 experiments/giver2.py misses experiments/giver2-gpt-oss.json      the reasoning behind each wrong answer
"""
import json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import compare, hunt, slip                  # noqa: E402

MODEL, SYSTEM, ROOM = "gpt-oss:20b", "Answer the question.", 12000
STORIES, DEPTH = 100, 8
EFFORTS, PEOPLE = ["low", "medium", "high"], {"holder": DEPTH, "giver": DEPTH - 1}


def scenes():
    out = []
    for i in range(STORIES):
        rng = random.Random("giver-2/%d" % i)
        thing, other = rng.sample(pairs.THINGS, 2)
        names = rng.sample(pairs.NAMES, DEPTH + 2)
        for who, q in PEOPLE.items():
            facts, question, answer = pairs.text({"world": "holds", "thing": thing, "people": names[:-1], "q": q, "neg": False}, 0)
            prompt = pairs.scene(facts + ["%s had the %s." % (names[-1], other)], question, answer)["prompt"]
            out += [{"key": "giver-2|%d|%s|%s" % (i, e, who), "story": i, "effort": e, "who": who, "has_it": names[DEPTH], "answer": answer, "prompt": prompt} for e in EFFORTS]
    return out


def ask(s):
    body = {"model": MODEL, "stream": False, "think": s["effort"], "options": {"num_predict": ROOM, "num_ctx": ROOM + 4096},
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": s["prompt"]}]}
    p = subprocess.run([compare.CURL, "-s", "-m", "3000", "http://localhost:11434/api/chat", "-d", "@-"], input=json.dumps(body),
                       capture_output=True, text=True, cwd=compare.WINDIR)
    d = json.loads(p.stdout)
    text = d["message"]["content"].strip() if d["done_reason"] == "stop" else "[...]"
    return dict(s, text=text, read=hunt.parse(text), reasoning=d["message"].get("thinking", ""), tokens=d["eval_count"])


def run(path, wanted=None):
    rows = json.load(open(path))["responses"] if os.path.exists(path) else []
    done = {r["key"] for r in rows}
    todo = [s for s in wanted or scenes() if s["key"] not in done]
    with ThreadPoolExecutor(2) as pool:
        for n in range(0, len(todo), 20):
            rows += pool.map(ask, todo[n:n + 20])
            json.dump({"model": MODEL, "when": time.strftime("%Y-%m-%d"), "system_prompt": SYSTEM,
                       "note": "a short run; behaviour only; not part of the dataset's tables", "responses": rows}, open(path, "w"), indent=1)


def compare_efforts(right, a, b):
    """Stories where the answer about the last giver is wrong at effort a and right at effort b, and the reverse. Unreadable leaves the story out."""
    both = [i for i in range(STORIES) if right.get((i, a, "giver")) is not None and right.get((i, b, "giver")) is not None]
    worse = sum(not right[i, a, "giver"] and right[i, b, "giver"] for i in both)
    better = sum(right[i, a, "giver"] and not right[i, b, "giver"] for i in both)
    base = all(sum(right.get((i, e, "holder")) is True for i in range(STORIES)) >= 0.8 * STORIES for e in (a, b))
    p = slip.sign_test(worse, better)
    return {"worse": worse, "better": better, "p": p, "base_ok": base, "passes": base and p < 0.05}


def score(rows):
    right = {(r["story"], r["effort"], r["who"]): None if r["read"] is None else r["read"] == r["answer"] for r in rows}
    return {"unreadable": sum(v is None for v in right.values()),
            "right": {e: {w: sum(right.get((i, e, w)) is True for i in range(STORIES)) for w in PEOPLE} for e in EFFORTS},
            "mean_tokens": {e: round(sum(r.get("tokens", 0) for r in rows if r["effort"] == e) / max(1, sum(r["effort"] == e for r in rows))) for e in EFFORTS},
            "low_against_high": compare_efforts(right, "low", "high"),
            "low_against_medium": compare_efforts(right, "low", "medium"), "medium_against_high": compare_efforts(right, "medium", "high")}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    rows = json.load(open(sys.argv[2]))["responses"]
    if sys.argv[1] == "misses":
        for r in rows:
            if r["read"] != r["answer"]:
                print("%s | %s\n   right %s, said %r; %s has it\n   %s\n" % (r["key"], r["prompt"].split("\n")[2], r["answer"], r["text"], r["has_it"], r["reasoning"]))
    else:
        print(json.dumps(score(rows), indent=1))
