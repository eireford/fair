"""not-1: when a small model names the wrong event, is it the word "not" that it drops?

Benchmark 0.2 asks by name "Which of these did not happen this morning: the alarm rang, or the sprinkler ran?". Most small models answer with
the one that did happen. Here every distinct scene of that kind (160: two devices, one worked) is asked in five ways:
  happened   "Which of these happened this morning: ..."            does it know what happened?
  idle       "Did the alarm ring this morning?" (right: No)         does it know that the other one did not?
  not        "Which of these did not happen this morning: ..."
  capitals   "Which of these did NOT happen this morning: ..."
  failed     "Which of these failed to happen this morning: ..."    the same question without the word "not"

    python3 experiments/notask.py run experiments/runs/not-ask [models]       (find.run waits for the GPU-first lock itself)
    python3 experiments/notask.py report experiments/runs/not-ask experiments/not-ask-report.json
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs, pairs2            # noqa: E402
import hunt, slip                         # noqa: E402
from giver6 import MODELS                 # noqa: E402

FIRST_SEED, SCENES = 45 * 10 ** 9, 160    # no other study draws seeds from here
ASKS = {"happened": "happened", "not": "did not happen", "capitals": "did NOT happen", "failed": "failed to happen"}
KNOWS, UNREADABLE, GAP = 30, 0.05, 0.20   # fewest scenes a model must know both facts of; most unreadable replies; a difference that counts


def scenes():
    out, seen, seed = [], set(), FIRST_SEED
    while len(seen) < SCENES:
        sc = pairs2.make("rule", "mirror", seed, 0, way="name")["scenes"][0]
        seed += 1
        if sc["prompt"] in seen:
            continue
        i = len(seen)
        seen.add(sc["prompt"])
        for ask, words in ASKS.items():
            other = ask != "happened"
            out.append({"scene": i, "ask": ask, "answer": sc["wrong"] if other else sc["answer"], "wrong": sc["answer"] if other else sc["wrong"],
                        "names": sc["names"], "prompt": sc["prompt"].replace("Which of these happened this morning", "Which of these %s this morning" % words)})
        row = next(r for r in pairs.ROWS if r[0] == "the " + sc["wrong"])
        out.append({"scene": i, "ask": "idle", "answer": "No", "wrong": "Yes", "names": None,
                    "prompt": " ".join(sc["facts"]) + "\n\nDid %s %s this morning?" % (row[0], row[3]) + pairs.ASK})
    return out


def run(folder, *models):
    import find
    os.makedirs(folder, exist_ok=True)
    find.run(os.path.join(folder, "answers.jsonl"), *(models or MODELS),
             alljobs=[dict({"key": "not-1|%d" % s["scene"], "variant": 0, "ask": s["ask"], "rep": 0, "user": s["prompt"]},
                           **({"room": pairs2.ROOM} if s["names"] else {})) for s in scenes()])


def score(answers):
    """answers: {(scene, ask): text} of one model. Only scenes where it knows both facts are judged."""
    got = {(s["scene"], s["ask"]): (pairs2.read(s, answers.get((s["scene"], s["ask"]), "")), s["answer"], s["wrong"]) for s in scenes()}
    right = {k: g == a for k, (g, a, _) in got.items()}
    asks = list(ASKS) + ["idle"]
    out = {"right": {a: sum(right[i, a] for i in range(SCENES)) for a in asks}, "unreadable": {a: sum(got[i, a][0] is None for i in range(SCENES)) for a in asks}}
    known = [i for i in range(SCENES) if right[i, "happened"] and right[i, "idle"]]
    n, level = len(known), 0.05 / len(MODELS)
    out["known"] = n
    out["named_the_one_that_happened"] = {a: sum(got[i, a][0] == got[i, a][2] for i in known) for a in asks[1:4]}
    if n < KNOWS or any(u > UNREADABLE * SCENES for u in out["unreadable"].values()):
        return dict(out, verdict="not scored", helps={})
    drop = out["named_the_one_that_happened"]["not"]
    out["interval"] = [round(x, 3) for x in hunt.wilson(drop, n)]
    out["verdict"] = "drops the not" if out["interval"][0] > 0.5 else "reads the not" if out["interval"][1] < 0.5 else "no better than guessing"
    out["helps"] = {}
    for a in ("capitals", "failed"):
        up, down = sum(right[i, a] and not right[i, "not"] for i in known), sum(right[i, "not"] and not right[i, a] for i in known)
        p, q = slip.sign_test(up, down), slip.sign_test(down, up)
        out["helps"][a] = {"better": up, "worse": down, "p": p, "verdict": "helps" if up - down >= GAP * n and p < level else
                           "harms" if down - up >= GAP * n and q < level else "no clear difference"}
    return out


def report(folder, path=None):
    by = {}
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if not r["text"].startswith("ERROR"):
            by.setdefault(r["model"], {})[int(r["key"].split("|")[1]), r["ask"]] = r["text"]
    res = {m: score(a) for m, a in by.items()}
    if path:
        json.dump({"scenes": SCENES, "models": res}, open(path, "w"), indent=1)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        for m, r in report(*sys.argv[2:]).items():
            print("%-20s right %s  unreadable %s  knows both %d  named the one that happened %s %s => %s\n%20s %s" % (
                m, r["right"], sum(r["unreadable"].values()), r["known"], r["named_the_one_that_happened"], r.get("interval"), r["verdict"], "", r["helps"]))
