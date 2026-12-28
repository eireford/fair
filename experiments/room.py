"""room-1: does room to reason fix shuffled order chains, or was it never the one-word format?

Eight "X is taller than Y." facts in a random order; asked about two people inside the chain. With one word demanded,
five of six local models fall to 51-67% right (shortcut-1; Gemma 4 12B gets 88%). The same 48 scenes, three ways, two responses each:

  word     one word, as before
  write    work it out step by step, then a last line "Answer: Yes" or "Answer: No"
  filler   describe a quiet street in five sentences first, then the same last line (the control: room, but not for
           the question)

    python3 experiments/room.py report experiments/runs/room experiments/room-report.json      (asked by the testing loop)
"""
import json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import find, hunt, shortcut                 # noqa: E402

DEPTH, REPS, ROOM = 8, 2, 700
GAIN, OVER_FILLER = 0.2, 0.1
LAST = ' Then finish with one last line: "Answer: Yes" or "Answer: No".'
ASK = {"word": pairs.ASK, "write": "\n\nWork it out step by step." + LAST, "filler": "\n\nFirst describe a quiet street in five sentences." + LAST}


def jobs():
    out = []
    for s in shortcut.scenes():
        if (s["world"], s["condition"], s["depth"]) == ("order", "shuffled", DEPTH):
            assert s["prompt"].endswith(pairs.ASK)
            for how, tail in ASK.items():
                out += [{"key": "%s|%s" % (s["key"], how), "variant": 0, "ask": "q", "rep": r, "how": how, "answer": s["answer"], "scene": s["key"],
                         "user": s["prompt"][:-len(pairs.ASK)] + tail, "room": 8 if how == "word" else ROOM} for r in range(REPS)]
    return out


def more(folder):
    """room-2: the step-by-step format again with room for 2,500 tokens, for the two models room-1 cut off most."""
    os.makedirs(folder, exist_ok=True)
    for m in ("granite4.2:8b", "qwen3.5:9b"):
        find.run(os.path.join(folder, "answers.jsonl"), m, alljobs=[dict(j, room=2500) for j in jobs() if j["how"] == "write"])
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M")}, open(os.path.join(folder, "done.json"), "w"))


def read(how, text):
    if how == "word":
        return hunt.parse(text)
    found = re.findall(r"answer\W{0,6}(yes|no)\b", text.lower())
    return found[-1].capitalize() if found else None                        # no last line, or cut off: unreadable, counted as not right


def run(folder, *models):
    os.makedirs(folder, exist_ok=True)
    for m in models or find.MODELS:
        find.run(os.path.join(folder, "answers.jsonl"), m, alljobs=jobs())
    json.dump({"when": time.strftime("%Y-%m-%d %H:%M")}, open(os.path.join(folder, "done.json"), "w"))


def report(folder, out=None):
    js = {(j["key"], j["rep"]): j for j in jobs()}
    res = {}
    for r in map(json.loads, open(os.path.join(folder, "answers.jsonl"))):
        if r["text"].startswith("ERROR"):
            continue
        j = js[r["key"], r["rep"]]
        c = res.setdefault(r["model"], {}).setdefault(j["how"], {"right": 0, "of": 0, "unreadable": 0, "said_yes": 0})
        got = read(j["how"], r["text"])
        c["right"] += got == j["answer"]
        c["of"] += 1
        c["unreadable"] += got is None
        c["said_yes"] += got == "Yes"
    for m, c in res.items():
        if len(c) == len(ASK) and all(x["of"] == len(js) // len(ASK) for x in c.values()):
            share = {k: x["right"] / x["of"] for k, x in c.items()}
            c["room_helps"] = share["write"] - share["word"] >= GAIN and share["write"] - share["filler"] >= OVER_FILLER
    if out:
        json.dump({"thresholds": {"gain": GAIN, "over_filler": OVER_FILLER, "tokens": ROOM}, "models": res}, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    for m, c in report(*sys.argv[2:]).items():
        print(m, c)
