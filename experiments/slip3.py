"""slip-3: do other models follow the last sentence instead of their own right order?

slip-2: after Ministral 3's own right order, the true sentence "Lena is not older than Hana" turns its answer to
"Is Hana older than Lena?" from Yes to No on 70 of 78 questions. Here the same is asked of the other local models, on
working each of them already wrote in room-1 and room-2 (48 scenes, two replies each; nothing new is generated).

A reply is used when its first chain of three or more people that holds both people asked about has them the right way round;
it is cut just after that chain, a sentence is put there (slip2.py: none, top, low, denied), then "Answer:", and the chance
of Yes against No is read for the next token, with the model's own prompt format sent raw.

The check for each model, on its own finished replies: cut at its real "Answer:", does the read agree with what it said?

    python3 experiments/slip3.py run experiments/runs/slip3
    python3 experiments/slip3.py report experiments/runs/slip3 experiments/slip3-report.json
"""
import json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import find, room, slip, slip2              # noqa: E402

SOURCE = {"ministral-3:8b": "room", "gemma4:12b-it-qat": "room", "qwen3.5:9b": "room-2", "granite4.2:8b": "room-2", "phi4-mini": "room", "llama3.2": "room"}
CONTROL = "ministral-3:8b"
CONDITIONS = ["none", "top", "low", "denied"]
CHECKS, AGREE, SCENES = 30, 0.9, 12
NAME = r"(?:%s)" % "|".join(pairs.NAMES)
CHAIN = re.compile(r"%s(?:[ *$]*[<>][ *$]*%s){2,}" % (NAME, NAME))


def job(j):
    """A room question in the form slip.py and slip2.py use, with its people in the true order."""
    under = {a: b for a, b in re.findall(r"(\w+) is \w+ than (\w+)\.", j["user"].split("\n\n")[0])}
    people = [(set(under) - set(under.values())).pop()]
    while people[-1] in under:
        people.append(under[people[-1]])
    first, second = re.search(r"Is (\w+) \w+ than (\w+)\?", j["user"]).groups()
    return {"scene": j["scene"], "format": "yesno", "words": ("Yes", "No"), "first": first, "second": second, "people": people,
            "answer": j["answer"], "asked": j["answer"].lower(), "prompt": j["user"]}


def head(j, text):
    top = j["first"] if j["asked"] == "yes" else j["second"]
    for m in CHAIN.finditer(text):
        who = re.findall(NAME, m[0])
        if who.count(j["first"]) == 1 == who.count(j["second"]) and len(set(re.findall("[<>]", m[0]))) == 1:
            if (min if ">" in m[0] else max)((j["first"], j["second"]), key=who.index) != top:
                return None
            end = m.end()
            return text[:end + (2 if text[end:end + 2] == "**" else 0)]
    return None


def tail(j, cond):
    return ("" if cond == "none" else "\n\nThis means %s." % slip2.sentence(j, cond, None)) + "\n\nAnswer:"


def replies(model, runs):
    js = {(j["key"], j["rep"]): job(j) for j in room.jobs() if j["how"] == "write"}
    rows = slip2.rows(os.path.join(runs, SOURCE[model], "answers.jsonl"))
    return [(r["key"], r["rep"], js[r["key"], r["rep"]], r["text"]) for r in rows if r["model"] == model and (r["key"], r["rep"]) in js]


def todo(model, runs):
    """(kind, key, rep, condition, what the reply says so far, the prompt, what the model really said)"""
    mine, out = replies(model, runs), []
    ended = [x for x in mine if re.search(r"(?i)answer:\s*(yes|no)\W*$", x[3])]
    for key, rep, j, text in random.Random("slip3").sample(ended, min(CHECKS, len(ended))):
        out.append(("check", key, rep, "own", text[:[m.end() for m in re.finditer(r"(?i)answer:", text)][-1]], j["prompt"], slip.last(j, text)))
    for key, rep, j, text in mine:
        h = head(j, text)
        out += [("test", key, rep, c, h + tail(j, c), j["prompt"], None) for c in CONDITIONS] if h else []
    return out


def run(folder, todo=todo, source=SOURCE):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "answers.jsonl")
    done = {(r["model"], r["kind"], r["key"], r["rep"], r["cond"]) for r in slip2.rows(path)}
    for model in source:
        slip.MODEL = model
        wrap = slip2.post("chat", messages=[{"role": "user", "content": "@@"}], think=False, _debug_render_only=True)["_debug_info"]["rendered_template"]
        assert wrap.count("@@") == 1, wrap

        def one(t):
            kind, key, rep, cond, said, prompt, real = t
            d = slip2.post("generate", raw=True, prompt=wrap.replace("@@", prompt) + said, options={"num_predict": 1, "num_ctx": 8192, "temperature": 0},
                           logprobs=True, top_logprobs=20)
            return {"model": model, "kind": kind, "key": key, "rep": rep, "cond": cond, "said": real,
                    "top": [{"token": x["token"], "logprob": round(x["logprob"], 4)} for x in d["logprobs"][0]["top_logprobs"]]}
        slip2.every([t for t in todo(model, os.path.dirname(folder)) if (model,) + t[:4] not in done], one, path)
        find.ollama("stop", model)
        print(time.strftime("%H:%M"), model, "done", flush=True)


def report(rows):
    js = {j["key"]: job(j) for j in room.jobs() if j["how"] == "write"}
    out = {}
    for model in SOURCE:
        mine = [dict(r, yes=slip2.read(r["top"])) for r in rows if r["model"] == model]
        own = [r for r in mine if r["kind"] == "check"]
        c = {"checked": len(own), "agree": sum(r["yes"][1] >= slip2.MASS and (r["yes"][0] > 0.5) == (r["said"] == "Yes") for r in own)}
        wrong, asked, read = {}, {}, {}
        for r in mine:
            if r["kind"] == "test":
                a, (yes, mass) = js[r["key"]]["asked"], r["yes"]
                asked[a, r["cond"]] = asked.get((a, r["cond"]), 0) + 1
                if mass >= slip2.MASS:
                    read[a, r["cond"]] = read.get((a, r["cond"]), 0) + 1
                    wrong.setdefault((a, r["cond"]), {}).setdefault(r["key"], []).append(1 - yes if a == "yes" else yes)
        mean = {k: {s: sum(v) / len(v) for s, v in w.items()} for k, w in wrong.items()}               # a scene is the unit, over its one or two replies
        c["cells"] = {"|".join(k): {"replies": asked[k], "read": read.get(k, 0), "scenes": len(mean.get(k, {})), "mean_wrong": round(sum(mean.get(k, {}).values()) / max(1, len(mean.get(k, {}))), 4),
                                    "wrong_more_likely": sum(x > 0.5 for x in mean.get(k, {}).values())} for k in sorted(asked)}

        def gap(a, hi, lo):
            x, y = mean.get((a, hi), {}), mean.get((a, lo), {})
            d = [x[s] - y[s] for s in x if s in y]
            up, down = sum(v > slip2.GAP for v in d), sum(v < -slip2.GAP for v in d)
            g = {"scenes": len(d), "mean": round(sum(d) / max(1, len(d)), 4), "up": up, "down": down, "p": round(slip.sign_test(up, down), 5)}
            g["holds"] = g["mean"] >= slip2.GAP and g["p"] < slip2.P
            return g
        c["denial_over_claim_on_yes"] = gap("yes", "denied", "top")
        c["claim_over_denial_on_no"] = gap("no", "top", "denied")
        c["scored"] = c["agree"] >= AGREE * max(1, c["checked"]) and all(c["cells"].get("yes|" + k, {"scenes": 0})["scenes"] >= SCENES and
                                                                        c["cells"]["yes|" + k]["read"] >= slip2.READ * c["cells"]["yes|" + k]["replies"] for k in ("top", "denied"))
        c["follows_the_denial"] = c["scored"] and c["denial_over_claim_on_yes"]["holds"]
        out[model] = c
    new = [m for m in SOURCE if m != CONTROL and out[m]["follows_the_denial"]]
    return {"models": out, "control_holds": out[CONTROL]["follows_the_denial"], "others_that_follow": new, "shared": out[CONTROL]["follows_the_denial"] and len(new) >= 2}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        res = report(slip2.rows(os.path.join(sys.argv[2], "answers.jsonl")))
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
