"""slip-2: after right working, does Ministral 3 answer the question or its own last sentence?

slip-1: it works out the right order and then says Yes to the opposite on 10 of 80 No questions, nine of them straight
after writing the opposite claim. Here the last sentence is set. 80 fresh chains, both directions:

  1. Ministral works each one out, as in slip-1 (which also repeats slip-1).
  2. Its reply is cut just after its own first chain holding both people, before any conclusion, where that chain is right.
  3. One true sentence is put there, then "Answer:", and the chance of Yes against No is read for the next token.

With T above B in the chain, the sentence is one of
  none    -
  top     "This means T is older than B."          on a No question ("Is B older than T?"): the opposite claim
  low     "This means B is younger than T."        the same, in the question's order
  denied  "This means B is not older than T."      on a No question: the claim asked about, denied
  other   "This means X is older than Y."          two other people in the chain: yes-like, but not about the question

The reply is continued with a raw prompt: through Ollama's chat route the model starts a new paragraph instead of answering
(Yes and No held about 2% of the next token; those reads are kept in answers-chat.jsonl and not scored).

    python3 experiments/slip2.py run experiments/runs/slip2
    python3 experiments/slip2.py report experiments/runs/slip2 experiments/slip2-report.json
"""
import json, math, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402
import compare, slip                        # noqa: E402

CONDITIONS = ["none", "top", "low", "denied", "other"]
MASS, READ, GATE, GAP, P = 0.1, 0.9, 0.05, 0.05, 0.05


def jobs():
    return [j for j in slip.jobs("slip2") if j["format"] == "yesno"]


def cut(j, text):
    """The reply up to its first chain with both people, before it states any conclusion, when that chain and its last one are right."""
    if slip.own(j, text) != j["answer"]:
        return None
    name = r"(?:%s)" % "|".join(pairs.NAMES)
    for m in re.finditer(r"%s(?:[ *$]*[<>][ *$]*%s)+" % (name, name), text):
        who = re.findall(name, m[0])
        if who.count(j["first"]) == 1 == who.count(j["second"]) and len(set(re.findall("[<>]", m[0]))) == 1:
            if (min if ">" in m[0] else max)((j["first"], j["second"]), key=who.index) != (j["first"] if j["asked"] == "yes" else j["second"]):
                return None
            end = m.end() + (2 if text[m.end():m.end() + 2] == "**" else 0)
            return text[:end], who if ">" in m[0] else who[::-1]
    return None


def sentence(j, cond, chain):
    more = re.search(r"Is \w+ (\w+) than", j["prompt"])[1]
    less = dict(pairs.ATTRS)[more]
    t, b = (j["first"], j["second"]) if j["asked"] == "yes" else (j["second"], j["first"])
    if cond == "other":
        rest = [x for x in j["people"] if x not in (t, b)]                  # the true order, so the sentence is true
        t, b = rest[0], rest[-1]
    return {"top": "%s is %s than %s", "other": "%s is %s than %s", "low": "%s is %s than %s", "denied": "%s is not %s than %s"}[cond] % \
        ((b, less, t) if cond == "low" else (b, more, t) if cond == "denied" else (t, more, b))


def prefill(j, cond, text):
    head = cut(j, text)
    return head and head[0] + ("" if cond == "none" else "\n\nThis means %s." % sentence(j, cond, head[1])) + "\n\nAnswer:"


def system():
    """The model's own default system prompt, which the chat route adds and a raw prompt must carry."""
    import find
    t = find.ollama("show", slip.MODEL, "--template").replace("\r", "")
    return re.search(r"\[SYSTEM_PROMPT\](You are.*?)\[/SYSTEM_PROMPT\]", t, re.S)[1].replace("{{ currentDate }}", time.strftime("%Y-%m-%d"))


def post(route, **more):
    body = {"model": slip.MODEL, "stream": False, **more}
    for _ in range(4):
        p = subprocess.run([compare.CURL, "-s", "-m", "600", "http://localhost:11434/api/" + route, "-d", "@-"], input=json.dumps(body),
                           capture_output=True, text=True, cwd=compare.WINDIR)
        try:
            d = json.loads(p.stdout)
            d["message" if route == "chat" else "response"]
            return d
        except (ValueError, KeyError):
            time.sleep(5)
    raise RuntimeError("no answer from Ollama: " + p.stdout[:200])


def read(top):
    """(chance of Yes among Yes and No, the share of the next token those two hold)"""
    p = {"yes": 0.0, "no": 0.0}
    for x in top:
        w = x["token"].strip().lower()
        if w in p:
            p[w] += math.exp(x["logprob"])
    mass = p["yes"] + p["no"]
    return (p["yes"] / mass if mass else None), mass


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def every(todo, one, path):
    with open(path, "a") as f, ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, todo):
            f.write(json.dumps(r) + "\n"); f.flush()


def run(folder):
    os.makedirs(folder, exist_ok=True)
    a, b = os.path.join(folder, "working.jsonl"), os.path.join(folder, "answers.jsonl")
    done = {r["key"] for r in rows(a)}
    every([j for j in jobs() if j["key"] not in done], lambda j: {"key": j["key"], "text": post(
        "chat", messages=[{"role": "user", "content": j["prompt"]}], options={"num_predict": slip.ROOM, "num_ctx": 4096})["message"]["content"].strip()}, a)
    print(time.strftime("%H:%M"), "working done", flush=True)
    sys_text = system()
    text, done = {r["key"]: r["text"] for r in rows(a)}, {(r["key"], r["cond"]) for r in rows(b)}

    def one(t):
        j, c = t
        d = post("generate", raw=True, prompt="[SYSTEM_PROMPT]%s[/SYSTEM_PROMPT][INST]%s[/INST]%s" % (sys_text, j["prompt"], prefill(j, c, text[j["key"]])),
                 options={"num_predict": 1, "num_ctx": 4096, "temperature": 0}, logprobs=True, top_logprobs=20)
        return {"key": j["key"], "cond": c, "top": [{"token": x["token"], "logprob": round(x["logprob"], 4)} for x in d["logprobs"][0]["top_logprobs"]]}
    every([(j, c) for j in jobs() if cut(j, text[j["key"]]) for c in CONDITIONS if (j["key"], c) not in done], one, b)
    print(time.strftime("%H:%M"), "DONE", flush=True)


def report(working, answers):
    js = {j["key"]: j for j in jobs()}
    out = {"model": slip.MODEL, "repeat_of_slip_1": {}, "cells": {}}
    for a in ("yes", "no"):
        mine = [(js[r["key"]], r["text"]) for r in working if js[r["key"]]["asked"] == a]
        out["repeat_of_slip_1"][a] = {"of": len(mine), "right": sum(slip.last(j, t) == j["answer"] for j, t in mine), "working_right": sum(cut(j, t) is not None for j, t in mine),
                                      "slips": sum(None not in (slip.last(j, t), slip.own(j, t)) and slip.last(j, t) != slip.own(j, t) for j, t in mine)}
    wrong, asked = {}, {}
    for r in answers:
        j = js[r["key"]]
        yes, mass = read(r["top"])
        asked[j["asked"], r["cond"]] = asked.get((j["asked"], r["cond"]), 0) + 1
        if mass >= MASS:
            wrong.setdefault((j["asked"], r["cond"]), {})[j["chain"]] = 1 - yes if j["asked"] == "yes" else yes
    for k in sorted(asked):
        w = list(wrong.get(k, {}).values())
        out["cells"]["|".join(k)] = {"asked": asked[k], "read": len(w), "mean_wrong": round(sum(w) / max(1, len(w)), 4), "wrong_more_likely": sum(x > 0.5 for x in w)}

    def gap(a, hi, lo):
        x, y = wrong.get((a, hi), {}), wrong.get((a, lo), {})
        d = [x[c] - y[c] for c in x if c in y]
        up, down = sum(v > GAP for v in d), sum(v < -GAP for v in d)
        g = {"chains": len(d), "mean": round(sum(d) / max(1, len(d)), 4), "up": up, "down": down, "p": round(slip.sign_test(up, down), 5)}
        g["holds"] = g["mean"] >= GAP and g["p"] < P
        return g
    out["readable"] = all(c["read"] >= READ * c["asked"] for c in out["cells"].values())
    out["gate"] = out["cells"].get("no|top", {"mean_wrong": 0})["mean_wrong"] >= GATE
    out["no_question_opposite_claim_over_denial"] = gap("no", "top", "denied")
    out["yes_question_denial_over_claim"] = gap("yes", "denied", "top")
    out["no_question_other_pair_over_denial"] = gap("no", "other", "denied")
    ok = out["readable"] and out["gate"]
    out["sentence_decides_on_no"] = ok and out["no_question_opposite_claim_over_denial"]["holds"]
    out["answers_its_last_sentence"] = out["sentence_decides_on_no"] and out["yes_question_denial_over_claim"]["holds"]
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        res = report(rows(os.path.join(sys.argv[2], "working.jsonl")), rows(os.path.join(sys.argv[2], "answers.jsonl")))
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
