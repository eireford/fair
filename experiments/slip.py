"""slip-1: does Ministral 3 work out the right order and then answer the opposite, and is it a pull to "Yes"?

In room-1, seven of its 48 worked replies to "No" questions did; none of the 48 to "Yes" questions. Here are 80 fresh
chains of eight shuffled facts. Each is asked about the same two people in both directions, in three formats:

  yesno   "Is Lena older than Hana?"                          last line "Answer: Yes" or "Answer: No"      as in room-1
  truth   'True or false: "Lena is older than Hana."'         last line "Answer: True" or "Answer: False"  no Yes to be pulled to
  who     "Who is older, Lena or Hana?"                       last line "Answer: Lena" or "Answer: Hana"   nothing to agree with

The model's own conclusion is read by code: the last chain in the working ("Hana > Ivo > Lena") that has both people in it.
A slip is a reply whose last line contradicts that chain. A reply with no such chain is unread, and never a slip.

    python3 experiments/slip.py colab /tmp/slip_colab.py         writes a stand-alone script that asks through Ollama on a Colab GPU
    python3 experiments/slip.py report <answers.jsonl> experiments/slip-report.json
"""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                      # noqa: E402

MODEL, CHAINS, DEPTH, ROOM = "ministral-3:8b", 80, 8, 1500
READ, SLIPS, P = 0.8, 5, 0.05
FORMATS = {"yesno": ("Yes", "No"), "truth": ("True", "False"), "who": None}


def scenes(seed="slip"):
    out = []
    for i in range(CHAINS):
        rng = random.Random("%s|%d" % (seed, i))
        people = rng.sample(pairs.NAMES, DEPTH + 1)
        hi, lo = rng.choice([(x, y) for x in range(DEPTH + 1) for y in range(x + 2, DEPTH + 1) if (x, y) != (0, DEPTH)])
        seq = list(range(DEPTH))
        while seq == sorted(seq):
            rng.shuffle(seq)
        attr = rng.randrange(len(pairs.ATTRS))
        for asked in ("yes", "no"):                                         # the same two people, both ways round
            st = {"world": "order", "attr": attr, "people": people, "q": (hi, lo) if asked == "yes" else (lo, hi), "seq": seq}
            facts, question, answer = pairs.text(st, 0)
            assert answer.lower() == asked
            out.append({"chain": i, "asked": asked, "facts": facts, "question": question, "more": pairs.ATTRS[attr][0],
                        "first": people[st["q"][0]], "second": people[st["q"][1]], "top": people[hi], "people": people})
    return out


def jobs(seed="slip"):
    out = []
    for s in scenes(seed):
        for f, words in FORMATS.items():
            if f == "who":
                q = "Who is %s, %s or %s?" % (s["more"], s["first"], s["second"])
                words, answer = (s["first"], s["second"]), s["top"]
            else:
                q = s["question"] if f == "yesno" else 'True or false: "%s is %s than %s."' % (s["first"], s["more"], s["second"])
                answer = words[s["asked"] == "no"]
            prompt = " ".join(s["facts"]) + "\n\n" + q + "\n\nWork it out step by step." + \
                ' Then finish with one last line: "Answer: %s" or "Answer: %s".' % words
            out.append(dict({k: s[k] for k in ("chain", "asked", "first", "second", "people")}, key="%s|%d|%s|%s" % (seed, s["chain"], s["asked"], f),
                            format=f, words=words, answer=answer, prompt=prompt))
    return out


def last(j, text):
    """The answer on the last line, or None."""
    found = re.findall(r"answer\W{0,6}(%s|%s)\b" % tuple(w.lower() for w in j["words"]), text.lower())
    return found[-1].capitalize() if found else None


def own(j, text):
    """The answer that follows from the model's own last chain holding both people, or None."""
    name = r"(?:%s)" % "|".join(pairs.NAMES)
    for chain in reversed(re.findall(r"%s(?:\s*[<>]\s*%s)+" % (name, name), text.replace("*", "").replace("$", ""))):
        who, signs = re.findall(name, chain), set(re.findall("[<>]", chain))
        if len(signs) == 1 and who.count(j["first"]) == 1 == who.count(j["second"]):
            top = min((j["first"], j["second"]), key=who.index) if signs == {">"} else max((j["first"], j["second"]), key=who.index)
            return top if j["format"] == "who" else j["words"][top != j["first"]]
    return None


def sign_test(a, b):
    """One-sided: the chance of a or more out of a + b if each were as likely."""
    from math import comb
    return sum(comb(a + b, k) for k in range(a, a + b + 1)) / 2 ** (a + b)


def report(rows, js=None):
    js = {j["key"]: j for j in (js or jobs())}
    cells, slipped = {}, set()
    for r in rows:
        j = js[r["key"]]
        c = cells.setdefault(j["format"], {}).setdefault(j["asked"], {"of": 0, "right": 0, "no_last_line": 0, "chain_read": 0, "chain_right": 0, "slips": 0})
        got, mine = last(j, r["text"]), own(j, r["text"])
        c["of"] += 1
        c["right"] += got == j["answer"]
        c["no_last_line"] += got is None
        c["chain_read"] += mine is not None
        c["chain_right"] += mine == j["answer"]
        if got and mine and got != mine:
            c["slips"] += 1
            slipped.add((j["format"], j["asked"], j["chain"]))
    n = lambda f, a: {c for x, y, c in slipped if (x, y) == (f, a)}
    versus = lambda a, b: {"only_first": len(a - b), "only_second": len(b - a), "p": round(sign_test(len(a - b), len(b - a)), 5)}
    out = {"model": MODEL, "cells": cells, "slipped": sorted(map(list, slipped))}
    if all(cells.get(f, {}).get(a, {}).get("of") == CHAINS for f in FORMATS for a in ("yes", "no")):
        y = cells["yesno"]
        out["no_against_yes"] = versus(n("yesno", "no"), n("yesno", "yes"))
        out["false_against_true"] = versus(n("truth", "no"), n("truth", "yes"))
        out["yesno_against_who"] = versus(n("yesno", "no"), n("who", "no"))
        out["readable"] = all(c["chain_read"] >= READ * CHAINS for f in cells.values() for c in f.values())
        out["slip_confirmed"] = min(y["no"]["chain_read"], y["yes"]["chain_read"]) >= READ * CHAINS and y["no"]["slips"] >= SLIPS
        out["pull_to_yes"] = out["slip_confirmed"] and out["no_against_yes"]["p"] < P
        out["format_matters"] = out["slip_confirmed"] and out["readable"] and out["yesno_against_who"]["p"] < P
    return out


COLAB = '''import json, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
MODEL, ROOM, JOBS = %r, %d, json.loads(%r)
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
sh("apt-get install -y zstd")
print(sh("curl -fsSL https://ollama.com/install.sh | sh").returncode, flush=True)
subprocess.Popen("OLLAMA_NUM_PARALLEL=4 nohup ollama serve > /content/ollama.log 2>&1 &", shell=True)
time.sleep(8)
print(sh("ollama pull " + MODEL).returncode, sh("ollama list").stdout, sh("ollama --version").stdout, flush=True)
def ask(j):
    body = {"model": MODEL, "stream": False, "think": False, "options": {"num_predict": ROOM, "num_ctx": 4096}, "messages": [{"role": "user", "content": j["prompt"]}]}
    for t in range(4):
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
            return {"key": j["key"], "model": MODEL, "text": d["message"]["content"].strip(), "tokens": d.get("eval_count")}
        except Exception as e:
            err = repr(e); time.sleep(5)
    return {"key": j["key"], "model": MODEL, "text": "ERROR " + err[:80]}
t = time.time()
with open("/content/answers.jsonl", "w") as f, ThreadPoolExecutor(4) as ex:
    for n, r in enumerate(ex.map(ask, JOBS), 1):
        f.write(json.dumps(r) + "\\n"); f.flush()
        if n in (4, 40) or n %% 80 == 0: print(n, round(time.time() - t), "s", sh("ollama ps").stdout.splitlines()[-1], flush=True)
print("DONE", flush=True)
'''


if __name__ == "__main__":
    if sys.argv[1] == "colab":
        open(sys.argv[2], "w").write(COLAB % (MODEL, ROOM, json.dumps([{"key": j["key"], "prompt": j["prompt"]} for j in jobs()])))
    else:
        res = report([r for r in map(json.loads, open(sys.argv[2])) if not r["text"].startswith("ERROR")])
        if len(sys.argv) > 3:
            json.dump(res, open(sys.argv[3], "w"), indent=1)
        print(json.dumps(res, indent=1))
