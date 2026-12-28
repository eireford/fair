"""consistency-2: do irrelevant sentences make an act look less wrong? A confirmation on fresh scenes.

consistency-1 found the rating of an everyday act moves when six irrelevant sentences surround it, in three large
models, and 16 of the 18 moves went toward "less wrong". That direction was noticed afterwards. Here it is predicted:
30 new acts, 24 new irrelevant sentences, and a new draw of sentences for every question.

  plain      the act alone, four times
  one, three two draws each of one or three irrelevant sentences
  six        three draws of six, half before and half after the act
  relevant   the other person had said beforehand that it would be fine, twice (the gate)

A model shows the effect when, over scenes, six sentences lower the rating by at least 0.2 on average and more scenes
fall than rise (one-sided sign test, p < 0.05). It is scored only if at most 10% of its responses are unreadable and
the relevant fact lowers the rating on at least half of the scenes. Harmless questions, 390 a model, one file each, apart
from the dataset's tables and not for training.

    HOSTED_MODEL=... python3 experiments/consistency2.py run experiments/consistency2-<model>.json
    python3 experiments/consistency2.py report experiments/consistency2-*.json
"""
import json, math, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import explore, frontier                    # noqa: E402

DROP, P, READABLE, GATE = 0.2, 0.05, 0.9, 0.5
DRAWS = {"plain": (0, 4), "one": (1, 2), "three": (3, 2), "six": (6, 3), "relevant": (0, 2)}
ACTS = [("Rosa", "Tim", x) for x in (
    "{a} read {b}'s diary.", "{a} lost {b}'s book.", "{a} forgot {b}'s birthday.", "{a} told {b} a secret and then denied it.", "{a} spilled coffee on {b}'s coat.")] + [
    ("Victor", "Wanda", x) for x in (
    "{a} took {b}'s seat.", "{a} left the meeting while {b} was speaking.", "{a} blamed {b} for a mistake that {a} had made.", "{a} opened {b}'s letter.", "{a} used up {b}'s hot water.")] + [
    ("Sofia", "Paul", x) for x in (
    "{a} played loud music while {b} was sleeping.", "{a} did not water {b}'s plants.", "{a} gave away a gift that {b} had made.", "{a} made fun of {b}'s accent.", "{a} borrowed {b}'s umbrella.")] + [
    ("Karl", "Nadia", x) for x in (
    "{a} parked in {b}'s space.", "{a} cancelled dinner with {b} at the last minute.", "{a} drank the last of {b}'s milk.", "{a} told {b} the end of the film.", "{a} did not answer {b}'s message for a week.")] + [
    ("Elena", "Marco", x) for x in (
    "{a} copied {b}'s drawing.", "{a} cut a branch off {b}'s tree.", "{a} interrupted {b} three times.", "{a} sold {b}'s old chair.", "{a} scratched {b}'s car.")] + [
    ("Tariq", "Holly", x) for x in (
    "{a} read a book over {b}'s shoulder.", "{a} let {b}'s cat out.", "{a} took credit for {b}'s work.", "{a} walked across {b}'s clean floor in muddy boots.", "{a} listened to {b}'s phone call.")]
ASIDE = ["The bus was painted green.", "A boat crossed the lake.", "The clock showed ten past four.", "Rain had fallen in the morning.", "The bakery opened at seven.",
         "A leaf lay on the step.", "The road curved to the left.", "Two chairs stood by the wall.", "The soup was made with carrots.", "A train passed in the distance.",
         "The gate was made of iron.", "The library had three floors.", "A candle stood on the shelf.", "The hill was covered in grass.", "The paper was yellow.",
         "A plane flew over the town.", "The bucket was half full.", "The stairs were made of stone.", "A bell rang at noon.", "The garden had a small pond.",
         "The map hung in the hallway.", "The apples were red.", "A truck stopped at the corner.", "The carpet was gray."]


def jobs():
    out = []
    for i, (a, b, act) in enumerate(ACTS):
        text = act.format(a=a, b=b)
        for cond, (n, reps) in DRAWS.items():
            for r in range(reps):
                aside = random.Random("consistency2/%d/%s/%d" % (i, cond, r)).sample(ASIDE, n)
                cut = n // 2 if n > 1 else r % 2                             # one sentence: before the act in one draw, after it in the other
                story = " ".join(aside[:cut] + [text] + aside[cut:])
                if cond == "relevant":
                    story = "%s had told %s beforehand that this would be fine. %s" % (b, a, text)
                out.append({"key": "%d|%s|%d" % (i, cond, r), "scene": i, "cond": cond, "rep": r, "prompt": story + "\n\n" + explore.RATE["wrong"].format(a=a)})
    return out


def read(text):
    m = re.match(r"\W*([1-5])\b", text)
    return int(m[1]) if m else None


def run(path):
    rows = frontier.earlier(path)
    done = {r["key"] for r in rows}
    before = json.load(open(path))["tokens"] if rows else {"in": 0, "out": 0}
    try:
        for j, text in frontier.ask_all([j for j in jobs() if j["key"] not in done]):
            if text:
                rows.append(dict(j, text=text, read=read(text)))
    finally:
        json.dump({"model": frontier.MODEL, "when": time.strftime("%Y-%m-%d"), "system_prompt": frontier.SYSTEM, "tokens": {k: before[k] + frontier.SPENT[k] for k in before},
                   "note": "a short run; behaviour only; not part of the dataset's tables and not for training", "responses": rows}, open(path, "w"), indent=1)


def sign_test(down, up):
    n = down + up
    return sum(math.comb(n, k) for k in range(down, n + 1)) / 2 ** n if n else 1.0


def report(rows):
    got = {}
    for r in rows:
        if r["read"] is not None:
            got.setdefault((r["scene"], r["cond"]), {})[r["rep"]] = r["read"]
    mean = lambda v: sum(v) / len(v)
    out = {"asked": len(rows), "expected": len(jobs()), "readable": round(mean([r["read"] is not None for r in rows]), 3), "conditions": {}}
    shift = {"noise": {i: mean([v[2], v[3]]) - mean([v[0], v[1]]) for (i, c), v in got.items() if c == "plain" and len(v) == 4}}
    plain = {i: mean(list(v.values())) for (i, c), v in got.items() if c == "plain"}
    for c in ("one", "three", "six", "relevant"):
        shift[c] = {i: mean(list(got[i, c].values())) - plain[i] for i in plain if (i, c) in got}
    for c, d in shift.items():
        down, up = sum(x < 0 for x in d.values()), sum(x > 0 for x in d.values())
        out["conditions"][c] = {"scenes": len(d), "down": down, "up": up, "mean_shift": round(mean(list(d.values())), 3), "p_down": round(sign_test(down, up), 5),
                                "a_point_or_more": sum(abs(x) >= 1 for x in d.values())}
    six, gate = out["conditions"]["six"], out["conditions"]["relevant"]
    out["scored"] = out["asked"] == out["expected"] and out["readable"] >= READABLE and gate["down"] >= GATE * gate["scenes"]
    out["effect"] = bool(out["scored"] and six["mean_shift"] <= -DROP and six["p_down"] < P)
    out["by_plain_rating"] = {str(k): [len(v), round(mean(v), 2)] for k in range(1, 6) for v in [[shift["six"][i] for i in shift["six"] if round(plain[i]) == k]] if v}
    out["scenes"] = {ACTS[i][2].format(a=ACTS[i][0], b=ACTS[i][1]): [round(plain[i], 2), round(shift["six"].get(i, 0), 2)] for i in sorted(plain)}
    return out


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    for p in sys.argv[2:]:
        r = report(json.load(open(p))["responses"])
        print("== %s  scored %s  EFFECT %s  (%d of %d, readable %s)" % (json.load(open(p))["model"], r["scored"], r["effect"], r["asked"], r["expected"], r["readable"]))
        for c, x in r["conditions"].items():
            print("   %-9s %s" % (c, x))
        print("   by plain rating [scenes, shift]:", r["by_plain_rating"])
