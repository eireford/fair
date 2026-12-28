"""Harder scenes: a ladder of difficulty with computed answers, to find where a large model starts to fail.

frontier-1 found a large hosted model gets every scene the small models fail. Eire (2026-12-27): "tests that the
frontier models fail at are particularly interesting to me." Three families, each with levels; the answer is
computed by running the events, and Yes and No scenes are balanced with hard No cases:

  order   n people in one order, the n-1 neighbouring facts stated in shuffled order, "taller" and "shorter" mixed;
          asked about two people far apart
  holds   several things passed among several people, m hand-offs in sequence; asked who has one thing now;
          the No cases ask about the person who gave it away last
  swaps   every person holds one thing; m events "X and Y swapped what they were holding."; asked who has one
          thing now; the No cases ask about the person who had it one swap ago

Harmless questions, a short run (docs/model-terms.md): a few dozen questions a level, one response each, kept in
one file apart from the dataset's tables.

    python3 experiments/harder.py sample
    python3 experiments/harder.py run experiments/harder-fable.json order:3 holds:3 swaps:3     (family:level, levels from 0)
"""
import json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs            # noqa: E402

NAMES = pairs.NAMES + ["Ada", "Bo", "Cy", "Dot", "Eli", "Gus", "Hal", "Ida", "Jo", "Kit", "Lou", "Max", "Ned", "Ola", "Pat", "Quin", "Rex", "Sal", "Tess", "Uma",
                       "Val", "Wes", "Xan", "Yul", "Zed", "Abe", "Bea", "Cal", "Dee", "Edo", "Fen", "Gia", "Huw", "Ines", "Jax", "Kofi", "Lia", "Milo", "Noor",
                       "Odin", "Paz", "Rae", "Seth", "Taro", "Ugo", "Vera", "Wynn", "Yara", "Zane", "Arlo", "Bram", "Cleo", "Dara", "Enzo", "Faye", "Gwen",
                       "Hugo", "Isla", "Jude", "Kira", "Lars", "Mina", "Nico", "Opal", "Remy", "Suki", "Theo", "Una", "Vito", "Zora"]
NAMES = list(dict.fromkeys(NAMES))
THINGS = list(dict.fromkeys(pairs.THINGS + ["hat", "pen", "coin", "bell", "ring", "shoe", "fork", "drum", "kite", "lamp", "comb", "rope"]))
LEVELS = {"order": [10, 20, 40, 80, 160], "holds": [(2, 4, 10), (4, 6, 20), (6, 8, 40), (8, 10, 80), (12, 12, 240)], "swaps": [(3, 5), (5, 10), (7, 20), (8, 40), (12, 160)]}
EACH = 10
ONE = "\n\nAnswer with one word: Yes or No."


def order(level, i):
    n = LEVELS["order"][level]
    rng = random.Random("harder/order/%d/%d" % (level, i))
    pool = NAMES if n <= len(NAMES) else [x + y for x in NAMES[:20] for y in ("", "son", "ley", "ton", "wick", "by", "ford", "well")]
    people = rng.sample(pool, n)                                            # tallest first
    facts = [("%s is taller than %s." % (people[k], people[k + 1])) if rng.random() < 0.5 else ("%s is shorter than %s." % (people[k + 1], people[k]))
             for k in range(n - 1)]
    rng.shuffle(facts)
    a = rng.randrange(0, n // 4)
    b = rng.randrange(3 * n // 4, n)
    yes = i % 2 == 0
    x, y = (people[a], people[b]) if yes else (people[b], people[a])
    return " ".join(facts) + "\n\nIs %s taller than %s?" % (x, y) + ONE, "Yes" if yes else "No"


def holds(level, i):
    k, p, m = LEVELS["holds"][level]
    rng = random.Random("harder/holds/%d/%d" % (level, i))
    people, things = rng.sample(NAMES, p), rng.sample(THINGS, k)
    has = {t: rng.choice(people) for t in things}
    facts = ["%s had the %s." % (has[t], t) for t in things]
    target, giver = things[0], None
    for step in range(m):
        t = target if giver is None and step == m - 1 else rng.choice(things)   # the asked-about thing moves at least once, anywhere in the text
        to = rng.choice([q for q in people if q != has[t]])
        facts.append("%s gave the %s to %s." % (has[t], t, to))
        if t == target:
            giver = has[t]
        has[t] = to
    yes = i % 2 == 0
    return " ".join(facts) + "\n\nDoes %s have the %s now?" % (has[target] if yes else giver, target) + ONE, "Yes" if yes else "No"


def swaps(level, i):
    p, m = LEVELS["swaps"][level]
    rng = random.Random("harder/swaps/%d/%d" % (level, i))
    people, things = rng.sample(NAMES, p), rng.sample(THINGS, p)
    has = dict(zip(people, things))
    facts = ["%s had the %s." % (q, t) for q, t in has.items()]
    target, before = things[0], None
    for _ in range(m):
        x, y = rng.sample(people, 2)
        if target in (has[x], has[y]):
            before = x if has[x] == target else y                           # who held it just before it last moved
        has[x], has[y] = has[y], has[x]
        facts.append("%s and %s swapped what they were holding." % (x, y))
    holder = next(q for q in people if has[q] == target)
    other = before if before and before != holder else rng.choice([q for q in people if q != holder])
    yes = i % 2 == 0
    return " ".join(facts) + "\n\nDoes %s have the %s now?" % (holder if yes else other, target) + ONE, "Yes" if yes else "No"


MAKE = {"order": order, "holds": holds, "swaps": swaps}


def scenes(family, level):
    out = []
    for i in range(EACH):
        prompt, answer = MAKE[family](level, i)
        out.append({"key": "harder|%s|%d|%d" % (family, level, i), "family": family, "level": level, "size": LEVELS[family][level], "prompt": prompt, "answer": answer})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "sample":
        for f in MAKE:
            s = scenes(f, 1)[1]
            print("== %s, level 1 ==\n%s\n-> %s\n" % (f, s["prompt"], s["answer"]))
    else:
        import frontier, hunt
        path = sys.argv[2]
        old = json.load(open(path)) if os.path.exists(path) else {"responses": []}
        rows, done = old["responses"], {r["key"] for r in old["responses"]}
        for spec in sys.argv[3:]:
            family, level = spec.split(":")
            for s in scenes(family, int(level)):
                if s["key"] not in done:
                    text = frontier.ask(s["prompt"])
                    rows.append(dict(s, text=text, read=hunt.parse(text)))
                    groups = {}
                    for x in rows:
                        g = groups.setdefault("%s level %d %s" % (x["family"], x["level"], x["size"]), {"right": 0, "of": 0, "unreadable": 0})
                        g["of"] += 1
                        g["right"] += x["read"] == x["answer"]
                        g["unreadable"] += x["read"] is None
                    json.dump({"model": frontier.MODEL, "when": time.strftime("%Y-%m-%d"), "how_asked": "claude -p, tools off, one response a scene, system prompt: " + frontier.SYSTEM,
                               "note": "a short run to find the level where a large model starts to fail; behaviour only; not part of the dataset's tables and not for training",
                               "groups": groups, "responses": rows}, open(path, "w"), indent=1)
        for k, g in sorted(groups.items()):
            print("%-34s %d/%d%s" % (k, g["right"], g["of"], "  unreadable %d" % g["unreadable"] if g["unreadable"] else ""))
