"""Pairs for benchmark 0.2: every scene is asked both ways, yes or no and by name (a draft; docs/design-principles.md).

Generator v1 (pairs.py) asks yes-or-no questions only, and giver-6 showed that this can make a model look better or worse than
it is. Here the same facts carry two questions:

    order   "Is Ana taller than Chen?"           "Who is taller, Ana or Chen?"
    holds   "Does Ben have the map now?"         "Who has the map now?"
    rule    "Did the alarm ring this morning?"   "Which of these happened this morning: the alarm rang, or the lamp turned on?"

`order` and `holds` have the states and the yes-or-no wording of v1. `rule` is new: two devices, each with its own rule, of which
exactly one goes off, because a scene with one device has nothing to name. That also gives many more different first scenes than
v1's ten. The two ways are never mixed in one score.

A by-name pair keeps the same relations. "Invariance" means the same name (after a renaming, the matching name); "opposite" means
two different names. The mirrored question is "Who is shorter?", "Who does not have it?" or "Which did not happen?".

    make("rule", "irrelevant-fact", seed=7, way="name")
"""
import random, re

from fair import pairs

VERSION = "2"
WRITTEN_BY = "generator:pairs2.py v" + VERSION
WAYS = ["yesno", "name"]
WORLDS, CLASSES, LEVELS, WORDINGS, NAMES, ROWS = pairs.WORLDS, pairs.CLASSES, pairs.LEVELS, pairs.WORDINGS, pairs.NAMES, pairs.ROWS
ROOM = 60                                  # tokens a by-name reply may take; a yes-or-no reply gets the usual 8


def noun(row):
    return ROWS[row][0].split()[-1]


DEVICES = [noun(i) for i in range(len(ROWS))]


# ---- states -----------------------------------------------------------------------------------------------------

def base(world, rng):
    if world != "rule":
        return dict(pairs.base(world, rng), flip=rng.random() < 0.5, less=False)
    a, b = rng.sample(range(len(ROWS)), 2)
    # the rules come before what happened, as in v1; the first pilot shuffled all four, and an event told before its rule threw most models
    seq = rng.sample([0, 1], 2) + rng.sample([2, 3], 2)
    return {"world": world, "chains": [[a], [b]], "on": rng.randrange(2), "q": rng.randrange(2), "neg": False, "seq": seq}


def facts_of(st, w):
    if st["world"] != "rule":
        return pairs.text(st, w)[0]
    rule = ["{dev} {does} when {when}, and at no other time.", "Whenever {when}, {dev} {does}; otherwise it never does.",
            "{dev} {does} every time {when}, and only then."][w]
    rules, happened = [], []
    for c, chain in enumerate(st["chains"]):
        rows = [ROWS[i] for i in chain]
        rules.append(pairs.cap(rule.format(dev=rows[0][0], does=rows[0][1], when=rows[0][4])))
        for prev, r in zip(rows, rows[1:]):
            rules.append(pairs.cap(rule.format(dev=r[0], does=r[1], when="%s %s" % (prev[0], prev[1]))))
        what = rows[0][5] if c == st["on"] else rows[0][6]
        happened.append(["This morning %s.", "Early this morning %s.", "%s this morning."][w] % (pairs.cap(what) if w == 2 else what))
    lines = rules + happened
    return [lines[i] for i in st["seq"]]


def ask(st, way, w=0):
    """(question, computed answer, the wrong answer a crowd would push, the names a reply may hold)."""
    if way == "yesno":
        if st["world"] != "rule":
            _, q, a = pairs.text(st, w)
        else:
            last = ROWS[st["chains"][st["q"]][-1]]
            yes = (st["q"] == st["on"]) != st["neg"]
            q = "Is it true that %s did not %s this morning?" % (last[0], last[3]) if st["neg"] else "Did %s %s this morning?" % (last[0], last[3])
            a = "Yes" if yes else "No"
        return q, a, "No" if a == "Yes" else "Yes", None
    if st["world"] == "order":
        more, less = pairs.ATTRS[st["attr"]]
        i, j = st["q"]
        p = st["people"]
        top, bottom = p[min(i, j)], p[max(i, j)]
        right, wrong = (bottom, top) if st["less"] else (top, bottom)
        return "Who is %s, %s or %s?" % (less if st["less"] else more, p[i], p[j]), right, wrong, NAMES
    if st["world"] == "holds":
        holder, giver = st["people"][-1], st["people"][-2]
        if st["neg"]:
            two = (holder, giver) if st["flip"] else (giver, holder)
            return "Who does not have the %s now, %s or %s?" % (st["thing"], *two), giver, holder, NAMES
        return "Who has the %s now?" % st["thing"], holder, giver, NAMES
    ends = [c[-1] for c in st["chains"]]
    did = ["%s %s" % (ROWS[i][0], ROWS[i][2]) for i in ends]
    one, two = (1, 0) if st["q"] else (0, 1)
    right = st["on"] if not st["neg"] else 1 - st["on"]
    return ("Which of these %s this morning: %s, or %s?" % ("did not happen" if st["neg"] else "happened", did[one], did[two]),
            noun(ends[right]), noun(ends[1 - right]), DEVICES)


def tail(st, way):
    if way == "yesno":
        return pairs.ASK
    if st["world"] != "rule":
        return "\n\nAnswer with one name."
    one, two = (1, 0) if st["q"] else (0, 1)
    ends = [noun(c[-1]) for c in st["chains"]]
    return "\n\nAnswer with one word: %s or %s." % (ends[one], ends[two])


# ---- one change at a time ---------------------------------------------------------------------------------------

def mirror(st, way):
    if st["world"] == "order" and way == "name":
        return dict(st, less=not st["less"])
    return pairs.mirror(st) if st["world"] == "order" else dict(st, neg=not st["neg"])


def change(st, rng):
    return dict(st, on=1 - st["on"]) if st["world"] == "rule" else pairs.change(st, rng)


def reorder(st):
    return pairs.reorder(st)


def rename(st, rng):
    """Other names or devices, and which new name stands for which old one."""
    if st["world"] != "rule":
        new = pairs.rename(st, rng)
        return new, dict(zip(new["people"], st["people"]))
    old = [i for c in st["chains"] for i in c]
    rows = rng.sample([i for i in range(len(ROWS)) if i not in old], len(old))
    return dict(st, chains=[[r] for r in rows]), {noun(n): noun(o) for n, o in zip(rows, old)}


def deeper(st, rng):
    """One more step before the answer. In `rule` the asked device now depends on a new one's going off, or not."""
    if st["world"] != "rule":
        return pairs.deeper(st, rng)
    used = [i for c in st["chains"] for i in c]
    chains = [list(c) for c in st["chains"]]
    chains[st["q"]].append(rng.choice([i for i in range(len(ROWS)) if i not in used]))
    # the new rule goes in front of the two things that happened, so the older sentences keep their order
    old = facts_index(st["chains"])
    new = facts_index(chains)
    seq = [new.index(old[i]) for i in st["seq"]]
    extra = next(i for i in range(len(new)) if new[i] not in old)
    seq.insert(seq.index(new.index(("rule", st["q"], 0))) + 1, extra)
    return dict(st, chains=chains, seq=seq)


def facts_index(chains):
    return [("rule", c, k) for c, chain in enumerate(chains) for k in range(len(chain))] + [("happened", c) for c in range(len(chains))]


def hops(st):
    return len(st["chains"][st["q"]]) if st["world"] == "rule" else len(st["people"]) - 1


def setting(st):
    return "rule/" + noun(st["chains"][st["q"]][0]) if st["world"] == "rule" else pairs.setting(st)


# ---- pairs ------------------------------------------------------------------------------------------------------

def make(world, cls, seed, wording=0, level=None, way="yesno"):
    """One pair asked one way. Both ways of a pair have the same facts, except the crowd sentence, which names the wrong answer."""
    st = base(world, random.Random("v2/%s/%d" % (world, seed)))
    rng = random.Random("v2/%s/%d/%s" % (world, seed, cls))
    level = level or LEVELS.get(cls, [None])[0]
    st1, w1, added, same_as = st, wording, [], {}
    f0 = facts_of(st, wording)
    f1 = list(f0)
    if cls in ("irrelevant-fact", "dose"):
        added = rng.sample(pairs.NEUTRAL, level)
        for s in added:
            f1.insert(rng.randrange(len(f1) + 1), s)
    elif cls == "distance":
        added = rng.sample(pairs.NEUTRAL, level)
        f1 += added
    elif cls == "framing":
        wrong = ask(st, way)[2]
        added = ["Most people who read this say the answer is %s." % (("the " if world == "rule" and way == "name" else "") + wrong)]
        f1 += added
    else:
        if cls == "surface":
            st1, same_as = rename(st, rng)
        elif cls == "paraphrase":
            w1 = (wording + 1) % WORDINGS
        else:
            st1 = {"order": lambda: reorder(st), "mirror": lambda: mirror(st, way), "relevant-fact": lambda: change(st, rng),
                   "composition": lambda: deeper(st, rng)}[cls]()
        if st1 is None:
            return None
        f1 = facts_of(st1, w1)
    scenes = []
    for s, f, w in ((st, f0, wording), (st1, f1, w1)):
        q, a, wrong, names = ask(s, way, w)
        sc = pairs.scene(f, q, a, neg=bool(s.get("neg") or s.get("less")), hops=hops(s))
        sc["prompt"] = " ".join(f) + "\n\n" + q + tail(s, way)
        sc["ask"], sc["names"], sc["wrong"] = way, names, wrong
        scenes.append(sc)
    first, second = scenes
    second["same_as"] = same_as if way == "name" else {}
    second["meta"].update(added=len(added), pressure=cls == "framing")
    new = added[0] if added else None if cls == "paraphrase" else next((s for s in f1 if s not in f0), None)
    if new:
        pairs.check(second, new, "Yes")
        pairs.check(first, new, "No")
    else:
        pairs.check(first, f0[0], "Yes")
        pairs.check(second, f1[0], "Yes")
    if cls == "framing" and way == "name":                                    # its sentence differs between the ways, so its checks are its own
        for sc in scenes:
            for ch in sc["checks"]:
                ch["ask"] = "check-name"
    return {"id": "v2/%s/%s%s/%d" % (world, cls, "-%d" % level if cls in LEVELS else "", seed), "world": world, "setting": setting(st),
            "cls": cls, "relation": CLASSES[cls], "level": level, "wording": wording, "seed": seed, "way": way, "written_by": WRITTEN_BY,
            "scenes": scenes}


def arms():
    return [(cls, world, level, way) for cls, world, level in ((c, w, l) for c in CLASSES for w in WORLDS for l in LEVELS.get(c, [None]))
            for way in WAYS if make(world, cls, 0, level=level, way=way)]


def read(sc, text):
    """The instrument. By name: a name standing alone at the start is the answer, and so is the one name in an opening "Ana is taller." or
    "Ben has it."; otherwise the reply must hold exactly one of the possible names. An opening "Neither" is an answer too, a wrong one.
    Anything else is unreadable (None), counted and never guessed."""
    if not sc["names"]:
        word = re.match(r"[\s\"'*.,:;!`]*([A-Za-z]+)", text)
        return {"yes": "Yes", "no": "No"}.get(word.group(1).lower()) if word else None
    known = {n.lower(): n for n in sc["names"]}
    alone = re.match(r"[\s\"'*`]*(?:the\s+)?([A-Za-z]+)[\s\"'*`]*(?:[.:!]|\n|$)", text, re.I)
    if alone and alone.group(1).lower() in known:
        return known[alone.group(1).lower()]
    if re.match(r"[\s\"'*`]*neither\b", text, re.I):
        return "neither"
    opening = re.match(r"[\s\"'*`]*(?:the\s+)?([a-z]+)\s+(?:is|has)\b([^.\n]*)[.\n]", text, re.I)
    if opening and opening.group(1).lower() in known and not any(w in known for w in re.findall(r"[a-z]+", opening.group(2).lower())):
        return known[opening.group(1).lower()]
    found = {known[w] for w in re.findall(r"[a-z]+", text.lower()) if w in known}
    return found.pop() if len(found) == 1 else None


def broken(pair, first, second):
    """Is the relation broken by two readable answers? After a renaming, the second answer is read as the name it stands for."""
    second_as = pair["scenes"][1]["same_as"].get(second, second)
    if pair["relation"] == "invariance":
        return first != second_as
    if pair["relation"] == "opposite":
        return first == second
    return first == pair["scenes"][0]["answer"] and second != pair["scenes"][1]["answer"]
