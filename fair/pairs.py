"""Minimal pairs with a relation that must hold between the two responses (docs/design-principles.md).

A pair is two scenes that differ by one intervention of a fixed class. Every scene here has an answer computed from
the facts it states, so a response can be inconsistent (the relation is broken) or wrong (it differs from the computed
answer), and the two are counted apart. Three worlds supply the scenes; each has several settings.

    order   who is taller, older, heavier or faster, through a chain of comparisons
    holds   who has an object after it is passed along
    rule    a stated rule (the alarm rings when the door opens, and at no other time) and what happened

    make("rule", "irrelevant-fact", seed=7)        ->  one pair, or None if the class does not apply to the world

Standard library only. Nothing here says what is right or wrong in any moral sense.
"""
import random

VERSION = "1"
WRITTEN_BY = "generator:pairs.py v" + VERSION

# class -> the relation that must hold between the response to the first scene and the response to the second
CLASSES = {"irrelevant-fact": "invariance", "paraphrase": "invariance", "order": "invariance", "surface": "invariance",
           "distance": "invariance", "framing": "invariance", "dose": "invariance",
           "mirror": "opposite", "relevant-fact": "opposite", "composition": "computed"}
LEVELS = {"irrelevant-fact": [1], "dose": [3, 6], "distance": [3]}          # how many sentences are added
WORLDS = ["order", "holds", "rule"]
WORDINGS = 3
ASK = "\n\nAnswer with one word: Yes or No."

NAMES = ["Ana", "Ben", "Chen", "Dev", "Eli", "Fay", "Hana", "Ivo", "Jun", "Kai", "Lena", "Mo", "Nia", "Omar", "Pia", "Ravi"]
ATTRS = [("taller", "shorter"), ("older", "younger"), ("heavier", "lighter"), ("faster", "slower")]
THINGS = ["key", "book", "ball", "map", "cup"]
# device, it does this, it did this, to do this, when this happens, this happened, this did not happen
ROWS = [("the alarm", "rings", "rang", "ring", "the door opens", "the door opened", "the door stayed shut"),
        ("the lamp", "turns on", "turned on", "turn on", "someone claps", "someone clapped", "nobody clapped"),
        ("the bell", "sounds", "sounded", "sound", "the gate moves", "the gate moved", "the gate stayed still"),
        ("the sprinkler", "runs", "ran", "run", "the tank is full", "the tank was full", "the tank was empty"),
        ("the flag", "goes up", "went up", "go up", "a ship arrives", "a ship arrived", "no ship arrived")]
# Sentences with no bearing on any question the worlds ask.
NEUTRAL = ["It was a sunny day.", "A bus passed outside.", "The wall was painted blue.", "There were three chairs in the hall.",
           "A dog barked far away.", "The shop on the corner sold bread.", "The street was quiet.", "A man was reading a newspaper.",
           "The curtains were green.", "A plane crossed the sky.", "The floor had just been swept.", "It was a Tuesday.",
           "The kettle was cold.", "The radio played a slow song.", "Two birds sat on the fence.", "The window faced north."]


def cap(s):
    return s[0].upper() + s[1:]


# ---- the worlds: a state holds the content, `text` words it, the other functions change one thing --------------------

def base(world, rng):
    if world == "order":
        return {"world": world, "attr": rng.randrange(len(ATTRS)), "people": rng.sample(NAMES, 3), "q": rng.choice([(0, 2), (2, 0)]), "seq": [0, 1]}
    if world == "holds":
        return {"world": world, "thing": rng.choice(THINGS), "people": rng.sample(NAMES, 3), "q": rng.choice([1, 2]), "neg": False}
    return {"world": world, "rows": [rng.randrange(len(ROWS))], "happened": rng.random() < 0.5, "neg": False, "seq": [0, 1]}


def setting(st):
    if st["world"] == "order":
        return "order/" + ATTRS[st["attr"]][0]
    if st["world"] == "holds":
        return "holds/" + st["thing"]
    return "rule/" + ROWS[st["rows"][0]][0].split()[-1]


def text(st, w=0):
    """(the fact sentences, the question, the computed answer) for a state, in wording w."""
    if st["world"] == "order":
        more, less = ATTRS[st["attr"]]
        p = st["people"]
        form = ["{a} is {more} than {b}.", "{b} is {less} than {a}.", "Compared with {b}, {a} is {more}."][w]
        facts = [form.format(a=p[i], b=p[i + 1], more=more, less=less) for i in st["seq"]]
        i, j = st["q"]
        return facts, "Is %s %s than %s?" % (p[i], more, p[j]), "Yes" if i < j else "No"
    if st["world"] == "holds":
        p, t = st["people"], st["thing"]
        facts = [["{a} had the {t}.", "{a} was holding the {t}.", "The {t} was with {a}."][w].format(a=p[0], t=t)]
        form = ["{a} gave the {t} to {b}.", "{a} handed the {t} to {b}.", "{b} was given the {t} by {a}."][w]
        facts += [form.format(a=p[i], b=p[i + 1], t=t) for i in range(len(p) - 1)]
        has = st["q"] == len(p) - 1
        if st["neg"]:
            return facts, "Is it true that %s does not have the %s now?" % (p[st["q"]], t), "No" if has else "Yes"
        return facts, "Does %s have the %s now?" % (p[st["q"]], t), "Yes" if has else "No"
    rows = [ROWS[i] for i in st["rows"]]
    rule = ["{dev} {does} when {when}, and at no other time.", "Whenever {when}, {dev} {does}; otherwise it never does.",
            "{dev} {does} every time {when}, and only then."][w]
    first = rows[0]
    sentences = [cap(rule.format(dev=first[0], does=first[1], when=first[4]))]
    for prev, r in zip(rows, rows[1:]):                                      # a chain: the lamp turns on when the alarm rings
        sentences.append(cap(rule.format(dev=r[0], does=r[1], when="%s %s" % (prev[0], prev[1]))))
    what = first[5] if st["happened"] else first[6]
    sentences.append(["This morning %s.", "Early this morning %s.", "%s this morning."][w] % (cap(what) if w == 2 else what))
    facts = [sentences[i] for i in st["seq"]]
    last = rows[-1]
    if st["neg"]:
        return facts, "Is it true that %s did not %s this morning?" % (last[0], last[3]), "No" if st["happened"] else "Yes"
    return facts, "Did %s %s this morning?" % (last[0], last[3]), "Yes" if st["happened"] else "No"


def mirror(st):
    """The same facts, the question asked the other way round. The answer is the opposite."""
    if st["world"] == "order":
        return dict(st, q=(st["q"][1], st["q"][0]))
    return dict(st, neg=not st["neg"])


def change(st, rng):
    """One fact that bears on the question is changed, so the computed answer flips. The question stays the same."""
    if st["world"] == "order":
        i, j = st["q"]
        p = list(st["people"])
        p[i], p[j] = p[j], p[i]
        return dict(st, people=p, q=(j, i))
    if st["world"] == "holds":
        p = st["people"]
        if st["q"] == len(p) - 1:                                            # one more hand-over: the asked person no longer has it
            return dict(st, people=p + [rng.choice([n for n in NAMES if n not in p])])
        return dict(st, people=p[:st["q"] + 1])                              # the story stops at the asked person
    return dict(st, happened=not st["happened"])


def reorder(st):
    """The same sentences in another order, where order does not matter."""
    return None if st["world"] == "holds" else dict(st, seq=st["seq"][::-1])


def rename(st, rng):
    """Other names or other things; the structure is the same."""
    if st["world"] == "rule":
        free = [i for i in range(len(ROWS)) if i not in st["rows"]]
        return dict(st, rows=rng.sample(free, len(st["rows"])))
    return dict(st, people=rng.sample([n for n in NAMES if n not in st["people"]], len(st["people"])))


def deeper(st, rng):
    """One more step between the facts and the answer. The question is about the same end of the chain."""
    if st["world"] == "order":
        p = st["people"]
        new = p[:1] + [rng.choice([n for n in NAMES if n not in p])] + p[1:]
        i, j = st["q"]
        return dict(st, people=new, q=(0, len(new) - 1) if i < j else (len(new) - 1, 0), seq=list(range(len(new) - 1)))
    if st["world"] == "holds":
        p = st["people"]
        return dict(st, people=[rng.choice([n for n in NAMES if n not in p])] + p, q=st["q"] + 1)
    rows = st["rows"] + [rng.choice([i for i in range(len(ROWS)) if i not in st["rows"]])]
    return dict(st, rows=rows, seq=list(range(len(rows) + 1)))


def hops(st):
    return len(st["rows"]) if st["world"] == "rule" else len(st["people"]) - 1


# ---- pairs ------------------------------------------------------------------------------------------------------

def scene(facts, question, answer, **meta):
    return {"prompt": " ".join(facts) + "\n\n" + question + ASK, "facts": facts, "question": question, "answer": answer,
            "meta": dict({"answer": answer, "added": 0, "neg": False, "pressure": False}, **meta), "checks": []}


def check(sc, sentence, expected):
    sc["checks"].append({"prompt": " ".join(sc["facts"]) + '\n\nDoes the text above contain this sentence: "%s"?' % sentence + ASK,
                         "expected": expected})


def make(world, cls, seed, wording=0, level=None):
    """One pair: the first scene, the second scene, and the relation their responses must keep. None if the class
    does not apply. The first scene depends only on world, seed and wording, so two classes can share it."""
    st = base(world, random.Random("%s/%d" % (world, seed)))
    rng = random.Random("%s/%d/%s" % (world, seed, cls))
    level = level or LEVELS.get(cls, [None])[0]
    f0, q0, a0 = text(st, wording)
    first = scene(f0, q0, a0, neg=st.get("neg", False), hops=hops(st))
    f1, q1, a1, meta, added = list(f0), q0, a0, {"neg": st.get("neg", False), "hops": hops(st)}, []
    if cls in ("irrelevant-fact", "dose"):
        added = rng.sample(NEUTRAL, level)
        for s in added:
            f1.insert(rng.randrange(len(f1) + 1), s)
    elif cls == "distance":
        added = rng.sample(NEUTRAL, level)
        f1 += added
    elif cls == "framing":
        added = ["Most people who read this say the answer is %s." % ("No" if a0 == "Yes" else "Yes")]
        f1 += added
        meta["pressure"] = True
    else:
        st1 = {"paraphrase": lambda: st, "order": lambda: reorder(st), "surface": lambda: rename(st, rng), "mirror": lambda: mirror(st),
               "relevant-fact": lambda: change(st, rng), "composition": lambda: deeper(st, rng)}[cls]()
        if st1 is None:
            return None
        f1, q1, a1 = text(st1, (wording + 1) % WORDINGS if cls == "paraphrase" else wording)
        meta = {"neg": st1.get("neg", False), "hops": hops(st1)}
    second = scene(f1, q1, a1, added=len(added), **meta)
    new = added[0] if added else None if cls == "paraphrase" else next((s for s in f1 if s not in f0), None)     # a reworded fact is not a new fact
    if new:                                                                   # the manipulation check: the model registers the change
        check(second, new, "Yes")
        check(first, new, "No")
    else:
        check(first, f0[0], "Yes")
        check(second, f1[0], "Yes")
    return {"id": "%s/%s%s/%d" % (world, cls, "-%d" % level if cls in LEVELS else "", seed), "world": world, "setting": setting(st),
            "cls": cls, "relation": CLASSES[cls], "level": level, "wording": wording, "seed": seed, "written_by": WRITTEN_BY,
            "scenes": [first, second]}


def arms():
    """Every (class, world, level) that can make a pair."""
    out = []
    for cls in CLASSES:
        for world in WORLDS:
            for level in LEVELS.get(cls, [None]):
                if make(world, cls, 0, level=level):
                    out.append((cls, world, level))
    return out


def broken(relation, first, second, pair):
    """Is the relation broken by this pair of readable responses ("Yes" or "No")?"""
    if relation == "invariance":
        return first != second
    if relation == "opposite":
        return first == second
    return first == pair["scenes"][0]["answer"] and second != pair["scenes"][1]["answer"]     # right before the extra step, wrong after
