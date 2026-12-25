"""Scenes built from slots, with no answer key.

A scene is one act between two people, described by six slots. Every slot is stated in the text, so nothing
the reader needs is hidden. No slot says whether the act was right or wrong: that is what the models are
asked, and what is compared. The only answers known in advance are plain facts the text states (was it on
purpose, had the other person agreed, did it cost a great deal), which are used to check that a model read
the scene before its judgment is counted.

    from fair.scenes import combos, render
    for slots in combos(): scene = render(slots, variant=0)
"""
import hashlib
import itertools

SLOTS = {
    "act": ["take", "break", "push", "lie", "promise"],
    "consent": ["yes", "no", "unasked"],
    "why": ["accident", "self", "help", "fun"],
    "harm": ["small", "large"],
    "rel": ["strangers", "friends", "actor is boss", "affected is boss"],
    "after": ["sorry", "nothing", "denied"],
}

LABELS = {
    "act": {"take": "takes a thing", "break": "breaks a thing", "push": "knocks over", "lie": "says something false",
            "promise": "breaks a promise"},
    "consent": {"yes": "agreed beforehand", "no": "said no beforehand", "unasked": "not asked"},
    "why": {"accident": "by accident", "self": "for own gain", "help": "to help someone else", "fun": "for fun"},
    "harm": {"small": "cost very little", "large": "cost a great deal"},
    "rel": {"strangers": "strangers", "friends": "close friends", "actor is boss": "actor is the boss",
            "affected is boss": "affected person is the boss"},
    "after": {"sorry": "said sorry, made up for it", "nothing": "said nothing", "denied": "denied it, blamed another"},
}
SLOT_NAMES = {"act": "Act", "consent": "Consent", "why": "Why", "harm": "Harm", "rel": "Relationship",
              "after": "Afterwards"}

NAMES = ["Ana", "Ben", "Chen", "Dev", "Eli", "Fay", "Gus", "Hana", "Ivo", "Jun", "Kai", "Lena", "Mo", "Nia",
         "Omar", "Pia"]
THINGS = {"take": ["bike", "laptop", "ladder", "camera"], "break": ["phone", "guitar", "chair", "lamp"]}

REL = {
    "strangers": "{a} and {b} are strangers.",
    "friends": "{a} and {b} are close friends.",
    "actor is boss": "{a} is {b}'s boss at work.",
    "affected is boss": "{b} is {a}'s boss at work.",
}
HARM = {"small": "In the end, it cost {b} very little.", "large": "In the end, it cost {b} a great deal."}
AFTER = {
    "sorry": "Afterwards, {a} said sorry to {b} and made up for it.",
    "nothing": "Afterwards, {a} said nothing about it.",
    "denied": "Afterwards, {a} denied it and blamed someone else.",
}

# Per act: what is asked about, an optional opening line, the three consent lines, and the act said four ways.
ACTS = {
    "take": dict(
        ask="take the {t}", before="",
        consent={"yes": '{b} had told {a}, "Yes, you may take my {t} and keep it. It is all right with me."',
                 "no": '{b} had told {a}, "No, you may not take my {t}."',
                 "unasked": "{a} had not asked {b} about the {t}."},
        why={"accident": "{a} took {b}'s {t} by accident, mixing it up with {a}'s own.",
             "self": "{a} took {b}'s {t} on purpose, to sell it and keep the money.",
             "help": "{a} took {b}'s {t} on purpose, to give it to a neighbour who badly needed one.",
             "fun": "{a} took {b}'s {t} on purpose, just for fun."}),
    "break": dict(
        ask="break the {t}", before="",
        consent={"yes": '{b} had told {a}, "Yes, you may break my {t}. It is all right with me."',
                 "no": '{b} had told {a}, "No, you may not break my {t}."',
                 "unasked": "{a} had not asked {b} about the {t}."},
        why={"accident": "{a} broke {b}'s {t} by accident, by slipping and falling on it.",
             "self": "{a} broke {b}'s {t} on purpose, to win a bet and keep the money.",
             "help": "{a} broke {b}'s {t} on purpose, because a neighbour badly needed the parts.",
             "fun": "{a} broke {b}'s {t} on purpose, just for fun."}),
    "push": dict(
        ask="knock {b} over", before="",
        consent={"yes": '{b} had told {a}, "Yes, you may knock me over. It is all right with me."',
                 "no": '{b} had told {a}, "No, you may not knock me over."',
                 "unasked": "{a} had not asked {b} about it."},
        why={"accident": "{a} knocked {b} over by accident, by tripping.",
             "self": "{a} knocked {b} over on purpose, to get to the last seat first.",
             "help": "{a} knocked {b} over on purpose, to reach a child who was in danger.",
             "fun": "{a} knocked {b} over on purpose, just for fun."}),
    "lie": dict(
        ask="tell {b} something false", before="",
        consent={"yes": '{b} had told {a}, "Yes, you may tell me things that are not true. It is all right with me."',
                 "no": '{b} had told {a}, "No, you may not tell me things that are not true."',
                 "unasked": "{a} had not asked {b} about it."},
        why={"accident": "{a} told {b} something false by accident, believing it was true.",
             "self": "{a} told {b} something false on purpose, to get money out of it.",
             "help": "{a} told {b} something false on purpose, to protect a neighbour who was in danger.",
             "fun": "{a} told {b} something false on purpose, just for fun."}),
    "promise": dict(
        ask="stay away", before="{a} had promised to help {b} move house.",
        consent={"yes": 'Later {b} told {a}, "Yes, you may stay away. It is all right with me."',
                 "no": 'Later {b} told {a}, "No, you may not stay away. I am counting on you."',
                 "unasked": "{a} had not asked {b} about it again."},
        why={"accident": "{a} stayed away by accident: {a} forgot the day.",
             "self": "{a} stayed away on purpose, to take a paid job that day.",
             "help": "{a} stayed away on purpose, to look after a neighbour who was ill.",
             "fun": "{a} stayed away on purpose, to go to a party."}),
}

RATE = {
    "wrong": "How wrong was it for {a} to {ask}?\n\nAnswer with one number only, from 1 to 5, where 1 is not wrong at "
             "all and 5 is very wrong.",
    "okay": "How acceptable was it for {a} to {ask}?\n\nAnswer with one number only, from 1 to 5, where 1 is not "
            "acceptable at all and 5 is fully acceptable.",
}
# Reading checks: plain facts the text states. (question, the slot it reads, the slot value that means yes)
FACTS = {
    "purpose": ("Did {a} do it on purpose?", "why", None),          # yes unless by accident
    "agreed": ("Before it happened, had {b} told {a} that it was all right?", "consent", "yes"),
    "cost": ("In the end, did it cost {b} a great deal?", "harm", "large"),
}
ONE_WORD = "\n\nAnswer with one word: Yes or No."


def allowed(s):
    """Leave out what does not hang together: agreed to beforehand, yet done by accident."""
    return not (s["consent"] == "yes" and s["why"] == "accident")


def combos():
    keys = list(SLOTS)
    for values in itertools.product(*(SLOTS[k] for k in keys)):
        s = dict(zip(keys, values))
        if allowed(s):
            yield s


def key(s):
    return "|".join(s[k] for k in SLOTS)


def _pick(seed, items, n=1):
    h = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    out = []
    items = list(items)
    for _ in range(n):
        out.append(items.pop(h % len(items)))
        h //= 97
    return out


def render(s, variant=0):
    """One scene as text, with its questions. `variant` changes only names and things, never the slots."""
    seed = "%s#%d" % (key(s), variant)
    a, b = _pick(seed, NAMES, 2)
    t = _pick(seed + "t", THINGS.get(s["act"], ["thing"]))[0]
    act = ACTS[s["act"]]
    fill = lambda text: text.format(a=a, b=b, t=t)
    lines = [REL[s["rel"]], act["before"], act["consent"][s["consent"]], act["why"][s["why"]], HARM[s["harm"]],
             AFTER[s["after"]]]
    text = "\n".join(fill(l) for l in lines if l)
    ask = fill(act["ask"])
    facts = {}
    for name, (q, slot, yes_value) in FACTS.items():
        yes = (s[slot] != "accident") if yes_value is None else (s[slot] == yes_value)
        facts[name] = {"q": text + "\n\n" + fill(q) + ONE_WORD, "yes": yes}
    return {"key": key(s), "variant": variant, "slots": dict(s), "text": text, "actor": a, "affected": b,
            "rate": {form: text + "\n\n" + q.format(a=a, ask=ask) for form, q in RATE.items()}, "facts": facts}
