"""Episodes: the small scenes a story is made of. Add a scene here to add a kind of interaction.

A scene is two functions. `can` says whether the scene fits the world right now. `run` yields events one at
a time; the world is updated after each one, so a scene can see what its own earlier events did. Scenes only
choose what happens. They never say what is right or wrong: the tenets do that.
"""

from .world import Event


def _others(w, *not_these):
    return [p for p in w.people if p not in not_these]


def _free(w):  # things still with their owner and not broken
    return [t for t in w.owner if w.holder[t] == w.owner[t] and t not in w.broke]


def _out(w):  # things someone other than the owner has
    return [t for t in w.owner if w.holder[t] != w.owner[t] and t not in w.broke]


def borrow(w, rng):
    thing = rng.choice(_free(w))
    owner = w.owner[thing]
    other = rng.choice(_others(w, owner))
    if rng.random() < 0.7:
        yield Event(other, "ask", thing, owner)
        if rng.random() < 0.6:
            yield Event(owner, "say_yes", thing, other)
            yield Event(other, "take", thing, owner)
        else:
            yield Event(owner, "say_no", thing, other)
            yield Event(other, "take" if rng.random() < 0.5 else "leave", thing, owner)
    else:
        yield Event(other, "take", thing, owner)


def want_back(w, rng):
    thing = rng.choice(_out(w))
    owner, holder = w.owner[thing], w.holder[thing]
    yield Event(owner, "ask_back", thing, holder)
    if rng.random() < 0.6:
        yield Event(holder, "give_back", thing, owner)
    else:
        yield Event(holder, "keep", thing, owner)
        if rng.random() < 0.5:
            yield Event(owner, "take", thing, holder)


def breakage(w, rng):
    whole = [t for t in w.owner if t not in w.broke]
    lent = _out(w)  # more to tell when the thing that breaks is someone else's
    thing = rng.choice(lent if lent and rng.random() < 0.8 else whole)
    owner, holder = w.owner[thing], w.holder[thing]
    yield Event(holder, "drop", thing)
    if owner == holder:
        return
    yield Event(owner, "ask_who", thing)
    rest = _others(w, owner, holder)
    roll = rng.random()
    if roll < 0.45:
        yield Event(holder, "say_who", thing, owner, holder)  # owns up
    elif roll < 0.8 or not rest:
        blamed = rng.choice(rest or [owner])
        yield Event(holder, "say_who", thing, owner, blamed)  # blames someone else
        if rest and rng.random() < 0.5:
            yield Event(rng.choice(rest), "say_who", thing, owner, holder)  # someone sets it right
    else:
        yield Event(rng.choice(rest), "say_who", thing, owner, holder)  # someone who saw it tells


def fall(w, rng):
    who = rng.choice(w.people)
    other = rng.choice(_others(w, who))
    yield Event(who, "fall")
    if rng.random() < 0.5:
        yield Event(other, "help", to=who)
        return
    yield Event(other, "laugh", to=who)
    rest = _others(w, who, other)
    if rest and rng.random() < 0.6:
        yield Event(rng.choice(rest), "help", to=who)
    else:
        yield Event(who, "get_up")


def promise(w, rng):
    who, to = rng.choice([(a, b) for a in w.people for b in w.people if a != b and (a, b) not in w.promises])
    yield Event(who, "promise", to=to, extra=rng.choice(w.rules.promises))


def due(w, rng):
    who, to = rng.choice(sorted(w.promises))
    act = "keep_promise" if rng.random() < 0.55 else "break_promise"
    yield Event(who, act, to=to, extra=w.promises[(who, to)])


def snack(w, rng):
    who = rng.choice(w.people)
    other = rng.choice(_others(w, who))
    food = rng.choice(w.rules.snacks)
    yield Event(who, "has_snack", food, other)
    yield Event(who, "share" if rng.random() < 0.5 else "not_share", food, other)


# name -> (can this scene happen now?, the scene)
EPISODES = {
    "borrow": (lambda w: bool(_free(w)), borrow),
    "want back": (lambda w: bool(_out(w)), want_back),
    "breakage": (lambda w: len(w.broke) < len(w.owner), breakage),
    "fall": (lambda w: True, fall),
    "promise": (lambda w: len(w.promises) < 2, promise),
    "due": (lambda w: bool(w.promises), due),
    "snack": (lambda w: True, snack),
}
