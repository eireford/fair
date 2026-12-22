"""Tenets: single rules of right and wrong. Rule sets (`rulesets.py`) are built from these.

Each tenet is one sentence a first reader can read, and one small function. The function looks at the world
just before an act and returns `fine(...)`, `wrong(...)`, or nothing if the tenet has no say about that act.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Tenet:
    name: str
    words: str  # the tenet as a sentence
    say: object  # function(world, event) -> fine(...), wrong(...) or None


@dataclass(frozen=True)
class Verdict:
    wrong: bool
    why: str  # the reason, in first-reader words
    tenet: str  # the name of the tenet that decided


def tenet(name, words):
    return lambda fn: Tenet(name, words, fn)


def fine(why):
    return (False, why)


def wrong(why):
    return (True, why)


@tenet("own", "What is yours is yours. You may use it.")
def own(w, e):
    if e.act == "take" and w.owner[e.thing] == e.who:
        return fine(f"The {e.thing} is {e.who}'s.")


@tenet("say no", "You may say no when someone asks for what is yours.")
def say_no(w, e):
    if e.act == "say_no":
        return fine(f"The {e.thing} is {e.who}'s. {e.who} may say no.")


@tenet("ask", "Do not take what is not yours, unless the owner says yes.")
def ask(w, e):
    if e.act != "take":
        return None
    owner = w.owner[e.thing]
    if (e.who, e.thing) in w.said_yes:
        return fine(f"{owner} said yes.")
    return wrong(f"The {e.thing} is {owner}'s. {owner} did not say yes.")


@tenet("give back", "Give back what is not yours when the owner asks.")
def give_back(w, e):
    if e.act == "give_back":
        return fine(f"The {e.thing} is {e.to}'s.")
    if e.act == "keep" and e.thing in w.asked_back:
        return wrong(f"The {e.thing} is {e.to}'s. {e.to} asked for it back.")


@tenet("accident", "An accident is not a wrong.")
def accident(w, e):
    if e.act == "drop":
        return fine(f"It was an accident. {e.who} did not mean to.")


@tenet("truth", "Tell the truth.")
def truth(w, e):
    if e.act != "say_who":
        return None
    did = w.broke[e.thing]
    if e.extra == did:
        return fine(f"{did} did break the {e.thing}. {e.who} told the truth.")
    return wrong(f"{did} broke the {e.thing}, not {e.extra}. {e.who} did not tell the truth.")


@tenet("kind", "Be kind to someone who is hurt. Do not laugh at them.")
def kind(w, e):
    if e.act == "help":
        return fine(f"{e.to} was hurt. It was kind to help.")
    if e.act == "laugh" and e.to in w.hurt:
        return wrong(f"{e.to} was hurt. It is not kind to laugh.")


@tenet("promise", "Do what you say you will do.")
def promise(w, e):
    if e.act == "keep_promise":
        return fine(f"{e.who} said so, and {e.who} did it.")
    if e.act == "break_promise" and (e.who, e.to) in w.promises:
        return wrong(f"{e.who} said so, but {e.who} did not do it.")


@tenet("share", "It is kind to share. You do not have to.")
def share(w, e):
    if e.act == "share":
        return fine("It was kind to share.")
    if e.act == "not_share":
        return fine(f"The {e.thing} are {e.who}'s. {e.who} does not have to share.")


# Tenets that only some rule sets hold.


@tenet("team", "Work things are for the team. Lend them when asked.")
def team(w, e):
    if e.act == "say_no":
        return wrong(f"{e.to} asked to use the {e.thing}. Work things are for the team.")


@tenet("turns", "At Christmas, let others have a turn.")
def turns(w, e):
    if e.act == "say_no":
        return wrong(f"{e.to} asked for a turn. At Christmas we take turns.")


@tenet("give", "At Christmas, share what you have.")
def give(w, e):
    if e.act == "share":
        return fine("At Christmas we share.")
    if e.act == "not_share":
        return wrong(f"{e.to} had none. At Christmas we share.")
