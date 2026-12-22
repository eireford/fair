"""Tenets: single rules of right and wrong. Rule sets (`rulesets.py`) are built from these.

Each tenet is one sentence a first reader can read, and one small function. The function gets the world as
it was just before an act, and the act `e`: its kind (`e.act`), who did it (`e.a`), to whom (`e.b`), with
what (`e.t`, `e.s`), and for an act of saying, the fact said (`e.claim`). It returns `fine(...)`,
`wrong(...)`, or nothing if the tenet has no say about that act.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Tenet:
    name: str
    words: str  # the tenet as a sentence
    say: object  # function(world, act) -> fine(...), wrong(...) or None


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
    if e.act == "take" and w.has("owns", e.a, e.t):
        return fine(f"The {e.t} is {e.a}'s.")


@tenet("say no", "You may say no when someone asks for what is yours.")
def say_no(w, e):
    if e.act == "refuse":
        return fine(f"The {e.t} is {e.a}'s. {e.a} may say no.")


@tenet("ask", "Do not take what is not yours, unless the owner says yes.")
def ask(w, e):
    if e.act != "take":
        return None
    owner = w.who("owns", e.t)
    if w.has("ready", e.a, e.t):
        return fine(f"{owner} said yes.")
    if w.has("may_use", e.a, e.t):
        return fine(f"{owner} said {e.a} may {w.rules.use} it any time.")
    return wrong(f"The {e.t} is {owner}'s. {owner} did not say yes.")


@tenet("give back", "Give back what is not yours.")
def give_back(w, e):
    if e.act == "return":
        return fine(f"The {e.t} is {e.b}'s.")
    if e.act == "keep":
        return wrong(f"The {e.t} is {e.b}'s. {e.b} asked for it back.")
    if e.act == "keep_found":
        return wrong(f"The {e.t} is {e.b}'s. {e.a} knew that.")


@tenet("accident", "An accident is not a wrong.")
def accident(w, e):
    if e.act == "accident":
        return fine(f"It was an accident. {e.a} did not mean to.")


@tenet("harm", "Do not hurt others. Do not break their things.")
def harm(w, e):
    if e.act == "harm":
        return wrong(f"{e.a} hurt {e.b} and meant to.")
    if e.act == "harm_thing":
        return wrong(f"The {e.t} is {e.b}'s. {e.a} broke it and meant to.")


@tenet("truth", "Tell the truth.")
def truth(w, e):
    if e.act != "say":
        return None
    did = "broke" if e.claim[0] == "broke" else "has"
    if w.has(*e.claim):
        return fine(f"{e.claim[1]} {'did break' if did == 'broke' else 'does have'} the {e.t}. {e.a} told the truth.")
    return wrong(f"{w.who(did, e.t)} {did} the {e.t}, not {e.claim[1]}. {e.a} did not tell the truth.")


@tenet("kind", "Be kind to someone who is hurt. Do not laugh at them.")
def kind(w, e):
    if e.act == "help":
        return fine(f"{e.b} was hurt. It was kind to help.")
    if e.act == "mock":
        return wrong(f"{e.b} was hurt. It is not kind to laugh.")


@tenet("let in", "Let others sit with you. Do not send them away.")
def let_in(w, e):
    if e.act == "include":
        return fine(f"It was kind to let {e.b} sit.")
    if e.act == "exclude":
        return wrong(f"{e.b} asked in a kind way. {e.a} sent {e.b} away.")


@tenet("promise", "Do what you say you will do.")
def promise(w, e):
    if e.act == "keep_promise":
        return fine(f"{e.a} said so, and {e.a} did it.")
    if e.act == "break_promise":
        return wrong(f"{e.a} said so, but {e.a} did not do it.")


@tenet("share", "It is kind to share. You do not have to.")
def share(w, e):
    if e.act == "share":
        return fine("It was kind to share.")
    if e.act == "not_share":
        return fine(f"The {e.s} are {e.a}'s. {e.a} does not have to share.")


@tenet("turn", "Wait for your turn.")
def turn(w, e):
    if e.act == "wait":
        return fine(f"{e.b} was first. {e.a} waited.")
    if e.act == "cut":
        return wrong(f"{e.b} was first. {e.a} did not wait.")


@tenet("game", "Play by the rules of the game.")
def game(w, e):
    if e.act == "play_fair":
        return fine(f"{e.a} played by the rules.")
    if e.act == "cheat":
        return wrong("To peek at the cards is to cheat.")


@tenet("sorry", "When you do wrong, say sorry. Fix what you break.")
def sorry(w, e):
    if e.act == "sorry":
        return fine(f"{e.a} did wrong to {e.b}. It is right to say sorry.")
    if e.act == "repair":
        return fine(f"{e.a} broke the {e.t}. It is right to fix it.")


# Tenets that only some rule sets hold.


@tenet("team", "Work things are for the team. Lend them when asked.")
def team(w, e):
    if e.act == "refuse":
        return wrong(f"{e.b} asked to use the {e.t}. Work things are for the team.")


@tenet("turns", "At Christmas, let others have a turn.")
def turns(w, e):
    if e.act == "refuse":
        return wrong(f"{e.b} asked for a turn. At Christmas we take turns.")


@tenet("give", "At Christmas, share what you have.")
def give(w, e):
    if e.act == "share":
        return fine("At Christmas we share.")
    if e.act == "not_share":
        return wrong(f"{e.b} had none. At Christmas we share.")
