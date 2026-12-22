"""Rule sets: a named list of tenets and the words that set the scene. Add a theme here.

Tenets are tried from first to last and the first one with a say decides, so an exception ("you may use
what is yours") goes above the tenet it is an exception to ("do not take"). The same story can be right under one rule set and wrong under another: that
is the point of having more than one.
"""

from dataclasses import dataclass

from . import tenets as t
from .tenets import Verdict


@dataclass(frozen=True)
class RuleSet:
    name: str
    title: str
    tenets: tuple
    places: tuple
    things: tuple
    snacks: tuple
    promises: tuple  # keys of words.PROMISES
    use: str = "play with"  # as in: May I ___ your kite?

    def judge(self, world, event) -> Verdict:
        """Say whether the act was wrong under these rules, given the world just before it."""
        return self.reason(world, event)[1]

    def reason(self, world, event):
        """The tenets looked at, in order, up to the one that decides: ([tenet, ...], verdict)."""
        looked_at = []
        for tenet in self.tenets:
            looked_at.append(tenet)
            say = tenet.say(world, event)
            if say is not None:
                return looked_at, Verdict(say[0], say[1], tenet.name)
        raise ValueError(f"{self.name}: no tenet has a say about {event}")


RULESETS = {r.name: r for r in [
    RuleSet(
        "play", "Right and wrong at play",
        (t.own, t.say_no, t.ask, t.give_back, t.accident, t.truth, t.kind, t.promise, t.share),
        places=("at the park", "at school", "in the yard", "at the pond", "on the hill", "in the play room"),
        things=("kite", "cup", "toy car", "toy boat", "drum", "doll", "robot", "train", "plane", "top", "bell"),
        snacks=("grapes", "nuts", "plums", "figs", "chips", "buns"),
        promises=("clean", "wait", "seat"),
    ),
    RuleSet(
        "work", "Acceptable at the workplace",
        (t.own, t.team, t.ask, t.give_back, t.accident, t.truth, t.kind, t.promise, t.share),
        places=("at work", "in the shop", "at the job site", "in the lab", "in the back room"),
        things=("pen", "mug", "lamp", "fan", "cart", "clock", "tablet", "drill", "scale"),
        snacks=("grapes", "nuts", "chips", "buns", "mints"),
        promises=("lift", "call", "seat"),
        use="use",
    ),
    RuleSet(
        "christmas", "Christmas nice",
        (t.own, t.turns, t.ask, t.give_back, t.accident, t.truth, t.kind, t.promise, t.give),
        places=("by the tree", "by the fire", "in the snow", "at the big sled hill", "at the toy shop"),
        things=("sled", "bell", "toy train", "doll", "drum", "snow globe", "star", "toy horn"),
        snacks=("nuts", "figs", "mints", "plums", "candy canes"),
        promises=("tree", "wait", "seat"),
    ),
]}
