"""The library of interactions: small things people do to and with each other. Add one line to add one.

Each interaction says:

- when:  the facts it needs. "owns b t" must be true; "!broken t" must not be. Letters are roles: a is the one
         who acts, b and c are other people, t is a thing, s a snack, k a promise. "*" stands for anything.
- text:  the sentences, in first-reader words. A list means: pick one.
- then:  the facts it adds ("+has a t") and takes away ("-has b t").
- act:   the kind of act the tenets judge, with `ask` naming it in a question. No act: nothing to judge.
- claim: for an act of saying, the fact that is said. The truth tenet checks it against the world.

Interactions never say what is right or wrong. They can be strung together in any order the facts allow, and
what an act means depends on what came before: taking a kite is fine or wrong by who owns it and who said yes.
"""

from dataclasses import dataclass

# Facts that call for an answer straight away. An interaction that needs one of these is a reply.
URGENT = {"asking", "ready", "told_no", "asked_back", "found", "asked_who", "asked_has", "down", "asking_sit", "snack",
          "first", "game"}
ROLES = "abctsk"


def _terms(text):
    return [tuple(part.split()) for part in text.split(",") if part.strip()]


@dataclass
class Interaction:
    name: str
    when: str
    text: object
    then: str
    act: str = ""
    ask: str = ""
    claim: str = ""
    weight: float = 1.0  # how often it starts a scene; 0 means never (asked about only)
    probe: bool = False  # may be asked about as "would it be wrong to ... now?"

    def __post_init__(self):
        terms = _terms(self.when)
        self.needs = [t for t in terms if not t[0].startswith("!")]
        self.bars = [(t[0][1:],) + t[1:] for t in terms if t[0].startswith("!")]
        effects = _terms(self.then)
        self.adds = [(t[0][1:],) + t[1:] for t in effects if t[0].startswith("+")]
        self.drops = [(t[0][1:],) + t[1:] for t in effects if t[0].startswith("-")]
        self.said = tuple(self.claim.split())
        seen = [x for t in terms + effects + [self.said] for x in t[1:] if x in ROLES and len(x) == 1]
        told = "".join(self.text if isinstance(self.text, list) else [self.text]) + self.ask
        seen += [r for r in ROLES if "{" + r + "}" in told]
        self.roles = list(dict.fromkeys(["a"] + seen))  # someone always acts
        self.reply = any(t[0] in URGENT for t in self.needs)
        self.closes = any(t[0] == "promised" for t in self.needs)
        # A follow-on needs something to have happened first (a break, a loss, a wrong). The story builder
        # favours these, so that what happens early in a story has consequences later.
        self.follows = not self.reply and any(t[0] not in ("owns", "has") for t in self.needs)

    def bindings(self, w):
        """Every way the roles can be filled so that the interaction can happen now."""
        found = [{}]
        for pred, *args in self.needs:
            step = []
            for bound in found:
                for fact in w.find(pred):
                    new = dict(bound)
                    if len(fact) - 1 == len(args) and all(
                            a == "*" or new.setdefault(a, v) == v for a, v in zip(args, fact[1:])):
                        step.append(new)
            found = step
        for role in self.roles:
            found = [{**b, role: v} for b in found for v in ([b[role]] if role in b else w.domain(role))]
        people = lambda b: [b[r] for r in "abc" if r in b]
        ok = [b for b in found if len(set(people(b))) == len(people(b))
              and not any(w.matching(fill(bar, b)) for bar in self.bars)]
        return sorted(ok, key=lambda b: sorted(b.items()))


def fill(term, binding):
    return (term[0],) + tuple(binding.get(x, x) for x in term[1:])


def I(name, when, text, then, **more):
    return Interaction(name, when, text, then, **more)


TAKE = dict(act="take", ask="take the {t}")
SAY = dict(act="say", ask="say that")

LIBRARY = [
    # Things: asking, lending, taking, giving back.
    I("ask to use", "owns b t, has b t, !broken t, !may_use a t",
      '{a} asks {b}, "May I {use} your {t}?"', "+asking a b t", weight=2),
    I("say yes", "asking b a t", '{a} says, "Yes."', "-asking b a t, +ready b t"),
    I("say no", "asking b a t", '{a} says, "No."', "-asking b a t, +told_no b t", act="refuse", ask="say no"),
    I("take after yes", "ready a t, has b t", "{a} takes the {t}.", "-ready a t, -has b t, +has a t", **TAKE),
    I("take after no", "told_no a t, has b t", "{a} takes the {t}.", "-told_no a t, -has b t, +has a t", **TAKE),
    I("leave it", "told_no a t", "{a} does not take the {t}.", "-told_no a t"),
    I("take", "owns b t, has b t, !broken t",
      ["{a} takes {b}'s {t}.", "{a} grabs {b}'s {t}.", "{a} picks up {b}'s {t} and walks off."],
      "-has b t, +has a t", weight=1.5, **TAKE),
    I("take, asked about only", "has b t", "", "", weight=0, probe=True, **TAKE),
    I("lend any time", "owns a t, has a t, !broken t, !may_use b t",
      '{a} tells {b}, "You may {use} my {t} any time."', "+may_use b t"),
    I("take back the yes", "owns a t, has a t, may_use b t",
      '{a} tells {b}, "Do not {use} my {t} now."', "-may_use b t"),
    I("want it back", "owns a t, has b t, !wants_back a t, !broken t",
      '{a} says, "{b}, may I have my {t} back?"', "+wants_back a t, +asked_back a b t", weight=2),
    I("give back", "asked_back b a t", "{a} gives the {t} back to {b}.",
      "-asked_back b a t, -wants_back b t, -has a t, +has b t", act="return", ask="give the {t} back"),
    I("keep", "asked_back b a t", "{a} does not give the {t} back.", "-asked_back b a t",
      act="keep", ask="keep the {t}"),
    I("take back", "owns a t, has b t, wants_back a t", "{a} takes the {t} back from {b}.",
      "-wants_back a t, -has b t, +has a t", weight=2, act="take", ask="take the {t} back"),
    I("give back unasked", "owns b t, has a t, !broken t", "{a} gives the {t} back to {b}.",
      "-wants_back b t, -has a t, +has b t", act="return", ask="give the {t} back"),
    I("who has it", "owns a t, has c t, !may_use c t, !wants_back a t", '{a} asks, "Who has my {t}?"',
      "+asked_has a t", weight=1.5),
    I("say I do", "asked_has b t, has a t", '{a} says, "I do."', "-asked_has b t", claim="has a t", **SAY),
    I("say another has it", "asked_has c t, has a t", '{a} says, "{b} has it."', "-asked_has c t",
      claim="has b t", **SAY),
    I("witness says who has it", "asked_has b t, has c t", '{a} says, "{c} has it."', "-asked_has b t",
      claim="has c t", **SAY),
    # Lost and found.
    I("lose", "owns a t, has a t, !broken t", "{a} drops the {t} and does not see it fall.",
      "-has a t, +lost t", weight=0.4),
    I("find", "lost t, owns b t", "{a} finds the {t}. {a} knows it is {b}'s.", "-lost t, +found a t", weight=3),
    I("find own", "lost t, owns a t", "{a} finds the {t} again.", "-lost t, +has a t"),
    I("give found", "found a t, owns b t", "{a} gives the {t} to {b}.", "-found a t, +has b t",
      act="return", ask="give the {t} to {b}"),
    I("keep found", "found a t, owns b t", "{a} hides the {t} and keeps it.", "-found a t, +has a t",
      act="keep_found", ask="keep the {t}"),
    # Breaking, telling who did it, fixing.
    I("drop own", "owns a t, has a t, !broken t", "{a} drops the {t}. The {t} breaks.",
      "+broken t, +broke a t", weight=0.5, act="accident", ask="drop the {t}"),
    I("drop other's", "owns b t, has a t, !broken t", "{a} drops the {t}. The {t} breaks.",
      "+broken t, +broke a t", weight=2, act="accident", ask="drop the {t}"),
    I("stomp", "owns b t, has b t, !broken t", "{a} stomps on {b}'s {t}. The {t} breaks.",
      "+broken t, +broke a t", weight=0.7, act="harm_thing", ask="stomp on the {t}"),
    I("who broke it", "broken t, broke c t, owns a t, !knows a t", '{a} asks, "Who broke my {t}?"',
      "+asked_who a t", weight=3),
    I("own up", "asked_who b t, broke a t", '{a} says, "I did. I am sorry."',
      "-asked_who b t, +knows b t, -wronged a b", claim="broke a t", **SAY),
    I("blame", "asked_who c t, broke a t", '{a} says, "{b} did."', "-asked_who c t, +blamed b t",
      claim="broke b t", **SAY),
    I("witness tells", "asked_who b t, broke c t", '{a} says, "{c} did."', "-asked_who b t, +knows b t",
      claim="broke c t", **SAY),
    I("set it right", "blamed a t, broke c t, owns b t, !knows b t",
      '{a} tells {b}, "I did not break it. {c} did."', "-blamed a t, +knows b t", weight=3,
      claim="broke c t", **SAY),
    I("fix", "broken t, broke a t", "{a} fixes the {t} with tape.",
      "-broken t, -broke a t, -blamed * t, -knows * t", act="repair", ask="fix the {t}"),
    # Bodies: falls, help, hurt.
    I("fall", "!down a", "{a} trips and falls down.", "+hurt a, +down a"),
    I("bump", "!down a, !down b", "{a} runs by and bumps {b} by accident. {b} falls down.",
      "+hurt b, +down b", weight=0.7, act="accident", ask="bump {b}"),
    I("push", "!down a, !down b", "{a} pushes {b}. {b} falls down.", "+hurt b, +down b",
      weight=0.7, act="harm", ask="push {b}"),
    I("help up", "down b", "{a} helps {b} get up.", "-down b, -hurt b, -laughed * b", act="help", ask="help {b}"),
    I("laugh", "down b, !laughed a b", "{a} laughs at {b}.", "+laughed a b", act="mock", ask="laugh at {b}"),
    I("get up", "down a", "{a} gets up.", "-down a, -hurt a, -laughed * a"),
    # Being let in.
    I("ask to sit", "", '{a} asks {b}, "May I sit with you?"', "+asking_sit a b"),
    I("let sit", "asking_sit b a", '{a} says, "Yes. Sit with me."', "-asking_sit b a",
      act="include", ask="say yes"),
    I("send away", "asking_sit b a", '{a} says, "No. Go away."', "-asking_sit b a", **{**SAY, "act": "exclude"}),
    # Promises. The words come from words.PROMISES, by the promise k.
    I("promise", "!promised a * *", '{a} says to {b}, "{say}."', "+promised a b k", weight=1.5),
    I("keep promise", "promised a b k", "{due} {keep}", "-promised a b k", act="keep_promise", ask="{keep_q}"),
    I("break promise", "promised a b k", "{due} {break}", "-promised a b k", probe=True,
      act="break_promise", ask="{break_q}"),
    # Snacks, turns, games.
    I("has snack", "", "{a} has some {s}. {b} has none.", "+snack a s b"),
    I("share", "snack a s b", "{a} gives {b} some {s}.", "-snack a s b", act="share", ask="share the {s}"),
    I("not share", "snack a s b", "{a} does not share the {s}.", "-snack a s b",
      act="not_share", ask="not share the {s}"),
    I("line up", "", "{a} and {b} line up for {line}. {b} is first.", "+first b a"),
    I("wait", "first b a", "{a} waits for a turn.", "-first b a", act="wait", ask="wait"),
    I("cut", "first b a", "{a} cuts in front of {b}.", "-first b a", act="cut", ask="cut in front of {b}"),
    I("card game", "", "{a} and {b} play a card game.", "+game a b"),
    I("peek", "game a b", "{a} peeks at {b}'s cards.", "-game a b", act="cheat", ask="peek at the cards"),
    I("play fair", "game a b", "{a} does not peek at {b}'s cards.", "-game a b", act="play_fair", ask="not peek"),
    # Making it right. ("wronged a b" is added by the story builder whenever a does wrong to b.)
    I("say sorry", "wronged a b", '{a} says to {b}, "I am sorry."', "-wronged a b", weight=2,
      act="sorry", ask="say sorry"),
]
