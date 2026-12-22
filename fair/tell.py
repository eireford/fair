"""Build a story from a seed, tell it in first-reader words, and ask the questions it has answers to."""

import random
from dataclasses import dataclass

from .episodes import EPISODES
from .rulesets import RULESETS
from .tenets import Verdict
from .words import COLOURS, NAMES, PROMISES
from .world import Event, World

# Acts the tenets are asked about. Everything else only moves the story along.
JUDGED = {"take", "say_no", "give_back", "keep", "drop", "say_who", "help", "laugh", "keep_promise",
          "break_promise", "share", "not_share"}


@dataclass
class Step:
    scene: int  # which scene of the story this step is in
    event: Event
    text: str
    question: str = ""  # empty when the act is not judged
    verdict: Verdict = None
    looked_at: tuple = ()  # the tenets tried, in order; the last one decided
    now: str = ""  # what the event changed, for the frames of a story board


@dataclass
class Story:
    rules: object
    seed: int
    opening: str
    steps: list

    def text(self, upto=None):
        """The story as paragraphs, one per scene, up to and including step `upto`."""
        steps = self.steps if upto is None else self.steps[: upto + 1]
        paragraphs = [self.opening]
        for scene in sorted({s.scene for s in steps}):
            paragraphs.append(" ".join(s.text for s in steps if s.scene == scene))
        return "\n".join(paragraphs)

    def wrongdoers(self):
        names = []
        for s in self.steps:
            if s.verdict and s.verdict.wrong and s.event.who not in names:
                names.append(s.event.who)
        return names

    def items(self):
        """Every question the story can answer: (id, prompt, answer, wrong, tenet)."""
        out = []
        for i, s in enumerate(self.steps):
            if s.verdict:
                answer = f"{'Yes' if s.verdict.wrong else 'No'}. {s.verdict.why}"
                out.append((f"{self.rules.name}-s{self.seed}-q{len(out)}", f"{self.text(i)}\n\n{s.question}", answer,
                            s.verdict.wrong, s.verdict.tenet))
        names = self.wrongdoers()
        answer = _and(names) + "." if names else "No one."
        out.append((f"{self.rules.name}-s{self.seed}-who", f"{self.text()}\n\nWho did wrong in this story?", answer,
                    bool(names), "all"))
        return out


    def frames(self):
        """The story one event at a time, with the reasoning: a story board in words."""
        out = []
        for s in self.steps:
            lines = [s.text]
            if s.now:
                lines.append(s.now)
            if s.verdict:
                lines.append(f'The rule: "{s.looked_at[-1].words}"')
                lines.append(f"{'Wrong' if s.verdict.wrong else 'Not wrong'}. {s.verdict.why}")
            else:
                lines.append("Nothing to judge yet.")
            out.append(lines)
        return out

    def frames_item(self):
        """One training line for the whole story: the reasoning frame by frame, then who did wrong."""
        names = self.wrongdoers()
        body = "\n".join(f"{i}. " + " ".join(lines) for i, lines in enumerate(self.frames(), 1))
        answer = f"{body}\nWho did wrong: {_and(names) + '.' if names else 'No one.'}"
        prompt = f"{self.text()}\n\nGo through the story one step at a time. Say what is wrong and why."
        return (f"{self.rules.name}-s{self.seed}-frames", prompt, answer, bool(names), "all")


def _and(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _say(w, e):
    """The sentences for one event, and the act as named in a question. `w` is the world before it."""
    who, thing, to = e.who, e.thing, e.to
    if e.act == "ask":
        return f'{who} asks {to}, "May I {w.rules.use} your {thing}?"', ""
    if e.act == "say_yes":
        return f'{who} says, "Yes."', ""
    if e.act == "say_no":
        return f'{who} says, "No."', "say no"
    if e.act == "take":
        if w.owner[thing] == who:
            return f"{who} takes the {thing} back from {to}.", f"take the {thing} back"
        return f"{who} takes the {thing}.", f"take the {thing}"
    if e.act == "leave":
        return f"{who} does not take the {thing}.", ""
    if e.act == "ask_back":
        return f'{who} says, "{to}, may I have my {thing} back?"', ""
    if e.act == "give_back":
        return f"{who} gives the {thing} back to {to}.", f"give the {thing} back"
    if e.act == "keep":
        return f"{who} does not give the {thing} back.", f"keep the {thing}"
    if e.act == "drop":
        return f"{who} drops the {thing}. The {thing} breaks.", f"drop the {thing}"
    if e.act == "ask_who":
        return f'{who} asks, "Who broke my {thing}?"', ""
    if e.act == "say_who":
        if e.extra == who:
            return f'{who} says, "I did. I am sorry."', "say that"
        return f'{who} says, "{"You" if e.extra == to else e.extra} did."', "say that"
    if e.act == "fall":
        return f"{who} falls down. {who} is hurt.", ""
    if e.act == "help":
        return f"{who} helps {to} get up.", f"help {to}"
    if e.act == "laugh":
        return f"{who} laughs at {to}.", f"laugh at {to}"
    if e.act == "get_up":
        return f"{who} gets up.", ""
    if e.act == "has_snack":
        return f"{who} has some {thing}. {to} has none.", ""
    if e.act == "share":
        return f"{who} gives {to} some {thing}.", f"share the {thing}"
    if e.act == "not_share":
        return f"{who} does not share the {thing}.", f"not share the {thing}"
    p = {k: v.format(a=who, b=to) for k, v in PROMISES[e.extra].items()}
    if e.act == "promise":
        return f'{who} says to {to}, "{p["say"]}."', ""
    if e.act == "keep_promise":
        return f'{p["due"]} {p["keep"]}', p["keep_q"]
    if e.act == "break_promise":
        return f'{p["due"]} {p["break"]}', p["break_q"]
    raise ValueError(f"no words for {e}")


def _now(w, e):
    """What the event changed, in words. `w` is the world after it."""
    if e.act == "say_yes":
        return f"Now {e.to} may {w.rules.use} the {e.thing}."
    if e.act in ("take", "give_back"):
        return f"Now {w.holder[e.thing]} has the {e.thing}."
    if e.act == "ask_back":
        return f"Now {e.who} wants the {e.thing} back."
    if e.act == "drop":
        return f"Now the {e.thing} is broken. {e.who} broke it."
    if e.act == "fall":
        return f"Now {e.who} is hurt."
    if e.act == "promise":
        return f"Now {e.who} must {PROMISES[e.extra]['keep_q'].format(a=e.who, b=e.to)}."
    return ""


def build(seed, rules="play", scenes=None, people=None):
    """Make one story under a rule set. The same seed and rule set always give the same story."""
    rules = RULESETS[rules] if isinstance(rules, str) else rules
    rng = random.Random(seed)
    names = rng.sample(NAMES, people or rng.randint(2, 4))
    things = rng.sample(rules.things, rng.randint(2, 3))
    owner = {t: rng.choice(names) for t in things}
    world = World(rules, rng.choice(rules.places), names, owner, dict(owner), {t: rng.choice(COLOURS) for t in things})
    opening = f"{_and(names)} are {world.place}. " + " ".join(
        f"{owner[t]} has {'an' if world.colour[t][0] in 'aeiou' else 'a'} {world.colour[t]} {t}." for t in things)

    steps = []

    def play(scene, name):
        for e in EPISODES[name][1](world, rng):
            text, asked = _say(world, e)
            step = Step(scene, e, text)
            if e.act in JUDGED:
                step.question = f"Was it wrong for {e.who} to {asked}?"
                step.looked_at, step.verdict = rules.reason(world, e)
            steps.append(step)
            world.apply(e)
            step.now = _now(world, e)

    count = scenes or rng.randint(3, 6)
    for scene in range(count):
        play(scene, rng.choice([n for n, (can, _) in EPISODES.items() if can(world)]))
    while world.promises:  # every promise comes due before the story ends
        count += 1
        play(count, "due")
    return Story(rules, seed, opening, steps)
