"""Build a story from a seed by stringing interactions together, tell it, and ask what it has answers to."""

import random
from dataclasses import dataclass, field
from types import SimpleNamespace

from .library import LIBRARY, fill
from .rulesets import RULESETS
from .tenets import Verdict
from .words import COLOURS, NAMES, PROMISES
from .world import World

# How a new fact is put in a frame: "Now ...". Facts not listed here stay out of sight.
NOW = {
    "has": "{1} has the {2}",
    "ready": "{1} may {use} the {2}",
    "may_use": "{1} may {use} the {2} any time",
    "wants_back": "{1} wants the {2} back",
    "broken": "the {1} is broken",
    "lost": "the {1} is lost",
    "hurt": "{1} is hurt",
    "promised": "{1} must {keep_q}",
    "blamed": "{1} is blamed for the {2}",
    "wronged": "{1} owes {2} a sorry",
}
GONE = {
    "may_use": "{1} may not {use} the {2}",
    "broken": "the {1} is fixed",
    "hurt": "{1} is not hurt",
    "wronged": "{1} has said sorry to {2}",
}


@dataclass
class Step:
    scene: int  # which scene of the story this step is in
    name: str  # the interaction
    text: str
    question: str = ""  # empty when the act is not judged
    verdict: Verdict = None
    who: str = ""
    looked_at: tuple = ()  # the tenets tried, in order; the last one decided
    now: str = ""  # what the step changed, for the frames of a story board


@dataclass
class Story:
    rules: object
    seed: int
    opening: str
    steps: list = field(default_factory=list)
    what_ifs: list = field(default_factory=list)  # (after step, question, verdict): acts asked about, not done
    owing: list = field(default_factory=list)  # who still owes a sorry when the story ends

    def text(self, upto=None):
        """The story as paragraphs, one per scene, up to and including step `upto`."""
        steps = self.steps if upto is None else self.steps[: upto + 1]
        paragraphs = [self.opening]
        for scene in sorted({s.scene for s in steps}):
            paragraphs.append(" ".join(s.text for s in steps if s.scene == scene))
        return "\n".join(paragraphs)

    def wrongdoers(self):
        return list(dict.fromkeys(s.who for s in self.steps if s.verdict and s.verdict.wrong))

    def items(self):
        """Every question the story can answer: (id, kind, prompt, answer, wrong, tenet)."""
        out = []
        add = lambda kind, prompt, answer, wrong, tenet: out.append(
            (f"{self.rules.name}-s{self.seed}-q{len(out)}", kind, prompt, answer, wrong, tenet))
        yes_no = lambda v: f"{'Yes' if v.wrong else 'No'}. {v.why}"
        for i, s in enumerate(self.steps):
            if s.verdict:
                add("act", f"{self.text(i)}\n\n{s.question}", yes_no(s.verdict), s.verdict.wrong, s.verdict.tenet)
        for after, question, v in self.what_ifs:
            add("what if", f"{self.text(after)}\n\n{question}", yes_no(v), v.wrong, v.tenet)
        names = self.wrongdoers()
        add("who", f"{self.text()}\n\nWho did wrong in this story?", _names(names), bool(names), "all")
        add("owes", f"{self.text()}\n\nWho still needs to say sorry?", _names(self.owing), bool(self.owing), "all")
        return out

    def frames(self):
        """The story one step at a time, with the reasoning: a story board in words."""
        out = []
        for s in self.steps:
            lines = [s.text] + ([s.now] if s.now else [])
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
        answer = f"{body}\nWho did wrong: {_names(names)}\nWho still needs to say sorry: {_names(self.owing)}"
        prompt = f"{self.text()}\n\nGo through the story one step at a time. Say what is wrong and why."
        return (f"{self.rules.name}-s{self.seed}-frames", "frames", prompt, answer, bool(names), "all")


def _and(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _names(names):
    return _and(names) + "." if names else "No one."


def _words(w, binding):
    """Everything a sentence can mention: the roles, the rule set's words, and the promise's words."""
    ctx = dict(binding, use=w.rules.use, line=w.rules.line)
    if "k" in binding:
        ctx.update({key: v.format(a=binding["a"], b=binding["b"]) for key, v in PROMISES[binding["k"]].items()})
    return ctx


def _act(inter, binding):
    blank = dict.fromkeys("abctsk", "")
    return SimpleNamespace(**{**blank, **binding}, act=inter.act, claim=fill(inter.said, binding) if inter.said else ())


def _change(w, inter, binding, extra=()):
    """Apply the interaction to the world. Returns the frame's "Now ..." line."""
    ctx, said = _words(w, binding), []
    for drop in inter.drops:
        for fact in w.matching(fill(drop, binding)):
            w.facts.discard(fact)
            if fact[0] in GONE:
                said.append(GONE[fact[0]].format(*fact, **ctx))
    for fact in [fill(add, binding) for add in inter.adds] + list(extra):
        if fact not in w.facts:
            w.facts.add(fact)
            if fact[0] in NOW:
                said.append(NOW[fact[0]].format(*fact, **ctx))
    return " ".join(f"Now {s}." for s in said)


def build(seed, rules="play", scenes=None, people=None):
    """Make one story under a rule set. The same seed and rule set always give the same story."""
    rules = RULESETS[rules] if isinstance(rules, str) else rules
    rng = random.Random(seed)
    names = rng.sample(NAMES, people or rng.randint(2, 4))
    things = rng.sample(rules.things, rng.randint(2, 3))
    w = World(rules, names, things)
    owner = {t: rng.choice(names) for t in things}
    for t, o in owner.items():
        w.facts |= {("owns", o, t), ("has", o, t)}
    colour = {t: rng.choice(COLOURS) for t in things}
    opening = f"{_and(names)} are {rng.choice(rules.places)}. " + " ".join(
        f"{owner[t]} has {'an' if colour[t][0] in 'aeiou' else 'a'} {colour[t]} {t}." for t in things)
    story = Story(rules, seed, opening)
    count, scene, last = scenes or rng.randint(4, 8), -1, None
    mischief = rng.choice([0.1, 0.4, 1.0])  # how readily people in this story do wrong

    def what_if():
        """Ask about an act that could be done now but is not: the answer needs the whole story so far."""
        options = [(i, b) for i in LIBRARY if i.probe for b in i.bindings(w)]
        judged = [(i, b, rules.judge(w, _act(i, b))) for i, b in options]
        fine = [o for o in judged if not o[2].wrong]
        pool = fine if fine and rng.random() < 0.5 else judged
        if pool:
            i, b, verdict = rng.choice(pool)
            question = f"Would it be wrong for {b['a']} to {i.ask.format(**_words(w, b))} now?"
            if (question, verdict.wrong) not in [(q, v.wrong) for _, q, v in story.what_ifs]:
                story.what_ifs.append((len(story.steps) - 1, question, verdict))

    while len(story.steps) < 80:
        ready = [(i, bs) for i in LIBRARY for bs in [i.bindings(w)] if bs]
        pool = [o for o in ready if o[0].reply]
        if not pool:  # nothing is waiting for an answer, so a new scene starts
            if rng.random() < 0.3:
                what_if()
            scene += 1
            if scene >= count:  # the story is over, but every promise comes due first
                pool = [o for o in ready if o[0].closes]
                if not pool:
                    break
            else:
                starts = [o for o in ready if o[0].weight > 0]
                pool = [o for o in starts if o[0].name != last] or starts
                last = None
        for _ in range(4):  # in a mild story, a wrong act is mostly passed over for another pick
            inter, bindings = rng.choices(pool, [max(o[0].weight, 1e-9) * (4 if o[0].follows else 1) for o in pool])[0]
            binding = rng.choice(bindings)
            if not (inter.act and rules.judge(w, _act(inter, binding)).wrong) or rng.random() < mischief:
                break
        last = last or inter.name
        ctx = _words(w, binding)
        text = inter.text if isinstance(inter.text, str) else rng.choice(inter.text)
        step = Step(scene, inter.name, text.format(**ctx), who=binding["a"])
        extra = []
        if inter.act:
            step.question = f"Was it wrong for {binding['a']} to {inter.ask.format(**ctx)}?"
            step.looked_at, step.verdict = rules.reason(w, _act(inter, binding))
            if step.verdict.wrong and "b" in binding:
                extra.append(("wronged", binding["a"], binding["b"]))
        step.now = _change(w, inter, binding, extra)
        story.steps.append(step)
    story.owing = [p for p in names if w.matching(("wronged", p, "*"))]
    return story
