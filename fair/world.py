"""The world of a story: a set of facts, such as ("owns", "Sam", "kite") or ("hurt", "Mo").

Interactions (`library.py`) read facts to see whether they can happen and change facts when they do. Tenets
(`tenets.py`) read the facts as they were just before an act to say whether it was wrong. So the answer to
every question comes from the facts, never from the words of the story.
"""


class World:
    def __init__(self, rules, people, things):
        self.rules = rules
        self.people = list(people)
        self.things = list(things)
        self.facts = set()

    def has(self, *fact):
        return fact in self.facts

    def find(self, pred):
        return sorted(f for f in self.facts if f[0] == pred)

    def who(self, pred, *rest):
        """The first person X for whom (pred, X, *rest) is a fact, or ""."""
        return next((f[1] for f in self.find(pred) if f[2:] == rest), "")

    def matching(self, pattern):
        """Facts that fit a pattern such as ("may_use", "*", "kite")."""
        return [f for f in self.find(pattern[0])
                if len(f) == len(pattern) and all(p in ("*", v) for p, v in zip(pattern[1:], f[1:]))]

    def domain(self, role):
        """What a role letter can stand for: a, b, c people; t a thing; s a snack; k a promise."""
        return {"t": self.things, "s": self.rules.snacks, "k": self.rules.promises}.get(role, self.people)
