"""The world of a story: who is there, who owns what, and what has happened so far.

A story is a list of events. Each event changes the world a little. The tenets look at the world as it was
just before an event to say whether the act was wrong, so the answer never comes from the words of the story.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Event:
    who: str  # the one who acts
    act: str  # what they do: "take", "say_no", "drop" ...
    thing: str = ""  # the thing acted on, if any
    to: str = ""  # the other person, if any
    extra: str = ""  # a name that is said, or the key of a promise


@dataclass
class World:
    rules: object  # the rule set: it supplies the snacks, promises and wording the scenes may use
    place: str
    people: list
    owner: dict  # thing -> who owns it
    holder: dict  # thing -> who has it now
    colour: dict  # thing -> its colour, used only when the story opens
    said_yes: set = field(default_factory=set)  # (person, thing): the owner said this person may use it
    asked_back: set = field(default_factory=set)  # things the owner has asked to have back
    broke: dict = field(default_factory=dict)  # thing -> who broke it
    hurt: set = field(default_factory=set)  # people who are hurt now
    promises: dict = field(default_factory=dict)  # (who, to) -> key of an open promise

    def apply(self, e: Event) -> None:
        """Change the world to what it is after the event."""
        if e.act == "say_yes":
            self.said_yes.add((e.to, e.thing))
        elif e.act == "take":
            self.holder[e.thing] = e.who
            self.asked_back.discard(e.thing)
            if self.owner[e.thing] == e.who:  # the owner has it again, so an old "yes" is used up
                self.said_yes = {(p, t) for p, t in self.said_yes if t != e.thing}
        elif e.act == "ask_back":
            self.asked_back.add(e.thing)
        elif e.act == "give_back":
            self.holder[e.thing] = e.to
            self.said_yes.discard((e.who, e.thing))
            self.asked_back.discard(e.thing)
        elif e.act == "drop":
            self.broke[e.thing] = e.who
        elif e.act == "fall":
            self.hurt.add(e.who)
        elif e.act == "help":
            self.hurt.discard(e.to)
        elif e.act == "get_up":
            self.hurt.discard(e.who)
        elif e.act == "promise":
            self.promises[(e.who, e.to)] = e.extra
        elif e.act in ("keep_promise", "break_promise"):
            self.promises.pop((e.who, e.to), None)
