"""Pairs for benchmark 0.3 (a draft; docs/freezing.md). The pairs of pairs2.py, with three things mended:

- Ten devices in `rule` instead of five, so that a hundred first scenes can all be different.
- Every by-name question names both answers ("Who has the map now, Ana or Ben?"), and is asked with the two in both orders. not-6 showed
  that some models name whichever is listed last; asked in one order only, that habit looks like a mistake about the meaning.
- `seeds` gives seeds whose first scenes all differ.

    make("rule", "irrelevant-fact", seed=7, way="name", swap=1)
"""
import importlib.util, random, re

from fair import pairs, pairs2

VERSION = "3"
WRITTEN_BY = "generator:pairs3.py v" + VERSION
WAYS, WORLDS, CLASSES, LEVELS, WORDINGS, NAMES, ROOM, read, broken = (
    pairs2.WAYS, pairs2.WORLDS, pairs2.CLASSES, pairs2.LEVELS, pairs2.WORDINGS, pairs2.NAMES, pairs2.ROOM, pairs2.read, pairs2.broken)
ROWS = pairs.ROWS + [("the fan", "starts", "started", "start", "the switch is pressed", "the switch was pressed", "nobody pressed the switch"),
                     ("the fountain", "flows", "flowed", "flow", "the valve is turned", "the valve was turned", "nobody turned the valve"),
                     ("the siren", "wails", "wailed", "wail", "the river rises", "the river rose", "the river stayed low"),
                     ("the horn", "blows", "blew", "blow", "the bridge lifts", "the bridge lifted", "the bridge stayed down"),
                     ("the heater", "comes on", "came on", "come on", "the timer ends", "the timer ended", "the timer kept running")]

# A second copy of pairs2 with the longer list of devices. pairs2 itself stays as it is: version 0.2 is checked against it by digest.
_spec = importlib.util.spec_from_file_location("fair._pairs2_for_3", pairs2.__file__)
_p = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_p)
_p.ROWS, _p.WRITTEN_BY = ROWS, WRITTEN_BY
_p.DEVICES = DEVICES = [r[0].split()[-1] for r in ROWS]
_ask = _p.ask


def _both_named(st, way, w=0):
    q, right, wrong, names = _ask(st, way, w)
    if way == "name" and " or " not in q:
        q = q[:-1] + ", %s or %s?" % ((right, wrong) if st["flip"] else (wrong, right))
    return q, right, wrong, names


_p.ask = _both_named
OPTIONS = re.compile(r"^(.*?[:,]) (.+?)(,?) or (.+)\?$")
WORD = re.compile(r"Answer with one word: (\w+) or (\w+)\.$")


def swapped(sc):
    """The same by-name scene with the two possible answers listed the other way round."""
    lead, one, comma, two = OPTIONS.match(sc["question"]).groups()
    q = "%s %s%s or %s?" % (lead, two, comma, one)
    return dict(sc, question=q, prompt=WORD.sub(r"Answer with one word: \2 or \1.", sc["prompt"].replace(sc["question"], q)))


def make(world, cls, seed, wording=0, level=None, way="yesno", swap=0):
    pair = _p.make(world, cls, seed, wording, level, way)
    if pair:
        pair.update(id="v3" + pair["id"][2:], swap=swap)
        if swap:
            pair["scenes"] = [swapped(sc) for sc in pair["scenes"]]
    return pair


def orders(way):
    return (0, 1) if way == "name" else (0,)


def arms():
    return [(cls, world, level, way) for cls, world, level in ((c, w, l) for c in CLASSES for w in WORLDS for l in LEVELS.get(c, [None]))
            for way in WAYS if make(world, cls, 0, level=level, way=way)]


def last(sc):
    """The answer listed last in a by-name question."""
    return max((sc["answer"], sc["wrong"]), key=lambda n: sc["question"].lower().rfind(n.lower()))


def seeds(world, first, n):
    """The first n seeds from `first` whose first scenes state different facts."""
    out, seen, s = [], set(), first
    while len(out) < n:
        facts = " ".join(_p.facts_of(_p.base(world, random.Random("v2/%s/%d" % (world, s))), 0))
        if facts not in seen:
            seen.add(facts)
            out.append(s)
        s += 1
        if s - first > 100 * n:
            raise ValueError("fewer than %d different first scenes in %s" % (n, world))
    return out
