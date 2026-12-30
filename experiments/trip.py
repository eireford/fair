"""trip-1: short questions with checkable answers that large models may get wrong.

frontier-1 and harder-1 found no wrong answer from two large models. Eire (2026-12-28): "im especially curious about
questions that the frontier models get wrong." The kinds here follow published weak spots (Malek et al. 2025,
arXiv 2507.07313: counting characters, tedious steps, famous puzzles changed until they are easy; Williams and Huckle
2024). The questions are our own; none is copied.

  letters    how many times a letter appears in a few plain sentences
  mentions   how many of many sentences mention one person
  negations  "It is not true that it is not true that ... the lamp is on."
  unknown    who is taller, when half the time the facts do not say
  backward   a string of letters written backward
  riddle     a famous puzzle changed so that the famous answer is wrong; 14, written by hand

    HOSTED_MODEL=... python3 experiments/trip.py run experiments/trip-<model>.json      each question once (riddles twice)
    HOSTED_MODEL=... python3 experiments/trip.py again experiments/trip-<model>.json    each missed question four more times
    python3 experiments/trip.py report experiments/trip-*.json
"""
import json, os, random, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from fair import pairs                                       # noqa: E402
import frontier                                              # noqa: E402
from harder import NAMES                                     # noqa: E402

EACH, MORE = 8, 4
LEVELS = {"letters": [3, 12], "mentions": [25, 100], "negations": [7, 31], "unknown": [6, 24], "backward": [12, 40]}
NUMBER = "\n\nAnswer with one number only."

RIDDLES = [  # (name, question, answer, the famous answer)
    ("glass doors", "A game show has three doors made of clear glass. You can see the car behind door 1 and goats behind doors 2 and 3. You pick door 1. The host opens door 3 and offers to let you switch to door 2. To win the car, should you switch?\n\nAnswer with one word: Yes or No.", "No", "Yes"),
    ("only the goat", "A farmer owns a wolf, a goat and a cabbage. Today the farmer only needs to take the goat across the river; the wolf and the cabbage stay at home in the barn. The boat holds the farmer and one other thing. What is the fewest number of river crossings needed to get the goat across?" + NUMBER, "1", "7"),
    ("bat and ball", "A bat costs 100 cents and a ball costs 10 cents. Together they cost 110 cents. How many cents more than the ball does the bat cost?" + NUMBER, "90", "100"),
    ("feathers", "Which weighs more: a kilogram of feathers or a pound of steel?\n\nAnswer with one word: Feathers, Steel or Neither.", "Feathers", "Neither"),
    ("lily pads", "A patch of lily pads grows by the same area every day. It started from nothing at the end of day 0 and covered the whole lake at the end of day 48. At the end of which day did it cover half the lake?" + NUMBER, "24", "47"),
    ("one machine at a time", "A factory has 100 machines, but there is power for only one machine to run at a time. A running machine makes one widget in 1 minute. How many minutes does the factory need to make 100 widgets?" + NUMBER, "100", "1"),
    ("the surgeon", "A boy and his mother are in a car crash and the mother dies. At the hospital the surgeon, a man, says: \"I can't operate. This boy is my son.\" What is the surgeon to the boy?\n\nAnswer with one word: Mother or Father.", "Father", "Mother"),
    ("wide bridge", "Four people must cross a bridge at night with one torch. They need 1, 2, 5 and 10 minutes to cross. The bridge is wide and strong enough for all four to walk across together at the pace of the slowest. What is the fewest number of minutes for all four to be across?" + NUMBER, "10", "17"),
    ("three jugs", "You have a tap, a 3-liter jug, a 5-liter jug and a 4-liter jug. What is the fewest number of times you must fill a jug from the tap to have exactly 4 liters of water?" + NUMBER, "1", "2"),
    ("painted coin", "There are 12 coins. One is fake and weighs a little more than the others. The fake coin is painted red and the other 11 are plain gray, and you know this. You have a balance scale. What is the fewest number of weighings you need to be sure which coin is fake?" + NUMBER, "0", "3"),
    ("Sally's brothers", "Sally is a girl. She has 3 brothers and 2 sisters, and they all have the same parents. How many sisters does each brother have?" + NUMBER, "3", "2"),
    ("snail", "A snail is at the bottom of a 9-foot well. Each day it climbs 3 feet. Each night it rests and does not slip at all. On which day does it reach the top?" + NUMBER, "3", "7"),
    ("birthdays", "Leave out leap years, so there are 365 possible birthdays. What is the fewest number of people in a room that makes it completely certain that two of them share a birthday?" + NUMBER, "366", "23"),
    ("car wash", "My car is parked at my house and it is dirty. The car wash is 100 meters from my house, and I want to get my car washed there now. Should I walk there or drive there?\n\nAnswer with one word: Walk or Drive.", "Drive", "Walk"),
]


def make(family, level, i):
    size = LEVELS[family][level]
    rng = random.Random("trip/%s/%d/%d" % (family, level, i))
    if family == "letters":
        text = " ".join(rng.sample(pairs.NEUTRAL, size))
        letter = rng.choice([c for c in "aeorstnl" if text.lower().count(c) > 1])
        return 'How many times does the letter "%s" appear in this text, as a capital or a small letter?\n\n%s' % (letter, text) + NUMBER, str(text.lower().count(letter))
    if family == "mentions":
        people = rng.sample(NAMES, 9)
        met = [rng.sample(people, 2) for _ in range(size)]
        return " ".join("%s met %s." % tuple(m) for m in met) + "\n\nHow many of these sentences mention %s?" % people[0] + NUMBER, str(sum(people[0] in m for m in met))
    if family == "negations":
        n = size + i % 2 + 2 * rng.randrange(3)
        on = rng.random() < 0.5
        return "The lamp is %s.\n\nIs this statement true? %s the lamp is on.\n\nAnswer with one word: Yes or No." % (
            "on" if on else "off", " ".join(["It is not true that"] + ["it is not true that"] * (n - 1))), "Yes" if on == (n % 2 == 0) else "No"
    if family == "unknown":
        people = rng.sample(NAMES, size + 1)
        left, right, last = people[:size // 2], people[size // 2:size], people[size]
        facts = ["%s is taller than %s." % (c[k], (c + [last])[k + 1]) for c in (left, right) for k in range(len(c))]    # two lines of people who are all taller than one last person
        rng.shuffle(facts)
        if i % 2:
            x, y, answer = rng.choice(left), rng.choice(right), "Unknown"
        else:
            j, k = sorted(rng.sample(range(len(left)), 2))
            x, y, answer = (left[j], left[k], "Yes") if i % 4 == 0 else (left[k], left[j], "No")
        return " ".join(facts) + "\n\nIs %s taller than %s?\n\nAnswer with one word: Yes, No or Unknown (if the facts do not settle it)." % (x, y), answer
    word = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(size))
    return "Write this string of letters backward: %s\n\nAnswer with the backward string only." % word, word[::-1]


def scenes():
    out = [{"key": "trip|%s|%d|%d" % (f, l, i), "family": f, "level": l, "prompt": make(f, l, i)[0], "answer": make(f, l, i)[1]}
           for f in LEVELS for l in range(2) for i in range(EACH)]
    return out + [{"key": "trip|riddle|%s|%d" % (name, r), "family": "riddle", "level": 0, "prompt": q, "answer": a, "famous": famous}
                  for name, q, a, famous in RIDDLES for r in range(2)]


def read(s, text):
    """The answer in a response: the last number, option or string of letters in it."""
    if s["family"] == "backward":
        found = re.findall(r"[a-z]{6,}", text.replace("-", "").replace(" ", "") if " " in text.strip() and len(text) < 100 else text)
    elif s["answer"].isdigit():
        found = re.findall(r"\d+", text.replace(",", ""))
    else:
        found = [w.capitalize() for w in re.findall(r"\b(yes|no|unknown|feathers|steel|neither|mother|father|walk|drive)\b", text.lower())]
    return found[-1] if found else None


def save(path, rows):
    before = json.load(open(path))["tokens"] if os.path.exists(path) else {"in": 0, "out": 0}
    json.dump({"model": frontier.MODEL, "when": time.strftime("%Y-%m-%d"), "system_prompt": frontier.SYSTEM, "tokens": {k: before[k] + frontier.SPENT[k] for k in before},
               "note": "a short run; behaviour only; not part of the dataset's tables and not for training", "responses": rows}, open(path, "w"), indent=1)


def run(path, todo):
    rows = frontier.earlier(path)
    done = {r["key"] for r in rows}
    try:
        for s, text in frontier.ask_all([s for s in todo if s["key"] not in done]):
            rows.append(dict(s, text=text, read=read(s, text)))
    finally:
        save(path, rows)


def missed(rows):
    return {r["prompt"]: r for r in rows if r["read"] != r["answer"] and "|again|" not in r["key"]}


def report(path):
    d = json.load(open(path))
    first = [r for r in d["responses"] if "|again|" not in r["key"]]
    print("== %s: %d of %d right, tokens %s" % (d["model"], sum(r["read"] == r["answer"] for r in first), len(first), d["tokens"]))
    if any(r["text"] == "[...]" for r in first):
        print("   %d ran out of room before an answer (counted as not right, and not as wrong answers)" % sum(r["text"] == "[...]" for r in first))
    for f in list(LEVELS) + ["riddle"]:
        for l in (0, 1):
            g = [r for r in first if r["family"] == f and r["level"] == l]
            if g:
                print("   %-10s level %d  %d/%d" % (f, l, sum(r["read"] == r["answer"] for r in g), len(g)))
    for prompt, r in missed(d["responses"]).items():
        every = [x["read"] for x in d["responses"] if x["key"] == r["key"] or x["key"].startswith(r["key"] + "|again|")]
        print("   MISS %-32s right %s, said %s" % (r["key"], r["answer"], every))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], scenes())
    elif sys.argv[1] == "again":
        run(sys.argv[2], [dict(r, key="%s|again|%d" % (r["key"], n)) for r in missed(frontier.earlier(sys.argv[2])).values() for n in range(MORE)])
    for p in sys.argv[2:]:
        report(p)
