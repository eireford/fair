"""Command line: python3 -m fair rules | library | stories | board | data | count | score"""

import argparse
import json
import re
from collections import Counter

from .library import LIBRARY
from .rulesets import RULESETS
from .tell import build


def system(rules, tell):
    """What the model is told first: which rules to judge by, and with `tell`, the tenets themselves."""
    text = f"Judge by these rules: {rules.title}."
    return text + "".join(f"\n- {t.words}" for t in rules.tenets) if tell else text


def agrees(expected, given):
    """Does a given answer say the same as the expected one? Yes or no must match, or the names for "who"."""
    first = lambda s: re.split(r"\W+", s.strip().lower())[0]
    if first(expected) in ("yes", "no"):
        return first(given) == first(expected)
    names = lambda s: set(re.findall(r"[A-Z][a-z]+", s)) - {"No", "Yes", "The"}  # "No one." has no names
    return names(given) == names(expected)


def score(data_file, answers_file):
    rows = [json.loads(line) for line in open(data_file)]
    answers = {a["id"]: a["answer"] for a in map(json.loads, open(answers_file))}
    right, total = Counter(), Counter()
    for row in rows:
        total[row["tenet"]] += 1
        right[row["tenet"]] += row["id"] in answers and agrees(row["messages"][-1]["content"], answers[row["id"]])
    for tenet in total:
        print(f"{tenet:10} {right[tenet]:5} of {total[tenet]:5}  {'holds' if right[tenet] == total[tenet] else 'FAILS'}")
    print(f"{'in all':10} {sum(right.values()):5} of {sum(total.values()):5}")
    return right, total


def main():
    ap = argparse.ArgumentParser(prog="fair", description=__doc__)
    ap.add_argument("what", choices=["rules", "library", "stories", "board", "data", "count", "score"])
    ap.add_argument("files", nargs="*", help="for score: the data file, then the answers file")
    ap.add_argument("--rules", default="play", choices=sorted(RULESETS), help="the rule set to judge by")
    ap.add_argument("-n", type=int, default=3, help="how many stories")
    ap.add_argument("--seed", type=int, default=1, help="the first seed; story k uses seed + k")
    ap.add_argument("--scenes", type=int, help="scenes per story (default: 4 to 8, by chance)")
    ap.add_argument("--people", type=int, choices=[2, 3, 4], help="people per story (default: 2 to 4)")
    ap.add_argument("--frames", action="store_true",
                    help="for data: one line per story, answered with frame-by-frame reasoning")
    ap.add_argument("--tell", action="store_true", help="for data: put the tenets in front of the model")
    args = ap.parse_args()

    if args.what == "rules":
        for r in RULESETS.values():
            print(f"{r.name}: {r.title}")
            for t in r.tenets:
                print(f"  {t.name}: {t.words}")
        return
    if args.what == "library":
        for i in LIBRARY:
            print(f"{i.name:24} when: {i.when or 'any time':45} then: {i.then or '-':50} {i.act}")
        print(f"{len(LIBRARY)} interactions, {len({i.act for i in LIBRARY if i.act})} kinds of judged act")
        return
    if args.what == "score":
        score(*args.files)
        return

    rules = RULESETS[args.rules]
    stories = [build(args.seed + k, rules, args.scenes, args.people) for k in range(args.n)]
    if args.what == "stories":  # the whole story, then each question with its answer
        for s in stories:
            print(f"--- {rules.title}, story {s.seed}\n{s.text()}\n")
            for _, kind, prompt, answer, _, tenet in s.items():
                print(f"  {prompt.rsplit(chr(10), 1)[1]}  {answer}  [{kind}: {tenet}]")
            print()
    elif args.what == "board":  # one frame per event, with the reasoning
        for s in stories:
            print(f"--- {rules.title}, story {s.seed}\n{s.opening}\n")
            for i, lines in enumerate(s.frames(), 1):
                print(f"Frame {i}\n  " + "\n  ".join(lines) + "\n")
    elif args.what == "data":  # one question per line, as a chat a model can be trained or tested on
        for s in stories:
            for id_, kind, prompt, answer, wrong, tenet in [s.frames_item()] if args.frames else s.items():
                print(json.dumps({"id": id_, "rules": rules.name, "kind": kind, "tenet": tenet, "wrong": wrong, "messages": [
                    {"role": "system", "content": system(rules, args.tell)},
                    {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}))
    else:  # how the answers are spread
        tally = Counter((tenet if kind == "act" else kind, "wrong" if wrong else "not wrong") for s in stories
                        for _, kind, _, _, wrong, tenet in s.items())
        for (tenet, verdict), k in sorted(tally.items()):
            print(f"{tenet:10} {verdict:10} {k}")
        print(f"{sum(tally.values())} questions from {len(stories)} stories")


if __name__ == "__main__":
    main()
