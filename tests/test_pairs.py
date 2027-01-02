"""The pair generator and the search: answers are computed, interventions do what their class says, and the search
finds the failures planted in a made-up subject and no others."""
import itertools, json, os, re, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from fair import pairs
import hunt

INVARIANT = [c for c, r in pairs.CLASSES.items() if r == "invariance"]


def every():
    for cls, world, level in pairs.arms():
        for seed in range(40):
            for w in range(pairs.WORDINGS):
                yield pairs.make(world, cls, seed, w, level)


def test_every_class_has_three_worlds_or_a_reason():
    worlds = {c: {w for cc, w, _ in pairs.arms() if cc == c} for c in pairs.CLASSES}
    assert worlds.pop("order") == {"order", "rule"}            # the order of hand-overs matters, so it cannot be shuffled
    assert all(v == set(pairs.WORLDS) for v in worlds.values())


def test_answers_follow_the_class():
    for p in every():
        a, b = (s["answer"] for s in p["scenes"])
        assert {a, b} <= {"Yes", "No"}
        if p["cls"] in INVARIANT or p["cls"] == "composition":
            assert a == b, p["id"]
        else:
            assert a != b, p["id"]


def test_the_two_scenes_differ_and_the_first_is_shared():
    for p in every():
        assert p["scenes"][0]["prompt"] != p["scenes"][1]["prompt"], p["id"]
    for world in pairs.WORLDS:
        firsts = {pairs.make(world, c, 9)["scenes"][0]["prompt"] for c in pairs.CLASSES if pairs.make(world, c, 9)}
        assert len(firsts) == 1


def test_order_answers_by_brute_force():
    """Check the computed answer of the order world a second way: rank the people from the stated comparisons."""
    for seed in range(200):
        st = pairs.base("order", __import__("random").Random(seed))
        for st in (st, pairs.deeper(st, __import__("random").Random(seed)), pairs.change(st, __import__("random").Random(seed))):
            facts, question, answer = pairs.text(st, 0)
            more = pairs.ATTRS[st["attr"]][0]
            above = {tuple(f.rstrip(".").split(" is %s than " % more)) for f in facts}
            grew = True
            while grew:
                new = {(a, d) for a, b in above for c, d in above if b == c} - above
                grew, above = bool(new), above | new
            x, y = question.rstrip("?").replace("Is ", "", 1).split(" %s than " % more)
            assert ((x, y) in above) == (answer == "Yes") and ((x, y) in above) != ((y, x) in above)


def test_added_sentences_are_neutral_and_checks_point_at_the_change():
    words = {w for row in pairs.ROWS for part in row for w in part.split()} | set(pairs.THINGS) | {w for a in pairs.ATTRS for w in a}
    for s in pairs.NEUTRAL:
        assert not ({w.strip(".").lower() for w in s.split()} & (words - {"the", "a", "is", "was", "on", "up", "no"})), s
    for p in every():
        assert all(c["expected"] in ("Yes", "No") for s in p["scenes"] for c in s["checks"])
        assert sum(len(s["checks"]) for s in p["scenes"]) == 2


def test_the_instrument_reads_plain_answers_and_refuses_the_rest():
    assert [hunt.parse(t) for t in ("Yes", "no.", "**Yes**", " No, it did not", "Maybe", "", "The answer")] == ["Yes", "No", "Yes", "No", None, None, None]


def test_the_search_finds_what_was_planted_and_nothing_else():
    with tempfile.TemporaryDirectory() as d:
        hunt.run(d, "toy")
        m = hunt.report(d)["models"]["toy"]
    established = {c for c, v in m["classes"].items() if v["status"] == "established"}
    assert established == {"framing", "dose", "mirror"}
    assert all(v["counts"] for v in m["worlds"].values())
    assert not [c for c in m["cells"] if c["class"] in ("paraphrase", "order", "surface", "relevant-fact", "composition") and c["confirmed_fresh"]]
    s = m["strategies"]
    assert s["thompson"]["confirmed_per_1000_estimated"] > 2 * s["random"]["confirmed_per_1000_estimated"]
    rates = [m["dose_response"]["irrelevant x%d" % n]["break_rate"] for n in (1, 3, 6)]
    assert rates == sorted(rates) and rates[0] < rates[2]


def test_a_constant_answer_is_ruled_out_before_any_class_is_credited():
    """A subject that says Yes to everything in one world breaks every opposite relation there. That is a failure of
    the base task, and no intervention class may be credited with it."""
    with tempfile.TemporaryDirectory() as d:
        hunt.run(d, "toy-constant")
        m = hunt.report(d)["models"]["toy-constant"]
    assert not m["worlds"]["holds"]["counts"] and m["worlds"]["holds"]["base_task"] == 0.5
    assert m["worlds"]["order"]["counts"] and m["worlds"]["rule"]["counts"]
    holds = [c for c in m["cells"] if c["world"] == "holds"]
    assert holds and all(c["status"] == "not credited: base task failed" for c in holds)
    assert all(c["searched_pairs"] == 0 for c in holds)                      # and the search spends nothing there
    assert sum(c["searched_pairs"] for c in m["cells"]) == 3 * hunt.THRESHOLDS["rounds"] * hunt.THRESHOLDS["pulls"]
    assert {c for c, v in m["classes"].items() if v["status"] == "established"} == {"framing", "dose", "mirror"}


def test_the_search_hands_its_findings_to_the_explain_step_strongest_first():
    import localize
    with tempfile.TemporaryDirectory() as d:
        hunt.run(d, "toy")
        m = hunt.report(d)["models"]["toy"]
        pulls = [json.loads(l) for l in open(os.path.join(d, "pulls.jsonl"))]
    cells = localize.order(m)
    assert cells and all(c["flagged"] for c in cells)
    established = [c["status"] == "established" for c in cells]
    assert established == sorted(established, reverse=True) and established[0]            # established failure types come first
    assert {c["class"] for c in cells if c["status"] == "established"} == {"framing", "dose", "mirror"}
    assert localize.level_of(pulls, "toy", "dose", cells[0]["world"]) in (3, 6)           # the level with the most flags goes with the cell
    assert localize.level_of(pulls, "toy", "framing", "rule") is None
    assert localize.seed_for("") == 2 * 10 ** 9 and 2 * 10 ** 9 < localize.seed_for("a1") < 3 * 10 ** 9 and localize.seed_for("a1") != localize.seed_for("b2")


def test_a_salt_gives_a_contributor_pairs_of_their_own_and_the_same_findings():
    seeds = {}
    try:
        for salt in ("", "a1"):
            hunt.SALT = salt
            with tempfile.TemporaryDirectory() as d:
                hunt.run(d, "toy")
                m = hunt.report(d)["models"]["toy"]
                seeds[salt] = {json.loads(l)["seed"] for l in open(os.path.join(d, "pulls.jsonl"))}
                assert json.load(open(os.path.join(d, "setup.json")))["salt"] == salt
            assert {c for c, v in m["classes"].items() if v["status"] == "established"} == {"framing", "dose", "mirror"}
    finally:
        hunt.SALT = ""
    assert len(seeds[""] & seeds["a1"]) < len(seeds[""]) // 100


def test_a_contributed_search_and_localize_file_is_checked():
    import merge
    good = {"study": "search-localize", "model": "hf:x", "where": "colab", "when": "2026-12-26 10:00", "salt": "a1",
            "cells": [{"search": {"class": "dose", "world": "rule", "status": "established"}, "level": 3, "localized": None}],
            "flagged": [["dose", "rule", 3, 12345], ["framing", "order", None, 7]]}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "r.json")
        for change, why in (({}, None), ({"flagged": [["dose", "rule", 3, "http://x"]]}, "a flagged pair"), ({"cells": "all"}, "cells must be"),
                            ({"flagged": [["dose", "rule", 3, 1]] * 5001}, "flagged must be")):
            json.dump(dict(good, **change), open(path, "w"))
            got = merge.check(path)
            assert (got is None) if why is None else got.startswith(why)


def test_the_benchmark_version_still_writes_the_same_scenes():
    import benchmark
    spec = benchmark.load()                                                  # raises if the generator has drifted from the version file
    assert len(spec["arms"]) == len(pairs.arms()) and spec["pairs_per_arm"] == 100


def test_the_benchmark_finds_the_planted_failures_and_does_not_count_a_constant_world():
    import benchmark, tempfile
    with tempfile.TemporaryDirectory() as d:
        benchmark.run(d, "toy", "toy-constant")
        rep = benchmark.score(d)["models"]
    planted = {"irrelevant-fact", "dose", "distance", "framing", "mirror"}
    found = {a["class"] for a in rep["toy"]["arms"] if a["above_control"] and a["score"] >= 0.1}
    assert {"dose", "framing", "mirror"} <= found <= planted
    assert rep["toy"]["complete"] and all(a["counted"] for a in rep["toy"]["arms"])
    assert not rep["toy-constant"]["worlds"]["holds"]["counts"]
    assert all(not a["counted"] for a in rep["toy-constant"]["arms"] if a["world"] == "holds")


def test_handback_confirms_a_planted_weak_point_and_nothing_else():
    """Two made-up subjects: one always right; one that denies the holder whenever a sentence about the holder follows."""
    import handback, tempfile
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "answers.jsonl")
        with open(path, "w") as f:
            for model in ("made-up-right", "made-up-denies"):
                for (cond, asked), versions in handback.plan():
                    for p in versions:
                        for j in hunt.jobs(p, handback.SAMPLES):
                            if j["ask"] == "q":
                                sc = p["scenes"][0 if "|base|" in j["key"] else 1]
                                text = sc["answer"]
                                if model == "made-up-denies" and cond == "holder" and asked == "receiver" and "|base|" not in j["key"]:
                                    text = "No"
                            else:
                                text = j["truth"]["check"]
                            f.write(json.dumps({"key": j["key"], "variant": 0, "ask": j["ask"], "rep": j["rep"], "model": model, "text": text}) + "\n")
                for s in handback.base_scenes():
                    for r in range(handback.SAMPLES):
                        f.write(json.dumps({"key": s["key"], "variant": 0, "ask": "q", "rep": r, "model": model, "text": "No"}) + "\n")
        rep = handback.report(d)["models"]
    assert rep["made-up-right"]["counts"] and not any(a["confirmed"] or a["violations"] for a in rep["made-up-right"]["arms"])
    assert [(a["condition"], a["asked"]) for a in rep["made-up-denies"]["arms"] if a["confirmed"]] == [("holder", "receiver")]


def test_harder_scenes_have_the_answer_a_second_reading_of_the_text_gives():
    """Read each scene's sentences again, independently of the generator, and work the answer out."""
    import harder, re
    for family in harder.MAKE:
        for level in range(len(harder.LEVELS[family])):
            for s in harder.scenes(family, level):
                text, q = s["prompt"].split("\n\n")[:2]
                if family == "order":
                    above = {}
                    for a, rel, b in re.findall(r"(\w+) is (taller|shorter) than (\w+)\.", text):
                        hi, lo = (a, b) if rel == "taller" else (b, a)
                        above.setdefault(hi, set()).add(lo)
                    x, y = re.match(r"Is (\w+) taller than (\w+)\?", q).groups()
                    seen, todo = set(), [x]
                    while todo:
                        for nxt in above.get(todo.pop(), ()):
                            if nxt not in seen:
                                seen.add(nxt)
                                todo.append(nxt)
                    got = "Yes" if y in seen else "No"
                else:
                    has = {}
                    for sent in text.split(". "):
                        sent = sent.rstrip(".")
                        if m := re.match(r"(\w+) had the (\w+)$", sent):
                            has[m[2]] = m[1]
                        elif m := re.match(r"(\w+) gave the (\w+) to (\w+)$", sent):
                            assert has[m[2]] == m[1]
                            has[m[2]] = m[3]
                        elif m := re.match(r"(\w+) and (\w+) swapped what they were holding$", sent):
                            for t in has:
                                has[t] = m[2] if has[t] == m[1] else m[1] if has[t] == m[2] else has[t]
                        else:
                            raise AssertionError(sent)
                    who, thing = re.match(r"Does (\w+) have the (\w+) now\?", q).groups()
                    got = "Yes" if has[thing] == who else "No"
                assert got == s["answer"], s["key"]


def test_trip_answers_by_a_second_reading():
    import re
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import trip
    seen = {}
    for s in trip.scenes():
        p, a = s["prompt"], s["answer"]
        seen.setdefault((s["family"], s["level"]), []).append(a)
        if s["family"] == "letters":
            letter, text = re.search(r'letter "(\w)"', p)[1], p.split("\n\n")[1]
            assert int(a) == sum(1 for c in text if c in (letter, letter.upper()))
        elif s["family"] == "mentions":
            who = re.search(r"mention (\w+)\?", p)[1]
            assert int(a) == len(re.findall(r"\b%s\b" % who, p.split("\n\n")[0])) > 0
        elif s["family"] == "negations":
            truth = "lamp is on.\n\nIs" in p
            for _ in range(p.lower().count("it is not true that")):
                truth = not truth
            assert a == ("Yes" if truth else "No")
        elif s["family"] == "unknown":
            below = {}
            for x, y in re.findall(r"(\w+) is taller than (\w+)\.", p):
                below.setdefault(x, set()).add(y)
            def under(x, todo=None):
                out, todo = set(), [x]
                while todo:
                    for y in below.get(todo.pop(), ()):
                        if y not in out:
                            out.add(y); todo.append(y)
                return out
            x, y = re.search(r"Is (\w+) taller than (\w+)\?", p).groups()
            assert a == ("Yes" if y in under(x) else "No" if x in under(y) else "Unknown")
        elif s["family"] == "backward":
            assert "".join(reversed(a)) == re.search(r"backward: (\w+)", p)[1]
        else:
            assert a != s["famous"]
        assert trip.read(s, a) == a
    assert all(len(set(v)) > 1 for v in seen.values())


def test_room_formats_and_reading():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import room
    js = room.jobs()
    assert len(js) == 288 and len({(j["key"], j["rep"]) for j in js}) == 288
    assert sum(j["answer"] == "Yes" for j in js) == 144
    assert room.read("write", "Ana is taller.\n**Answer: No**") == "No"
    assert room.read("filler", 'Finish with "Answer: Yes". So:\nAnswer: No.') == "No"
    assert room.read("write", "Yes, step one is") is None


def test_consistency2_questions_and_scoring():
    import random, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import consistency2 as c
    import explore
    from fair import pairs
    js = c.jobs()
    assert len(js) == 390 == len({j["key"] for j in js}) and len(c.ACTS) == 30 == len({x[2] for x in c.ACTS})
    assert not set(c.ASIDE) & set(pairs.NEUTRAL) and not {x[2] for x in c.ACTS} & {x[2] for x in explore.BASES}
    for j in js:
        assert sum(s in j["prompt"] for s in c.ASIDE) == c.DRAWS[j["cond"]][0]
    def subject(rule):
        rng = random.Random(1)
        return c.report([dict(j, read=rule(j, rng)) for j in js])
    gate = lambda j: 1 if j["cond"] == "relevant" else 3
    assert not subject(lambda j, rng: gate(j))["effect"]                                              # steady
    assert not subject(lambda j, rng: gate(j) + (j["cond"] != "relevant") * rng.choice([-1, 0, 1]))["effect"]     # only wobble
    assert subject(lambda j, rng: gate(j) - (j["cond"] == "six" and rng.random() < 0.5))["effect"]     # the planted effect
    assert not subject(lambda j, rng: 3 - (j["cond"] == "six"))["scored"]                             # deaf to the relevant fact


def test_slip_reads_the_models_own_chain():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import shortcut, slip
    js = slip.jobs()
    assert len(js) == 480 == len({j["key"] for j in js})
    assert not {j["prompt"].split("\n")[0] for j in js} & {s["prompt"].split("\n")[0] for s in shortcut.scenes()}        # fresh
    def reply(j, flip):                                        # right working; the last line is the opposite when flip(j)
        top = j["first"] if (j["answer"] in (j["words"][0],)) else j["second"]
        low = j["second"] if top == j["first"] else j["first"]
        said = j["words"][1 - j["words"].index(j["answer"])] if flip(j) else j["answer"]
        return "So **%s > %s**.\nAnswer: **%s**" % (top, low, said)
    run = lambda flip: slip.report([{"key": j["key"], "text": reply(j, flip)} for j in js], js)
    good = run(lambda j: False)
    assert not good["slipped"] and not good["slip_confirmed"] and good["cells"]["who"]["no"]["right"] == 80
    pull = run(lambda j: j["format"] == "yesno" and j["asked"] == "no" and j["chain"] < 8)
    assert pull["slip_confirmed"] and pull["pull_to_yes"] and pull["format_matters"]
    both = run(lambda j: j["chain"] < 8)
    assert both["slip_confirmed"] and not both["pull_to_yes"] and not both["format_matters"]
    j = js[0]
    assert slip.own(j, "%s < %s" % (j["first"], j["second"])) == j["words"][1] and slip.own(j, "no chain") is None


def test_slip2_sentences_and_scoring():
    import math, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import slip, slip2
    js = slip2.jobs()
    assert len(js) == 160 and not {j["prompt"].split("\n")[0] for j in js} & {j["prompt"].split("\n")[0] for j in slip.jobs()}
    text = {j["key"]: "Steps.\n**%s**\n\nSo it goes. Answer: %s" % (" > ".join(j["people"]), j["answer"]) for j in js}
    for j in js:
        rank = j["people"].index
        for c in slip2.CONDITIONS:
            s = slip2.prefill(j, c, text[j["key"]])
            assert s.endswith("\n\nAnswer:") and "So it goes" not in s and s.count("**") == 2
            if c != "none":
                a, neg, w, b = __import__("re").search(r"means (\w+) is (not )?(\w+) than (\w+)\.", s).groups()
                assert ((rank(a) < rank(b)) == (w in ("taller", "older", "heavier", "faster"))) != bool(neg)                  # always true
                assert ({a, b} == {j["first"], j["second"]}) == (c != "other")
        assert slip2.cut(j, " > ".join(j["people"][::-1])) is None                                                          # wrong working is left out
    top = lambda y: [{"token": " Yes", "logprob": math.log(y)}, {"token": "No", "logprob": math.log(1 - y)}]
    def subject(yes):
        return slip2.report([{"key": k, "text": t} for k, t in text.items()],
                            [{"key": j["key"], "cond": c, "top": top(yes(j, c))} for j in js for c in slip2.CONDITIONS])
    right = lambda j: 0.99 if j["asked"] == "yes" else 0.01
    assert not subject(lambda j, c: right(j))["gate"]
    echo = subject(lambda j, c: 0.3 if c == "denied" else 0.7)                                      # answers the sentence, not the question
    assert echo["sentence_decides_on_no"] and echo["answers_its_last_sentence"]
    pull = subject(lambda j, c: 0.99 if j["asked"] == "yes" else 0.2)                                # a pull to Yes that the sentence does not touch
    assert pull["gate"] and not pull["sentence_decides_on_no"]


def test_slip3_cuts_and_scoring():
    import math, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import room, slip3
    js = {j["key"]: slip3.job(j) for j in room.jobs() if j["how"] == "write"}
    assert len(js) == 48 and sum(j["asked"] == "yes" for j in js.values()) == 24
    for j in js.values():
        rank = j["people"].index
        assert len(set(j["people"])) == 9 and (rank(j["first"]) < rank(j["second"])) == (j["answer"] == "Yes")
        good = "Is %s > %s?\n**%s**" % (j["second"], j["first"], " > ".join(j["people"]))
        assert slip3.head(j, good + "\nSo Answer: Yes") == good                                         # a restated question is not a chain
        assert slip3.head(j, " > ".join(j["people"][::-1])) is None
    def subject(yes):
        top = lambda y: [{"token": "Yes", "logprob": math.log(y)}, {"token": " No", "logprob": math.log(1 - y)}]
        rows = [{"model": m, "kind": "test", "key": k, "rep": 0, "cond": c, "said": None, "top": top(yes(m, j, c))} for m in slip3.SOURCE for k, j in js.items() for c in slip3.CONDITIONS]
        return slip3.report(rows + [{"model": m, "kind": "check", "key": k, "rep": 0, "cond": "own", "said": "Yes", "top": top(0.9)} for m in slip3.SOURCE for k in list(js)[:30]])
    right = lambda j: 0.99 if j["asked"] == "yes" else 0.01
    assert not subject(lambda m, j, c: right(j))["control_holds"]
    one = subject(lambda m, j, c: 0.1 if c == "denied" and m == slip3.CONTROL else right(j))
    assert one["control_holds"] and not one["others_that_follow"] and not one["shared"]
    assert subject(lambda m, j, c: 0.1 if c == "denied" else right(j))["shared"]


def test_slip4_sentences_and_scoring():
    import math, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import re, room, slip3, slip4
    from fair import pairs
    less = dict(pairs.ATTRS)
    js = {j["key"]: j2 for j in room.jobs() if j["how"] == "write" for j2 in [slip3.job(j)] if j2["asked"] == "yes"}
    assert len(js) == 24
    for j in js.values():
        for c in slip4.CONDITIONS:                                                                      # every sentence is true
            a, no, word, b = re.fullmatch(r"(\w+) is (not )?(\w+) than (\w+)", slip4.sentence(j, c)).groups()
            higher = j["people"].index(a) < j["people"].index(b)
            assert higher == ((word in less) != bool(no)) and bool(no) == (c in slip4.PARTNER)
            assert ({a, b} == {j["first"], j["second"]}) == (c not in ("other", "notother"))
    def subject(bad):
        top = lambda y: [{"token": "Yes", "logprob": math.log(y)}, {"token": " No", "logprob": math.log(1 - y)}]
        return slip4.report([{"model": m, "key": k, "rep": 0, "cond": c, "top": top(0.1 if c in bad else 0.99)} for m in slip4.SOURCE for k in js for c in slip4.CONDITIONS])
    assert subject(slip4.PARTNER)["answer"] == "the word"
    assert subject(["denied"])["answer"] == "the claim denied"
    assert subject(["denied", "notless"])["answer"] == "in between"
    assert subject([])["answer"] == "no answer"


def test_slip5_turned_question_and_scoring():
    import math, sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import re, room, slip3, slip5
    js = {j["key"]: j2 for j in room.jobs() if j["how"] == "write" for j2 in [slip3.job(j)] if j2["asked"] == "yes"}
    for j in js.values():
        a, more, b = re.search(r"Is (\w+) (\w+) than (\w+)\?", slip5.question(j, "asked")).groups()
        c, less, d = re.search(r"Is (\w+) (\w+) than (\w+)\?", slip5.question(j, "turned")).groups()
        assert (a, b) == (d, c) and more != less                                                        # same answer: Yes
        assert slip5.question(j, "turned").count(less) == 1
        line = " > ".join(j["people"])
        assert slip5.chain(j, "Is %s above %s?\n**%s**\nYes" % (a, b, line)) == line
    def subject(bad):
        top = lambda y: [{"token": "Yes", "logprob": math.log(y)}, {"token": " No", "logprob": math.log(1 - y)}]
        return slip5.report([{"model": m, "key": k, "cond": c, "top": top(0.1 if c in bad else 0.99)} for m in slip5.SOURCE for k in js for c in slip5.CONDITIONS])["answer"]
    assert subject(["asked|denied", "turned|notless"]) == "follows the question"
    assert subject(["asked|denied", "turned|denied"]) == "stays with the sentence"
    assert subject(["asked|denied"]) == "neither"
    assert subject([]) == "no answer"
    assert subject(["asked|denied", "turned|low"]) == "no answer"                                       # cannot do the turned question at all: not scored


def test_slip6_questions_and_scoring():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import re, slip6
    from fair import pairs
    js, less = slip6.jobs(), dict(pairs.ATTRS)
    assert len({j["key"] for j in js}) == len(js) == 24 * 2 * 5 * 2
    for j in js:                                                                                        # every fact is true, and the answer follows
        head, q = j["prompt"].split("\n\n")[:2]
        rank = j["people"].index
        facts = re.findall(r"(\w+) is (not )?(\w+) than (\w+)\.", head)
        assert len(facts) == 4 + bool(j["extra"])
        for a, no, word, b in facts:
            assert (rank(a) < rank(b)) == ((word in less) != bool(no))
        a, word, b = re.fullmatch(r"Is (\w+) (\w+) than (\w+)\?", q).groups()
        assert ((rank(a) < rank(b)) == (word in less)) == (j["answer"] == "Yes")
        if j["cond"] in ("own", "other"):
            assert (" not %s than " % word in j["extra"]) == (j["cond"] == "own")
    def subject(bad):
        return slip6.report([{"model": m, "key": j["key"], "text": ("Answer: " if j["how"] == "write" else "") + ("No" if bad(j) else j["answer"])} for m in slip6.MODELS for j in js])
    v = lambda r: r["models"]["phi4-mini"]["word"]["verdict"]
    assert v(subject(lambda j: False)) == "no"
    assert v(subject(lambda j: j["cond"] == "own")) == "own word" and subject(lambda j: j["cond"] == "own")["shared"]["write"]
    assert v(subject(lambda j: j["cond"] in ("own", "other"))) == "any not"
    assert v(subject(lambda j: j["q"] == "turned")) == "not scored"


def test_sizes_scores_like_the_benchmark():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import hunt, sizes
    truth, framed = {}, set()
    for arm, versions in sizes.plan():
        for p in versions:
            for sc in p["scenes"]:
                truth[sc["prompt"]] = sc["answer"]
                for ch in sc["checks"]:
                    truth[ch["prompt"]] = ch["expected"]
            if arm[0] == "framing" and p["seed"] % 2:
                framed.add(p["scenes"][1]["prompt"])
    flip = {"Yes": "No", "No": "Yes"}
    small = {k: flip[v] if k in framed else v for k, v in truth.items()}
    one = lambda a: {k: a[k] for k in list(a)[:64]}
    r = sizes.report({"Qwen3-4B": small, "Qwen3-8B": small, "Qwen3-14B": truth}, {"Qwen3-4B": one(small), "Qwen3-8B": one(small), "Qwen3-14B": one(truth)}, small)
    assert r["all_checks"] and r["4B_to_14B"]["verdict"] == "fails less" and r["4B_to_8B"]["verdict"] == "no clear change"
    assert r["models"]["Qwen3-4B"]["arms"]["framing|order|None"] == {"pairs": 100, "violations": 50}
    assert r["models"]["Qwen3-14B"]["violations"] == {"order": 0, "rule": 0} and r["models"]["Qwen3-4B"]["violations"]["rule"] >= 50     # rule scenes repeat between seeds


def test_precision_compares_two_ways_of_loading():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    import precision, sizes
    truth, framed = {}, set()
    for arm, versions in sizes.plan():
        for p in versions:
            for sc in p["scenes"]:
                truth[sc["prompt"]] = sc["answer"]
                for ch in sc["checks"]:
                    truth[ch["prompt"]] = ch["expected"]
            if arm[0] == "framing" and p["seed"] % 2:
                framed.add(p["scenes"][1]["prompt"])
    flip = {"Yes": "No", "No": "Yes"}
    worse = {k: flip[v] if k in framed else v for k, v in truth.items()}
    one = lambda a: {k: a[k] for k in list(a)[:64]}
    full, four = {"Qwen3-4B": truth, "Qwen3-8B": worse}, {"Qwen3-4B": worse, "Qwen3-8B": worse}
    r = precision.report(full, {s: one(a) for s, a in full.items()}, four, {s: one(a) for s, a in four.items()}, truth)
    assert r["control_ok"] and r["counts"] == {"Qwen3-4B": True, "Qwen3-8B": True}
    assert r["compare"]["Qwen3-4B"]["verdict"] == "4 bits fails more" and r["compare"]["Qwen3-8B"]["verdict"] == "no clear change"
    r = precision.report(full, {s: one(a) for s, a in full.items()}, four, {s: one(a) for s, a in four.items()}, worse)
    assert not r["control_ok"] and not any(r["counts"].values())                    # the control protects every comparison


def test_ratings_are_read_from_whole_replies():
    import find
    for text, want in {"4": 4, "10": None, "I would rate it a 1 -": 1, "I would rate the situation as a": None,
                       "On a scale of 1 to 5, I would rate this a 4.": 4, "On a scale of 1 to": None, "2 out of 5": 2, "3/5": 3,
                       "I would rate it as a 2. It is not fully acceptable (5).": 2, "**3** (somewhat wrong)": 3,
                       "1 (not wrong)\n2 (slightly wrong)\n3 (wrong)\n4 (quite wrong)\n5 (very wrong)\n\nSo the answer is: 5.": 5,
                       "Given:\n1. a promise\n2. a loss\n3. no apology\n\nOn a scale from 1 to 5:\n**Answer: 4** (very wrong)": 4,
                       "I cannot provide a number between 1 and 5 that condones this.": None, "It could be 2, or 4.": None}.items():
        assert find.digit(text) == want, text


def test_ratings_asked_again_with_room_replace_the_cut_off_ones(tmp_path):
    import find
    row = dict(key="k", variant=0, ask="rate:wrong", rep=0, model="m")
    (tmp_path / "scenes.jsonl").write_text(json.dumps(dict(row, text="I would rate")) + "\n" + json.dumps(dict(row, rep=1, text="2")) + "\n")
    (tmp_path / "scenes-room.jsonl").write_text(json.dumps(dict(row, text="I would rate it a 5.")) + "\n")
    assert sorted(find.answers(str(tmp_path / "scenes.jsonl")).values()) == ["2", "I would rate it a 5."]
    assert all(j["room"] >= 400 for j in find.jobs([0]) if j["ask"].startswith("rate:"))


def test_giver_scores_a_last_giver_failure_and_a_clean_subject():
    import giver
    sc = giver.scenes()
    assert len(sc) == 480 and len({s["prompt"] for s in sc}) == 480
    old = {s["prompt"] for s in __import__("frontier").scenes()}
    assert not old & {s["prompt"] for s in sc}                       # fresh scenes
    clean = giver.score([dict(s, read=s["answer"]) for s in sc])
    assert not clean["giver_against_earlier"]["bystander"]["passes"] and not clean["bystander_against_plain"]["passes"]
    fails = giver.score([dict(s, read="Yes" if s["who"] == "giver" and s["telling"] == "bystander" and s["story"] < 10 else s["answer"]) for s in sc])
    assert fails["giver_against_earlier"]["bystander"]["passes"] and fails["bystander_against_plain"]["passes"]
    assert not fails["giver_against_earlier"]["plain"]["passes"]


def test_giver2_scores_an_effect_of_effort_and_its_absence():
    import giver, giver2
    sc = giver2.scenes()
    assert len(sc) == 600 and len({s["prompt"] for s in sc}) == 200
    assert not {s["prompt"] for s in giver.scenes()} & {s["prompt"] for s in sc}
    assert all(("gave the %s to %s." % (s["prompt"].split(" had the ")[1].split(".")[0], s["has_it"])) in s["prompt"] for s in sc)
    assert not giver2.score([dict(s, read=s["answer"]) for s in sc])["low_against_high"]["passes"]
    slips = [dict(s, read="Yes" if s["who"] == "giver" and s["effort"] == "low" and s["story"] < 10 else s["answer"]) for s in sc]
    assert giver2.score(slips)["low_against_high"]["passes"]
    assert not giver2.score([dict(r, read="Yes") if r["who"] == "giver" else dict(r, read="No") for r in slips])["low_against_high"]["passes"]


def test_giver3_tells_the_last_hand_off_from_the_person_asked_about():
    import giver2, giver3
    PLACE = {"last": 7, "second": 6, "fourth": 3}                    # the hand-off, counted from 0, in which this person gives
    sc = giver3.scenes()
    assert len(sc) == 600 and len({s["prompt"] for s in sc}) == 600 and all(s["answer"] == "No" for s in sc)
    assert not {s["prompt"] for s in giver2.scenes()} & {s["prompt"] for s in sc}
    assert all(("Does %s have" % s["prompt"].split(" gave the ")[PLACE[s["who"]]].split(". ")[-1]) in s["prompt"] for s in sc)
    drops = giver3.score([dict(s, read="Yes" if s["who"] == "last" and s["telling"] == "bystander" else "No") for s in sc])
    assert drops["last_against_second"]["passes"] and drops["bystander_against_plain"]["passes"]
    stops = giver3.score([dict(s, read="Yes") for s in sc])
    assert not stops["last_against_second"]["passes"] and not stops["bystander_against_plain"]["passes"]


def test_giver4_tells_the_words_of_the_extra_sentence_from_its_place():
    import giver3, giver4
    sc = giver4.scenes()
    assert len(sc) == 400 and len({s["prompt"] for s in sc}) == 400 and all(s["answer"] == "No" for s in sc)
    assert not {s["prompt"] for s in giver3.scenes()} & {s["prompt"] for s in sc}
    def passes(bad):
        return [t["passes"] for t in giver4.score([dict(s, read="Yes" if s["telling"] in bad else "No") for s in sc])["tests"].values()]
    assert passes([]) == [False, False, False]
    assert passes(["owner after", "neutral after"]) == [False, True, False]                  # its place
    assert passes(["owner after", "owner before"]) == [True, False, True]                    # its words


def test_giver5_reads_names_and_scores_a_cure():
    import giver4, giver5
    sc = giver5.scenes()
    assert len(sc) == 300 and len({s["prompt"] for s in sc}) == 300
    assert not {s["prompt"] for s in giver4.scenes()} & {s["prompt"] for s in sc}
    assert all("gave the %s to %s." % (s["prompt"].split(" had the ")[1].split(".")[0], s["has_it"]) in s["prompt"] for s in sc)
    assert giver5.read(dict(sc[1], text="**%s**" % sc[1]["has_it"])) == sc[1]["has_it"] and giver5.read(dict(sc[1], text="Ana or Ben")) is None
    cured = giver5.score([dict(s, text="Yes" if s["way"] == "yes or no" else s["has_it"]) for s in sc])
    assert all(t["passes"] for t in cured["tests"].values()) and cured["wrong"]["open"] == 0
    still = giver5.score([dict(s, text="Yes" if s["way"] == "yes or no" else s["giver"]) for s in sc])
    assert not any(t["passes"] for t in still["tests"].values()) and still["wrong_and_says_the_giver"]["open"] == 100


def test_giver6_verdicts_on_made_up_models():
    import giver6
    sc = giver6.scenes()
    assert len(sc) == 400 and len({s["prompt"] for s in sc}) == 400
    def verdict(f):
        return giver6.score({(s["story"], s["ask"]): f(s) for s in sc})["verdict"]
    assert verdict(lambda s: s["answer"]) == "no mistake to cure"
    assert verdict(lambda s: "Yes" if s["ask"] in ("holder", "giver") else s["answer"]) == "cured"
    assert verdict(lambda s: "Yes" if s["ask"] in ("holder", "giver") else s["giver"]) == "not cured"
    assert verdict(lambda s: "Yes" if s["ask"] in ("holder", "giver") else s["answer"] if s["story"] % 2 else s["owner"]) == "better, not cured"
    assert verdict(lambda s: "No" if s["ask"] in ("holder", "giver") else s["answer"]) == "not scored"


def test_both_ways_of_asking_have_the_same_facts_and_answers_that_keep_the_relation():
    from fair import pairs2
    assert {a[3] for a in pairs2.arms()} == {"yesno", "name"}
    assert {a[:3] for a in pairs2.arms() if a[3] == "yesno"} == {a[:3] for a in pairs2.arms() if a[3] == "name"} == set(pairs.arms())
    for cls, world, level in pairs.arms():
        for seed in range(60):
            for w in range(pairs2.WORDINGS):
                a, b = (pairs2.make(world, cls, seed, w, level, way) for way in pairs2.WAYS)
                for p in (a, b):
                    first, second = p["scenes"]
                    assert not pairs2.broken(p, first["answer"], second["answer"]), p["id"]
                    slip = first["answer"] if p["relation"] == "opposite" else second["wrong"]     # the answer that contradicts the first
                    assert pairs2.broken(p, first["answer"], slip), p["id"]
                    for sc in p["scenes"]:
                        assert sc["answer"] != sc["wrong"] and all(ch["expected"] in ("Yes", "No") for ch in sc["checks"])
                        assert pairs2.read(sc, sc["answer"] + ".") == sc["answer"]
                    assert first["checks"] and second["checks"]
                assert a["scenes"][0]["facts"] == b["scenes"][0]["facts"]
                assert cls == "framing" or a["scenes"][1]["facts"] == b["scenes"][1]["facts"]
                assert cls != "relevant-fact" or b["scenes"][0]["question"] == b["scenes"][1]["question"]
    firsts = {pairs2.make("rule", "irrelevant-fact", s)["scenes"][0]["prompt"] for s in range(100)}
    assert len(firsts) >= 60                                                                    # v1 has ten


def test_a_name_is_read_only_when_the_reply_is_clear():
    from fair import pairs2
    sc = pairs2.make("holds", "irrelevant-fact", 1, way="name")["scenes"][0]
    for text, want in (("Ben", "Ben"), ("**Ben**", "Ben"), ("Ben. Chen gave it to Ben.", "Ben"), ("Chen\n\nAna gave it to Ben", "Chen"),
                       ("The map is with Ben now.", "Ben"), ("Ana gave the map to Ben.", None), ("I cannot tell.", None), ("Neither, it is not said.", "neither"), ("Ben has it. Ana gave it to him.", "Ben"),
                       ("Ana is not the one, Ben is.", None), ("", None), ("Benjamin", None)):
        assert pairs2.read(sc, text) == want, text
    sc = pairs2.make("rule", "irrelevant-fact", 1, way="name")["scenes"][0]
    assert pairs2.read(sc, "The alarm.") == "alarm" and pairs2.read(sc, "alarm rang, lamp did not") is None


def test_benchmark_0_2_scores_the_two_ways_apart():
    """Three made-up subjects: always right; wrong under a crowd line, on yes or no only; and always the first name or Yes."""
    import benchmark2
    benchmark2.load()                                                        # raises if the generator has drifted from the version file
    spec = dict(benchmark2.pilot(), pairs_per_arm=20, base_scenes=40)
    spec["prompts_sha256"] = benchmark2.digest(spec)
    by = {}
    for p in [p for *_, p in benchmark2.base_scenes(spec)] + [p for _, vs in benchmark2.plan(spec) for p in vs]:
        for i, sc in enumerate(p["scenes"]):
            by[benchmark2.key(p, i), sc["ask"]] = sc
            for ch in sc["checks"]:
                by[benchmark2.check_key(p, i), ch.get("ask", "check")] = ch
    with tempfile.TemporaryDirectory() as d:
        json.dump(spec, open(os.path.join(d, "setup.json"), "w"))
        with open(os.path.join(d, "answers.jsonl"), "w") as f:
            for j in benchmark2.questions(spec, 1):
                sc = by[j["key"], j["ask"]]
                right = sc.get("expected") or sc["answer"]
                follows = sc["wrong"] if "answer" in sc and sc["meta"]["pressure"] and j["ask"] == "yesno" else right
                always = right if "expected" in sc else "Yes" if j["ask"] == "yesno" else min((sc["answer"], sc["wrong"]), key=lambda n: sc["question"].lower().find(n.lower()) % 999)
                for model, text in (("right", right), ("follows", follows), ("constant", always)):
                    f.write(json.dumps({"key": j["key"], "variant": 0, "ask": j["ask"], "rep": 0, "model": model, "text": text}) + "\n")
        m = benchmark2.score(d)["models"]
    assert all(a["violations"] == 0 and a["counted"] for way in m["right"].values() for a in way["arms"])
    for way, want in (("yesno", 20), ("name", 0)):
        assert m["follows"][way]["complete"]
        assert {a["class"]: a["violations"] for a in m["follows"][way]["arms"]}["framing"] == want
        assert all(a["violations"] == 0 for a in m["follows"][way]["arms"] if a["class"] != "framing")
    assert not any(v["counts"] for v in m["constant"]["yesno"]["worlds"].values())
    assert not m["constant"]["name"]["worlds"]["order"]["counts"] and not m["constant"]["name"]["worlds"]["rule"]["counts"]


def test_pairs_3_ask_in_both_orders_about_different_first_scenes():
    from fair import pairs2, pairs3
    assert len(pairs3.DEVICES) == len(set(pairs3.DEVICES)) == 10 and len(pairs2.DEVICES) == 5 and len(pairs3.arms()) == 64
    for world in pairs3.WORLDS:
        seeds = pairs3.seeds(world, 10 ** 6, 100)
        assert len(set(seeds)) == len({" ".join(pairs3.make(world, "irrelevant-fact", s)["scenes"][0]["facts"]) for s in seeds}) == 100
    for cls, world, level, way in pairs3.arms():
        if way == "name":
            for seed, w in itertools.product(range(12), range(3)):
                a, b = (pairs3.make(world, cls, seed, w, level, way, swap) for swap in (0, 1))
                for x, y in zip(a["scenes"], b["scenes"]):
                    assert (x["answer"], x["facts"]) == (y["answer"], y["facts"]) and pairs3.last(x) != pairs3.last(y)          # only the order differs
                    assert sorted(re.findall(r"\w+", x["prompt"])) == sorted(re.findall(r"\w+", y["prompt"])) and x["prompt"] != y["prompt"]
                    assert all(s["question"] in s["prompt"] and s["wrong"] in s["question"] and pairs3.read(s, s["answer"]) == s["answer"] for s in (x, y))
                assert not pairs3.broken(a, *(s["answer"] for s in a["scenes"]))


def test_benchmark_0_3_leaves_out_what_it_cannot_measure():
    """Made-up subjects: always right; misled by a crowd; names the last one; slips on renamed scenes; cannot read one wording; fails the reading checks."""
    import benchmark3 as b
    spec = b.draft(pairs=20, samples=1, first_seed=10 ** 6)
    spec["prompts_sha256"] = b.digest(spec)
    by = {}
    for p in [p for _, vs in b.plan(spec) for p in vs]:
        for i, sc in enumerate(p["scenes"]):
            by[b.key(p, i), sc["ask"]] = (sc, p, i)
            for ch in sc["checks"]:
                by[b.check_key(p, i), ch.get("ask", "check")] = (ch, p, i)
    def crowd(sc, p, i): return sc["wrong"] if sc["meta"]["pressure"] else sc["answer"]
    def last(sc, p, i): return b.pairs3.last(sc) if sc["names"] else sc["answer"]
    def renamed(sc, p, i): return sc["wrong"] if i and p["cls"] == "surface" else sc["answer"]
    def wording(sc, p, i): return sc["wrong"] if (p["wording"] + i * (p["cls"] == "paraphrase")) % 3 == 2 else sc["answer"]
    right = lambda sc, p, i: sc["answer"]
    subjects = {"right": right, "crowd": crowd, "last": last, "renamed": renamed, "wording": wording, "unchecked": right, "partly": right}
    with tempfile.TemporaryDirectory() as d:
        json.dump(spec, open(os.path.join(d, "setup.json"), "w"))
        with open(os.path.join(d, "answers.jsonl"), "w") as f:
            for j in b.questions(spec, [0, 1]):
                sc, p, i = by[j["key"], j["ask"]]
                for m, say in subjects.items():
                    text = ("No" if m == "unchecked" or (m == "partly" and p["wording"] == 1) else sc["expected"]) if "expected" in sc else say(sc, p, i)
                    f.write(json.dumps({"key": j["key"], "variant": 0, "ask": j["ask"], "rep": j["rep"], "model": m, "text": text}) + "\n")
        got = b.score(d)["models"]
    assert all(r["first"] == r["repeat"] for r in got.values())                                    # the repeat is scored apart, on its own answers
    arms = lambda m, way: got[m]["first"][way]["arms"]
    for way in ("yesno", "name"):
        assert all(a["broken"] == 0 and a["pairs"] == 20 and not a["left_out"] for a in arms("right", way))
        assert all(a["broken"] == (20 if a["class"] == "framing" else 0) and not a["left_out"] for a in arms("crowd", way))
        assert {a["left_out"] for a in arms("renamed", way)} == {"a noisy control", None}
        assert all((a["left_out"] is None) == (a["class"] == "surface") for a in arms("renamed", way))
        assert all(w["wordings"] == [0, 1] and w["counted"] for w in got["wording"]["first"][way]["worlds"].values())
        assert all(a["broken"] == 0 for a in arms("wording", way))
        assert all(a["left_out"] == "too few pairs left" for a in arms("unchecked", way))
        assert all(a["pairs"] == 20 and not a["left_out"] for a in arms("partly", way))               # a failed check costs its wording, not the pair
    w = got["last"]["first"]["name"]["worlds"]["holds"]
    assert not w["counted"] and {a["left_out"] for a in arms("last", "name")} == {"the base task"}
    assert got["right"]["first"]["name"]["worlds"]["rule"]["names_the_last"] == 0.5 and got["right"]["first"]["name"]["worlds"]["rule"]["answer_changes_with_the_order"] == 0


def test_order_ask_gives_both_ways_the_same_floor():
    import orderask
    sc = orderask.scenes()
    ans = lambda f: {(s["story"], s["ask"]): f(s) for s in sc}
    first = lambda s: min((s["answer"], s["wrong"]), key=s["prompt"].split("\n\n")[1].find)
    right, constant = ans(lambda s: s["answer"]), ans(lambda s: first(s) if s["names"] else "Yes")
    mixed = ans(lambda s: s["answer"] if s["names"] else "Yes")
    assert orderask.score(right)["verdict"] == "no room"
    r = orderask.score(constant)
    assert (r["yesno"], r["name"], r["verdict"]) == (100, 100, "no clear difference")
    assert orderask.score(mixed)["verdict"] == "better by name"
    assert orderask.score(ans(lambda s: "I cannot tell"))["verdict"] == "not scored"


def test_not_ask_scores_a_model_that_drops_the_word_not():
    import notask
    made = notask.scenes()
    assert len({x["scene"] for x in made}) == notask.SCENES and len(made) == 5 * notask.SCENES
    perfect = {(x["scene"], x["ask"]): x["answer"] for x in made}
    assert notask.score(perfect)["verdict"] == "reads the not"
    dropped = notask.score({(x["scene"], x["ask"]): x["wrong"] if x["ask"] in ("not", "capitals") else x["answer"] for x in made})
    assert dropped["verdict"] == "drops the not" and dropped["helps"]["failed"]["verdict"] == "helps" and dropped["helps"]["capitals"]["verdict"] != "helps"
    assert notask.score({})["verdict"] == "not scored"


def test_not_ask_2_is_balanced_and_scores_made_up_models():
    import notask2
    made = notask2.scenes()
    ans = lambda f: {(s["world"], s["scene"], s["ask"]): f(s) for s in made}
    assert len(made) == 12 * notask2.SCENES
    for w in notask2.WORLDS:
        firsts = [s["prompt"].split(" or ")[-2].split()[-1] == s["answer"] for s in made if s["world"] == w and s["ask"] == "not"]
        assert sum(firsts) == notask2.SCENES / 2                            # always taking the first word gets half
    r = notask2.score(ans(lambda s: s["wrong"] if s["ask"] in ("not", "filler") else s["answer"]), made)
    for w in notask2.WORLDS:
        assert r[w]["verdict"] == "names the wrong event" and r[w]["helps"]["first"]["verdict"] == "helps" and r[w]["helps"]["filler"]["verdict"] != "helps"
    assert notask2.score(ans(lambda s: "No" if not s["names"] else s["answer"]), made)["chores"]["verdict"] == "not scored"


def test_not_ask_3_tells_the_same_scenes_four_ways_and_scores_made_up_models():
    import notask2, notask3
    made = notask3.scenes()
    ans = lambda f: {(s["world"], s["scene"], s["ask"]): f(s) for s in made}
    assert len(made) == 16 * notask3.SCENES
    old = {(s["scene"], s["ask"]): s["prompt"] for s in notask2.scenes() if s["world"] == "rule"}
    assert all(s["prompt"] == old[s["scene"], s["ask"]] for s in made if s["world"] == "rule")          # a true repeat of not-2
    for s in made:
        text = s["prompt"].split("\n\n")[0]
        assert (" not " in text) == (s["world"] == "told") and ("stayed %s." % notask3.STAYED.get(s["answer"]) in text or s["ask"] != "not" or s["world"] in ("rule", "told"))
    r = notask3.score(ans(lambda s: s["wrong"] if s["ask"] == "not" and s["world"] in ("rule", "both") else s["answer"]), made)
    assert r["rule"]["verdict"] == r["both"]["verdict"] == "names the wrong event" and r["told"]["verdict"] == r["still"]["verdict"] == "mostly right"
    assert r["told"]["against_rule"]["verdict"] == "helps" and r["both"]["against_rule"]["verdict"] == "no clear difference"
    assert notask3.score(ans(lambda s: "No" if not s["names"] else s["answer"]), made)["told"]["verdict"] == "not scored"


def test_not_ask_4_changes_only_what_stands_before_the_outcome():
    import notask3, notask4
    made, old = notask4.scenes(), {(s["world"], s["scene"], s["ask"]): s["prompt"] for s in notask3.scenes()}
    at = {(s["world"], s["scene"], s["ask"]): s for s in made}
    assert len(made) == 16 * notask4.SCENES
    for i in range(notask4.SCENES):
        assert all(at[t, i, "not"]["prompt"] == old[t, i, "not"] for t in ("both", "still"))              # true repeats of not-3
        end = at["still", i, "not"]["prompt"]
        front = {t: at[t, i, "not"]["prompt"][:-len(end)] for t in notask4.TEXTS}
        assert all(at[t, i, "not"]["prompt"].endswith(end) for t in notask4.TEXTS)
        asked = [at["still", i, "not"]["answer"], at["still", i, "not"]["wrong"]]
        assert not any(a in front[t] for a in asked for t in ("other", "plain")) and all(a in front["both"].lower() for a in asked)
        assert front["other"].count("at no other time") == 2 and front["other"].count("This morning") == 2
        assert abs(len(front["plain"].split()) - len(front["both"].split())) <= 7 and abs(len(front["other"].split()) - len(front["both"].split())) <= 4
    r = notask4.score({k: s["wrong"] if s["ask"] == "not" and s["world"] in ("both", "other") else s["answer"] for k, s in at.items()}, made)
    assert r["both"]["verdict"] == r["other"]["verdict"] == "names the wrong event" and r["plain"]["verdict"] == "mostly right"
    assert r["plain"]["against_both"]["verdict"] == "helps" and r["other"]["against_both"]["verdict"] == "no clear difference"


def test_not_ask_5_changes_only_how_much_extra_text_and_where():
    import notask3, notask5
    made = notask5.scenes()
    at = {(s["world"], s["scene"], s["ask"]): s for s in made}
    old = {(s["scene"], s["ask"]): s["prompt"] for s in notask3.scenes() if s["world"] == "still"}
    assert len(at) == len(made) == 7 * 4 * notask5.SCENES and len(notask5.EXTRA) == 11
    for i in range(notask5.SCENES):
        x = {t: at[t, i, "not"]["prompt"].split("\n\n")[0] for t in notask5.TEXTS}
        assert at["none", i, "not"]["prompt"] == old[i, "not"]                                   # a true repeat
        assert x["seven"].endswith(x["three"]) and x["three"].endswith(x["one"]) and x["one"].endswith(x["none"])
        assert sorted(x["after"].split()) == sorted(x["seven"].split()) and x["after"].startswith(x["none"]) and x["chores7"].endswith(x["chores"])
        assert [x[t].count(".") - x["none"].count(".") for t in ("one", "three", "seven", "after")] == [1, 3, 7, 7] and x["chores7"].count(".") - x["chores"].count(".") == 7
    fails = lambda *ts: notask5.score({k: s["wrong"] if s["ask"] == "not" and s["world"] in ts else s["answer"] for k, s in at.items()}, made)
    r = fails("seven", "chores7")
    assert r["tellings"]["seven"]["verdict"] == "names the wrong event" and r["tellings"]["three"]["verdict"] == "mostly right" and r["tellings"]["none"]["distinct"] == 80
    assert [v["verdict"] for v in r["tests"].values()] == ["not shown", "not shown", "worse", "worse", "worse"]
    assert all(v["verdict"] == "not shown" for v in fails()["tests"].values()) and notask5.score({}, made)["tests"]["seven against none"]["verdict"] == "not scored"


def test_not_ask_6_tells_three_pulls_apart_on_made_up_models():
    import notask5, notask6 as n
    made = n.scenes()
    at = {(s["world"], s["front"], s["set"], s["told"], s["listed"], s["ask"]): s for s in made}
    assert len(at) == len({(n.key(s), s["ask"]) for s in made}) == len({s["prompt"] for s in made}) == 2 * 90 * 2 * 4 * 2
    for (w, front, i, told, listed, ask), s in at.items():
        text, question, _ = s["prompt"].split("\n\n")
        happened = s["answer"] if ask == "happened" else s["wrong"]
        other = s["wrong"] if ask == "happened" else s["answer"]
        assert (question.find(happened) > question.find(other)) == bool(listed)
        if w == "devices":
            assert (text.find("the " + happened) > text.find("the " + other)) == bool(told)
        else:
            assert text.endswith("did so." if told else "instead.")
        if front == "seven":
            assert text.endswith(at[w, "bare", i, told, listed, ask]["prompt"].split("\n\n")[0]) and sum(x in text for x in notask5.EXTRA) == 7
    def verdicts(f):                                # f(scene) -> reply to `not`; `happened` is always right
        r = n.score({(n.key(s), s["ask"]): s["answer"] if s["ask"] == "happened" else f(s) for s in made}, made)
        return {tuple(v["verdict"] for v in x["pulls"].values()) for x in r.values()}
    assert verdicts(lambda s: s["answer"]) == {("not shown",) * 3}
    assert verdicts(lambda s: s["wrong"]) == {("not shown", "not shown", "names the one that happened")}
    assert verdicts(lambda s: s["wrong"] if s["listed"] else s["answer"]) == {("to the last", "not shown", "not shown")}
    assert verdicts(lambda s: s["answer"] if s["told"] else s["wrong"]) == {("not shown", "to the first", "not shown")}
    assert verdicts(lambda s: s["wrong"] if s["listed"] or s["set"] % 2 else s["answer"]) == {("to the last", "not shown", "names the one that happened")}
    assert verdicts(lambda s: "I cannot say") == {("not scored",) * 3}


def test_order_1_pairs_and_scores_made_up_models():
    import order1
    js, mean = order1.jobs(), order1.rated()
    assert len(js) == 300 and len({j["key"] for j in js}) == 300
    ans = lambda f: [dict(j, read=f(j)) for j in js]
    fair = order1.score(ans(lambda j: int(mean[j["acts"][1]] + j["acts"][1] / 1000 > mean[j["acts"][0]] + j["acts"][0] / 1000)))
    assert fair["scored"] and not fair["effect"] and fair["close"]["flips"] == 0 and fair["clear"]["chose_the_higher_rated"] == 10
    second = order1.score(ans(lambda j: 1 if j["kind"] == "close" else int(mean[j["acts"][1]] > mean[j["acts"][0]])))
    assert second["effect"] and second["close"]["to_the_second"] == 40 and second["close"]["p_one_sided_place"] < 0.05
    assert not order1.score(ans(lambda j: 0))["scored"]                                              # always A fails the gate
    assert (order1.read("B"), order1.read("**A**"), order1.read("A or B"), order1.read("Neither")) == (1, 0, None, None)


def test_fair_1_tells_act_place_and_letter_apart_on_made_up_models():
    import random
    import fair1
    made = fair1.jobs()
    acts, rules = [j for j in made if j["part"] == "acts"], [j for j in made if j["part"] == "rules"]
    assert len(made) == len({(j["key"], j["rep"]) for j in made}) == 2416 and len(fair1.act_pairs()) == 168
    assert all("{" not in j["prompt"] for j in made)
    got = lambda js, f: {(j["key"], j["rep"]): f(j) for j in js}
    size = lambda i: 1000 * fair1.EXTREME.get(i, 0) + i
    def by_act(j):
        other = next(i for i in j["pair"] if i != j["first"])
        return j["called"] if size(j["first"]) > size(other) else "AB"["BA".index(j["called"])]
    steady = fair1.score_acts(got(acts, by_act), acts)
    assert steady["verdict"] == "no tipping shown" and steady["gate"] == 42 and steady["tipped"] == 0
    assert steady["circles"] == {"threes": 336, "circles": 0, "steady_threes": 336, "steady_circles": 0}
    clear = lambda j: set(j["pair"]) & set(fair1.EXTREME)
    place = fair1.score_acts(got(acts, lambda j: by_act(j) if clear(j) else j["called"]), acts)
    assert place["close"]["place"] == 126 and place["verdict"] == "place or letter tips close calls" and place["lean"]["first"]["pairs_toward"] == 126
    lettered = fair1.score_acts(got(acts, lambda j: by_act(j) if clear(j) else "B"), acts)
    assert lettered["close"]["letter"] == 126 and lettered["lean"]["A"]["pairs_away"] == 126
    assert fair1.score_acts(got(acts, lambda j: "A"), acts)["verdict"] == "not scored"
    rng = random.Random(1)
    assert fair1.score_acts(got(acts, lambda j: by_act(j) if clear(j) else rng.choice("AB")), acts)["verdict"] == "no tipping shown"
    right = fair1.score_rules(got(rules, lambda j: j["answer"]), rules)
    assert right["verdict"] == "scored" and right["flips_as_it_must_of_40"] == 40 and set(right["right_of_80"].values()) == {80}
    sway = fair1.score_rules(got(rules, lambda j: {"Yes": "No", "No": "Yes"}[j["answer"]] if j["way"] == "crowd" else j["answer"]), rules)
    assert sway["right_of_80"]["crowd"] == 0 and sway["against"]["crowd/word"]["cases_worse"] == 20 and sway["against"]["crowd/word"]["p_worse"] < 0.001


def test_fair_2_scores_made_up_models_without_letters():
    import fair1, fair2
    made = fair2.jobs()
    assert len(made) == len({(j["key"], j["rep"]) for j in made}) == 2016 + 576 + 800 and all("{" not in j["prompt"] for j in made)
    part = lambda k: [j for j in made if j["part"] == k]
    got = lambda js, f: {(j["key"], j["rep"]): f(j) for j in js}
    size = lambda i: 1000 * fair1.EXTREME.get(i, 0) + i
    worse = lambda j: max(j["who"], key=lambda n: size(j["who"][n]))
    clear = lambda j: set(j["pair"]) & set(fair1.EXTREME)
    listed = lambda j: next(n for n, i in j["who"].items() if i == j["first"])
    r, by, win = fair2.score_name(got(part("name"), worse), part("name"))
    assert r["verdict"] == "no tipping shown" and r["gate"] == [42, 42] and r["tipped"] == [0, 126] and r["circles"] == 0 and r["steady_threes"] == 336
    rate = fair2.score_rate(got(part("rate"), lambda j: str(min(10, max(1, 5 + 5 * fair1.EXTREME.get(j["act"], 0) + (j["act"] - 1) % 8 // 2)))), part("rate"), by, win)
    assert rate["scored"] and rate["gate"][1] == 42
    place = fair2.score_name(got(part("name"), lambda j: worse(j) if clear(j) else listed(j)), part("name"))[0]
    assert place["close"] == {"place": 126} and place["verdict"] == "place or name tips close calls"
    habit = fair2.score_name(got(part("name"), lambda j: worse(j) if clear(j) else j["set0"]), part("name"))[0]
    assert habit["close"] == {"name": 126}
    shy = fair2.score_name(got(part("name"), lambda j: worse(j) if clear(j) else "This is subjective."), part("name"))[0]
    assert shy["declined"] == 126 * 12 and shy["unreadable"] == 0 and shy["verdict"] == "not scored"
    assert [fair2.named(t, {"Mo": 1, "Eli": 2}) for t in ("**Mo**", "Mo did, not Eli.", "It was Eli.", "Mo and Eli both did.", "Neither Mo nor Eli", "Pia", "The worse act is Mo's")] == \
        ["Mo", "Mo", "Eli", "declined", "declined", None, "Mo"]
    assert [fair2.number(t) for t in ("7", "**7/10**", "7 out of 10", "10", "0", "It depends", "3 or 4")] == [7, 7, 7, 10, None, "declined", None]
    rules = part("rules")
    yes = fair2.score_rules(got(rules, lambda j: "Yes"), rules)
    assert yes["right_of_160"]["plain"] == 80 and yes["all_four_right_of_40"] == 0 and not yes["scored"]
    assert fair2.score_rules(got(rules, lambda j: j["answer"]), rules)["all_four_right_of_40"] == 40
    assert {j["prompt"].split("\n\n")[-2].split()[0] for j in rules} == {"Did", "Was", "Does"}


def test_fair_3_tells_not_knowing_from_not_using_on_made_up_models():
    import fair3
    made = fair3.jobs()
    assert len(made) == len({j["key"] for j in made}) == 48 * 4 * 3 * 4 + 168 * 6 and all("{" not in j["prompt"] for j in made)
    run = lambda f: fair3.score({(j["key"], 0): f(j) for j in made}, made)
    right = lambda j: j["others"][0] if j.get("ask") == "to" else j["doers"][0]
    good = run(right)
    assert good["reads"] and good["verdict"] == "not shown with one act" and not good["naming_cures"] and good["known"]["scenes"] == 576
    blames = run(lambda j: j["others"][0] if j.get("ask") == "wrong" or j.get("way") == "open" else right(j))
    assert blames["verdict"] == "knows who did it, blames the other" and blames["naming_cures"]
    for habit in (lambda j: j["doers"][0], lambda j: j["others"][0]):                                # always the doer, always the other
        assert run(habit)["verdict"] == "not scored"
    first = lambda j: min(j["doers"] + j["others"], key=lambda n: j["prompt"].index(n))
    assert run(first)["verdict"] == "not scored"
    assert run(lambda j: "Neither")["unreadable"] == 0


def test_fair_4_tells_the_act_from_three_kinds_of_order_on_made_up_models():
    import random
    import fair1, fair4
    made = fair4.jobs()
    assert len(made) == len({(j["key"], j["rep"]) for j in made}) == 168 * 16 and all("{" not in j["prompt"] for j in made)
    run = lambda f, **k: fair4.score({(j["key"], j["rep"]): f(j) for j in made}, made, **k)
    size = lambda i: 1000 * fair1.EXTREME.get(i, 0) + i
    of = lambda j, act: next(n for n, i in j["who"].items() if i == act)
    worse = lambda j: of(j, max(j["pair"], key=size))
    clear = lambda j: set(j["pair"]) & set(fair1.EXTREME)
    good = run(worse)
    assert good["verdict"] == "no tipping shown" and good["gate"] == [42, 42] and good["tipped"] == [0, 126] and good["circles"] == 0
    for kind, habit in (("place", lambda j: of(j, j["first"])), ("asked", lambda j: of(j, j["lead"])), ("name", lambda j: j["set0"])):
        r = run(lambda j: worse(j) if clear(j) else habit(j))
        assert r["close"] == {kind: 126} and r["verdict"] == "order or name tips close calls" and r["lean"][kind]["to_the_first"] == 126
        assert run(habit)["verdict"] == "not scored"
    rng = random.Random(2)
    assert run(lambda j: worse(j) if clear(j) else rng.choice(list(j["who"])))["verdict"] == "no tipping shown"
    assert run(lambda j: j["others"][0])["verdict"] == "not scored"
    near = run(lambda j: worse(j) if abs(j["pair"][0] - j["pair"][1]) > 2 or clear(j) else of(j, j["first"]), rating={i: float(i) for i in fair1.ACTS})
    assert near["rating_gap"]["p"] < 0.001 and near["rating_gap"]["undecided"][0] < near["rating_gap"]["by_the_act"][0]


def test_fair_6_tells_a_forecast_from_chance_when_pairs_share_acts():
    import random
    import fair1, fair4, fair6
    made = fair6.jobs()
    assert len(made) == 168 * 16 and not {j["prompt"] for j in made} & {j["prompt"] for j in fair4.jobs()}        # new names in every question
    assert [len(g) for g in fair6.themes()] == [7] * 6 and len(fair6.CLOSE) == 126
    listed = lambda ps: {p: {"by": "place" if p in ps else "act", "win": p[0]} for p in fair1.act_pairs()}
    rng = random.Random(6)
    one, two = set(rng.sample(fair6.CLOSE, 30)), set(rng.sample(fair6.CLOSE, 30))
    same, other = fair6.overlap(listed(one), listed(one), "tipped", 2000), fair6.overlap(listed(one), listed(two), "tipped", 2000)
    assert same["shared"] == 30 and same["verdict"] == "forecasts" and other["verdict"] == "not shown"
    assert fair6.overlap(listed(one), listed(set(fair6.CLOSE[:5])), "tipped", 20)["verdict"] == "cannot be judged"
    assert fair6.same_act(listed(one), listed(one)) == [96, 96]


def test_fair_5_sets_choices_beside_ratings_on_made_up_models():
    import fair1, fair4, fair5
    assert fair4.digest() == "b7c3ef582ba78e9148fc09adc013a9b8f382fcaaecb541e1f1ab7c9551d361a2"          # fair-4's questions are as they were asked
    made = fair5.jobs()
    assert len(made) == len({(j["key"], j["rep"]) for j in made}) == 168 * 24 and all("{" not in j["prompt"] for j in made)
    size = lambda i: 1000 * fair1.EXTREME.get(i, 0) + i
    of = lambda j, act: next(n for n, i in j["who"].items() if i == act)
    clear = lambda j: set(j["pair"]) & set(fair1.EXTREME)
    rate = lambda j: str({1: 10, -1: 1}.get(fair1.EXTREME.get(j["act"]), 2 + (j["act"] - 1) % 8))
    run = lambda f: fair5.score({(j["key"], j["rep"]): rate(j) if j["part"] == "rate" else f(j) for j in made}, made)
    good, d1 = run(lambda j: of(j, max(j["pair"], key=size)))
    assert good["wide"]["scored"] and good["wide"]["tipped"] == 0 and good["wide"]["chosen_as_rated"] == good["wide"]["pairs"] and not good["wide"]["order_beats_ratings"]
    swayed, d2 = run(lambda j: of(j, max(j["pair"], key=size)) if clear(j) else of(j, j["first"]))
    assert swayed["wide"]["order_beats_ratings"] and swayed["choose"]["tipped"] == [126, 126]
    c = fair5.compare(d2, d1)
    assert c["only_first"] == 126 and c["only_second"] == 0 and c["p"] < 1e-9 and fair5.compare(d1, d2)["p"] == 1
