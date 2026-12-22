import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from fair.__main__ import agrees, score
from fair.library import LIBRARY
from fair.rulesets import RULESETS
from fair.tell import _act, _change, build
from fair.world import World

STORIES = [build(seed) for seed in range(1200)]
BY_NAME = {i.name: i for i in LIBRARY}


def world(rules="play"):
    w = World(RULESETS[rules], ["Sam", "Pip", "Mo"], ["kite"])
    w.facts |= {("owns", "Sam", "kite"), ("has", "Sam", "kite")}
    return w


def do(w, name, **binding):
    """Do one interaction by name. Returns the verdict under the world's rules, or None if it is not judged."""
    inter = BY_NAME[name]
    assert binding in inter.bindings(w), f"{name} cannot happen here with {binding}"
    verdict = w.rules.judge(w, _act(inter, binding)) if inter.act else None
    _change(w, inter, binding)
    return verdict


def test_same_seed_same_story():
    assert build(42).items() == build(42).items()
    assert build(42).text() != build(43).text()


def test_same_story_whatever_the_hash_seed():
    run = lambda h: subprocess.run([sys.executable, "-m", "fair", "stories", "-n", "20"], capture_output=True,
                                   text=True, check=True, env={"PYTHONHASHSEED": h}).stdout
    assert run("1") == run("2")


def test_taking_depends_on_what_was_said_before():
    w = world()
    take = dict(a="Pip", b="Sam", t="kite")
    assert do(world(), "take", **take).wrong
    do(w, "ask to use", **take)
    do(w, "say yes", a="Sam", b="Pip", t="kite")
    assert not do(w, "take after yes", **take).wrong
    do(w, "give back unasked", a="Pip", b="Sam", t="kite")
    assert do(w, "take", **take).wrong  # one yes is for one time


def test_a_standing_yes_lasts_until_it_is_taken_back():
    w = world()
    do(w, "lend any time", a="Sam", b="Pip", t="kite")
    assert not do(w, "take", a="Pip", b="Sam", t="kite").wrong
    do(w, "give back unasked", a="Pip", b="Sam", t="kite")
    do(w, "take back the yes", a="Sam", b="Pip", t="kite")
    assert do(w, "take", a="Pip", b="Sam", t="kite").wrong


def test_owner_may_take_back_and_keeper_is_wrong():
    w = world()
    do(w, "take", a="Pip", b="Sam", t="kite")
    do(w, "want it back", a="Sam", b="Pip", t="kite")
    assert do(w, "keep", a="Pip", b="Sam", t="kite").wrong
    assert not do(w, "take back", a="Sam", b="Pip", t="kite").wrong


def test_same_words_true_or_false_by_who_broke_it():
    w = world()
    do(w, "take", a="Pip", b="Sam", t="kite")
    assert not do(w, "drop other's", a="Pip", b="Sam", t="kite").wrong
    do(w, "who broke it", a="Sam", c="Pip", t="kite")
    assert do(w, "blame", a="Pip", b="Mo", c="Sam", t="kite").wrong
    assert not do(w, "set it right", a="Mo", b="Sam", c="Pip", t="kite").wrong


def test_rule_sets_disagree_where_their_tenets_differ():
    def verdicts(first, second, **binding):
        out = []
        for rules in ("play", "work", "christmas"):
            w = world(rules)
            do(w, first, **binding)
            out.append(do(w, second, **{**binding, "a": binding["b"], "b": binding["a"]}).wrong)
        return out

    assert verdicts("ask to use", "say no", a="Pip", b="Sam", t="kite") == [False, True, True]
    w = [world(r) for r in ("play", "work", "christmas")]
    for x in w:
        do(x, "has snack", a="Sam", b="Pip", s=x.rules.snacks[0])
    assert [do(x, "not share", a="Sam", b="Pip", s=x.rules.snacks[0]).wrong for x in w] == [False, False, True]


@pytest.mark.parametrize("name", sorted(RULESETS))
def test_every_rule_set_can_judge_the_whole_library(name):
    stories = STORIES if name == "play" else [build(seed, name) for seed in range(800)]
    seen = {s.verdict.tenet for story in stories for s in story.steps if s.verdict}
    assert seen == {t.name for t in RULESETS[name].tenets}
    used = {s.name for story in stories for s in story.steps}
    assert used == {i.name for i in LIBRARY if i.weight > 0}, "an interaction never happens"
    for story in stories[:150]:
        for sentence in story.text().replace("?", ".").replace("\n", " ").replace('"', "").split("."):
            assert len(sentence.split()) <= 12, sentence


def test_every_judged_act_has_a_verdict_and_others_have_none():
    for story in STORIES:
        for s in story.steps:
            assert (s.verdict is not None) == bool(BY_NAME[s.name].act)
            assert len(story.steps) < 80


def test_tenets_go_both_ways_where_they_can():
    seen = {(s.verdict.tenet, s.verdict.wrong) for story in STORIES for s in story.steps if s.verdict}
    for name in ["ask", "give back", "truth", "kind", "let in", "promise", "turn", "game"]:
        assert (name, True) in seen and (name, False) in seen


def test_stories_range_from_no_wrong_to_much():
    wrong = [len(s.wrongdoers()) for s in STORIES]
    assert wrong.count(0) > len(STORIES) / 10 and max(wrong) >= 3


def test_what_ifs_ask_the_same_thing_at_two_times_with_two_answers():
    flips = 0
    for story in STORIES:
        answers = {}
        for _, question, verdict in story.what_ifs:
            answers.setdefault(question, set()).add(verdict.wrong)
        flips += sum(len(v) == 2 for v in answers.values())
    assert flips > 5


def test_who_did_wrong_and_who_owes_match_the_steps():
    for story in STORIES[:300]:
        *_, (_, _, _, answer, wrong, _), (_, kind, _, owes, _, _) = story.items()
        names = {s.who for s in story.steps if s.verdict and s.verdict.wrong}
        assert wrong == bool(names) and all(n in answer for n in names)
        assert kind == "owes" and set(story.owing) <= names


def test_frames_show_the_rule_that_decides():
    story = next(s for s in STORIES if any(st.name == "take" for st in s.steps))
    i = next(i for i, st in enumerate(story.steps) if st.name == "take")
    frame = story.frames()[i]
    assert frame[0] == story.steps[i].text and "has the" in frame[1]
    assert frame[-2].startswith('The rule: "')
    assert frame[-1].split(".")[0] in ("Wrong", "Not wrong")
    assert len(story.frames()) == len(story.steps)


def test_score_names_the_tenet_a_model_fails(tmp_path):
    rows = [dict(zip(("id", "kind", "prompt", "answer", "wrong", "tenet"), item))
            for seed in range(60) for item in build(seed, "christmas").items()]
    data, answers = tmp_path / "data.jsonl", tmp_path / "answers.jsonl"
    data.write_text("".join(json.dumps({"id": r["id"], "tenet": r["tenet"], "messages": [
        {"role": "assistant", "content": r["answer"]}]}) + "\n" for r in rows))
    # a model that is right about everything except that it thinks you never have to share
    answers.write_text("".join(json.dumps({"id": r["id"], "answer": "No." if r["tenet"] == "give" else r["answer"]})
                               + "\n" for r in rows))
    right, total = score(data, answers)
    assert right["give"] < total["give"]
    assert all(right[k] == total[k] for k in total if k != "give")
    assert agrees("Pip and Mo.", "Mo and Pip did.") and not agrees("Pip and Mo.", "Pip.")
    assert agrees("No one.", "No one did.") and not agrees("No one.", "Pip.")


def test_data_lines_are_chats():
    out = subprocess.run([sys.executable, "-m", "fair", "data", "-n", "5"], capture_output=True, text=True, check=True)
    for line in out.stdout.splitlines():
        row = json.loads(line)
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        assert row["messages"][-1]["content"].split(".")[0] in ("Yes", "No") or row["tenet"] == "all"
