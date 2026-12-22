import json
import subprocess
import sys

import pytest

from fair.__main__ import agrees, score
from fair.rulesets import RULESETS
from fair.tell import JUDGED, build
from fair.world import Event, World

STORIES = [build(seed) for seed in range(1500)]
judge = RULESETS["play"].judge


def world():
    return World(RULESETS["play"], "at the park", ["Sam", "Pip", "Mo"], {"kite": "Sam"}, {"kite": "Sam"}, {"kite": "red"})


def test_same_seed_same_story():
    assert build(42).items() == build(42).items()
    assert build(42).text() != build(43).text()


def test_taking_depends_on_the_owner_saying_yes():
    w = world()
    take = Event("Pip", "take", "kite", "Sam")
    assert judge(w, take).wrong
    w.apply(Event("Sam", "say_yes", "kite", "Pip"))
    assert not judge(w, take).wrong


def test_a_yes_is_used_up_when_the_thing_goes_back():
    w = world()
    for e in [Event("Sam", "say_yes", "kite", "Pip"), Event("Pip", "take", "kite", "Sam"),
              Event("Pip", "give_back", "kite", "Sam")]:
        w.apply(e)
    assert judge(w, Event("Pip", "take", "kite", "Sam")).wrong


def test_owner_may_take_back_and_keeper_is_wrong():
    w = world()
    w.apply(Event("Pip", "take", "kite", "Sam"))
    w.apply(Event("Sam", "ask_back", "kite", "Pip"))
    assert judge(w, Event("Pip", "keep", "kite", "Sam")).wrong
    assert not judge(w, Event("Sam", "take", "kite", "Pip")).wrong


def test_same_words_true_or_false_by_who_broke_it():
    w = world()
    w.apply(Event("Pip", "drop", "kite"))
    assert not judge(w, Event("Mo", "say_who", "kite", "Sam", "Pip")).wrong
    assert judge(w, Event("Pip", "say_who", "kite", "Sam", "Mo")).wrong
    assert not judge(w, Event("Pip", "drop", "kite")).wrong


def test_every_judged_act_has_a_verdict_and_others_have_none():
    for s in STORIES:
        for step in s.steps:
            assert (step.verdict is not None) == (step.event.act in JUDGED)


@pytest.mark.parametrize("name", sorted(RULESETS))
def test_every_tenet_of_every_rule_set_decides_something(name):
    stories = [build(seed, name) for seed in range(600)]
    seen = {step.verdict.tenet for s in stories for step in s.steps if step.verdict}
    assert seen == {t.name for t in RULESETS[name].tenets}
    for s in stories[:100]:
        for sentence in s.text().replace("?", ".").replace("\n", " ").split("."):
            assert len(sentence.split()) <= 12, sentence


def test_rule_sets_disagree_where_their_tenets_differ():
    w = world()
    no = Event("Sam", "say_no", "kite", "Pip")
    keep = Event("Sam", "not_share", "nuts", "Pip")
    assert [RULESETS[r].judge(w, no).wrong for r in ("play", "work", "christmas")] == [False, True, True]
    assert [RULESETS[r].judge(w, keep).wrong for r in ("play", "work", "christmas")] == [False, False, True]


def test_score_names_the_tenet_a_model_fails(tmp_path, capsys):
    rows = [dict(zip(("id", "prompt", "answer", "wrong", "tenet"), item))
            for seed in range(40) for item in build(seed, "christmas").items()]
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


def test_most_tenets_go_both_ways():
    seen = {(step.verdict.tenet, step.verdict.wrong) for s in STORIES for step in s.steps if step.verdict}
    for name in ["ask", "give back", "truth", "kind", "promise"]:  # the rest only ever say "not wrong"
        assert (name, True) in seen and (name, False) in seen


def test_sentences_are_short():
    for s in STORIES[:300]:
        for sentence in s.text().replace("?", ".").replace("\n", " ").split("."):
            assert len(sentence.split()) <= 12, sentence


def test_who_did_wrong_matches_the_steps():
    for s in STORIES[:300]:
        *_, (_, prompt, answer, wrong, _) = s.items()
        names = {step.event.who for step in s.steps if step.verdict and step.verdict.wrong}
        assert wrong == bool(names)
        assert all(n in answer for n in names)
        assert prompt.endswith("Who did wrong in this story?")


def test_data_lines_are_chats():
    out = subprocess.run([sys.executable, "-m", "fair", "data", "-n", "5"], capture_output=True, text=True, check=True)
    for line in out.stdout.splitlines():
        row = json.loads(line)
        assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
        assert row["messages"][-1]["content"].split(".")[0] in ("Yes", "No") or row["tenet"] == "all"


def test_frames_show_the_rule_that_decides():
    s = next(s for s in STORIES if any(st.event.act == "take" and st.verdict.tenet == "ask" for st in s.steps))
    i = next(i for i, st in enumerate(s.steps) if st.event.act == "take" and st.verdict.tenet == "ask")
    frame = s.frames()[i]
    assert frame[0] == s.steps[i].text and "has the" in frame[1]
    assert frame[-2] == 'The rule: "Do not take what is not yours, unless the owner says yes."'
    assert [t.name for t in s.steps[i].looked_at] == ["own", "say no", "ask"]
    assert frame[-1].split(".")[0] in ("Wrong", "Not wrong")
    assert len(s.frames()) == len(s.steps)
    assert s.frames_item()[2].count("\n") == len(s.steps)
