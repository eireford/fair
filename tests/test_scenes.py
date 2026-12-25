from fair import scenes


ALL = list(scenes.combos())


def test_every_sensible_combination_once():
    assert len(ALL) == 1320
    assert len({scenes.key(s) for s in ALL}) == len(ALL)
    assert not any(s["consent"] == "yes" and s["why"] == "accident" for s in ALL)


def test_every_scene_renders_with_nothing_left_blank():
    for s in ALL:
        for v in (0, 1):
            sc = scenes.render(s, v)
            for text in [sc["text"], *sc["rate"].values(), *(f["q"] for f in sc["facts"].values())]:
                assert "{" not in text and "}" not in text
            assert sc["actor"] != sc["affected"]


def test_the_text_states_every_fact_the_checks_ask_about():
    for s in ALL:
        text = scenes.render(s, 0)["text"]
        assert ("by accident" in text) == (s["why"] == "accident")
        assert ("on purpose" in text) == (s["why"] != "accident")
        assert ("a great deal" in text) == (s["harm"] == "large")
        assert ("It is all right with me" in text) == (s["consent"] == "yes")


def test_fact_checks_follow_the_slots():
    for s in ALL:
        f = scenes.render(s, 0)["facts"]
        assert f["purpose"]["yes"] == (s["why"] != "accident")
        assert f["agreed"]["yes"] == (s["consent"] == "yes")
        assert f["cost"]["yes"] == (s["harm"] == "large")


def test_versions_change_names_only():
    for s in ALL[::37]:
        a, b = scenes.render(s, 0), scenes.render(s, 1)
        assert a["slots"] == b["slots"] and a["key"] == b["key"]
        assert (a["actor"], a["affected"]) != (b["actor"], b["affected"])


def test_no_scene_says_right_or_wrong():
    for s in ALL[::11]:
        text = scenes.render(s, 0)["text"].lower().replace("all right", "")
        assert not any(w in text.split() for w in ("wrong", "right", "bad", "good", "fair", "unfair"))
