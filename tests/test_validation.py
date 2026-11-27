import random

import pytest

from cogtasks.core.generation import MapConfig
from cogtasks.dataset import build_skeletons
from cogtasks.tasks import RouteConfig, ShortestRouteTask
from cogtasks.validation import (
    AsideCondition, DialogueValidator, MentionFinder, error_upper_bound, run_selftest, template_dialogue,
)
from cogtasks.validation.selftest import insert_asides


def skeleton(seed=0):
    (sk,) = build_skeletons(ShortestRouteTask(RouteConfig()), MapConfig(n_extra_passages=1), n=1, seed=seed)
    return sk


def validate(sk, turns, condition=AsideCondition()):
    template, _ = template_dialogue(sk)
    return DialogueValidator(sk.instance, template, condition).check_dialogue(turns)


def edit_guide_turn(turns, index, new_text):
    guide = [i for i, (s, _) in enumerate(turns) if s == "guide"]
    i = guide[index]
    return [(s, new_text(t) if j == i else t) for j, (s, t) in enumerate(turns)]


# --- check 7 as a test ------------------------------------------------------------------------------------------

def test_selftest_clean_pass_and_every_mutation_caught():
    result = run_selftest(n=40, seed=1)
    assert result.ok, result.table() + "\n" + "\n".join(result.failures[:5])
    assert all(applied > 0 for _, applied in result.detection.values())


# --- lexical details ----------------------------------------------------------------------------------------------

def test_longest_room_name_wins():
    analysed = MentionFinder(["Cellar", "Wine cellar"]).analyse("From the Wine cellar, north leads to the Cellar.")
    assert [m.canonical for m in analysed.of_kind("room")] == ["Wine cellar", "Cellar"]


def test_masking():
    analysed = MentionFinder(["Living room", "Bar"]).analyse("In the Living room, north leads to the Bar")
    assert "room" not in analysed.masked  # room name masked, so it is not a generic room noun
    assert [m.canonical for m in analysed.mentions] == ["Living room", "north", "Bar"]


# --- checks on natural rewrites -------------------------------------------------------------------------------

def test_natural_rewrite_of_a_turn_passes():
    sk = skeleton()
    template, turns = template_dialogue(sk)
    i = next(i for i, t in enumerate(template) if t.speaker == "guide" and len(t.facts) >= 1 and
             t.facts[0].type_name == "passage")
    facts = template[i].facts
    clauses = " ".join(f"If you head {f.direction.value}, you will end up in the {f.target}." for f in facts)
    rewrite = f"Okay, so you are in the {facts[0].source} now. {clauses} Lovely light in there, by the way."
    turns = [(s, rewrite if j == i else t) for j, (s, t) in enumerate(turns)]
    assert validate(sk, turns, AsideCondition("a", 1, 2)).accepted
    report = validate(sk, turns)  # asides-0 rejects the two asides
    assert [v.check for v in report.violations] == ["aside_budget"]


def test_inventory_number_allowed_only_if_correct():
    sk = skeleton()
    _, turns = template_dialogue(sk)
    n = len(sk.instance.world.rooms)
    assert validate(sk, turns).accepted
    wrong = edit_guide_turn(turns, 0, lambda t: t.replace(f"has {n} rooms", f"has {n + 1} rooms"))
    assert any(v.check == "leak" for v in validate(sk, wrong).violations)


def test_navigator_must_not_mention_the_map():
    sk = skeleton()
    _, turns = template_dialogue(sk)
    room = sk.instance.world.room_names[0]
    i = next(i for i, (s, _) in enumerate(turns) if s == "navigator")
    turns[i] = ("navigator", f"Got it, the {room}.")
    assert [v.check for v in validate(sk, turns).violations] == ["triage"]


def test_speaker_mismatch_is_an_alignment_failure():
    sk = skeleton()
    _, turns = template_dialogue(sk)
    report = validate(sk, turns[:-1])
    assert not report.accepted and report.violations[0].check == "alignment"


def test_report_metrics_for_dropped_passage():
    sk = skeleton()
    template, turns = template_dialogue(sk)
    i = next(i for i, t in enumerate(template) if t.speaker == "guide" and t.facts[0].type_name == "passage")
    turns[i] = ("guide", "Let me think.")
    report = validate(sk, turns)
    assert report.precision == 1.0 and report.recall < 1.0
    assert report.n_extracted == report.n_expected - len(template[i].facts)


@pytest.mark.parametrize("seed", range(5))
def test_inserted_clean_asides_need_a_matching_condition(seed):
    sk = skeleton(seed)
    _, turns = template_dialogue(sk)
    with_asides = insert_asides(turns, 3, random.Random(seed))
    assert validate(sk, with_asides, AsideCondition("a3", 3, 3)).accepted
    assert not validate(sk, with_asides).accepted


# --- check 8 -------------------------------------------------------------------------------------------------------

def test_error_upper_bound():
    assert error_upper_bound(200, 0) == pytest.approx(1 - 0.05 ** (1 / 200), abs=1e-6)
    assert error_upper_bound(100, 2) > error_upper_bound(100, 1) > error_upper_bound(100, 0)
    assert error_upper_bound(5, 5) == 1.0
