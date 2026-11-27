"""Check 7: validate the validator on transcripts whose correctness is known.

- Clean template dialogues (optionally with scripted asides inserted) must all pass.
- Each mutation plants one known error in a template dialogue; the validator must reject every mutated dialogue.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable

from cogtasks.core.directions import Direction
from cogtasks.core.generation import MapConfig
from cogtasks.core.ir import Passage
from cogtasks.dataset import Skeleton, build_skeletons, renderer_rng
from cogtasks.render.conversational import ConversationalRenderer, Perspective, TemplateTurn
from cogtasks.tasks import RouteConfig, ShortestRouteTask
from cogtasks.validation.checks import AsideCondition, DialogueValidator

TEMPLATE_RENDERER = ConversationalRenderer(perspective=Perspective.OBSERVER)

# Asides with no room, direction, spatial, route or number words.
CLEAN_ASIDES = (
    "Hold on, let me write this down.",
    "This place is lovely.",
    "Sorry, my phone was ringing.",
    "Okay, I am listening.",
    "I like the wallpaper.",
)

Turns = list[tuple[str, str]]
Mutation = Callable[[Turns, list[TemplateTurn], Skeleton, random.Random], "Turns | None"]


def template_dialogue(skeleton: Skeleton) -> tuple[list[TemplateTurn], Turns]:
    """The template turns the LLM pipeline rewrites (same rng as the conversational variant)."""
    template = TEMPLATE_RENDERER.template_turns(skeleton.instance.facts, renderer_rng(skeleton, TEMPLATE_RENDERER))
    return template, [(t.speaker, t.text) for t in template]


def insert_asides(turns: Turns, k: int, rng: random.Random) -> Turns:
    turns = list(turns)
    guide_turns = [i for i, (speaker, _) in enumerate(turns) if speaker == "guide"]
    for _ in range(k):
        i = rng.choice(guide_turns)
        turns[i] = (turns[i][0], f"{turns[i][1]} {rng.choice(CLEAN_ASIDES)}")
    return turns


# --- mutations: each returns a dialogue with exactly one planted error, or None if not applicable -------------

def _passage_turns(template: list[TemplateTurn]) -> list[int]:
    return [i for i, t in enumerate(template) if any(isinstance(f, Passage) for f in t.facts)]


def _replace(turns: Turns, i: int, text: str) -> Turns:
    return [(s, text if j == i else t) for j, (s, t) in enumerate(turns)]


def drop_passage(turns, template, skeleton, rng):
    i = rng.choice(_passage_turns(template))
    facts = [f for f in template[i].facts if isinstance(f, Passage)]
    if len(facts) == 1:
        return _replace(turns, i, "Let me think.")
    kept = facts[:]
    kept.pop(rng.randrange(len(kept)))
    return _replace(turns, i, TEMPLATE_RENDERER._say_passage(kept, rng))


def flip_direction(turns, template, skeleton, rng):
    i = rng.choice(_passage_turns(template))
    text = turns[i][1]
    m = re.search(r"\b(north|south|east|west)\b", text)
    return _replace(turns, i, text[:m.start()] + Direction(m.group(1)).opposite.value + text[m.end():])


def wrong_target(turns, template, skeleton, rng):
    i = rng.choice(_passage_turns(template))
    passage = next(f for f in template[i].facts if isinstance(f, Passage))
    others = [r for r in skeleton.instance.world.room_names if r not in (passage.source, passage.target)]
    text = turns[i][1].replace(f"the {passage.target}", f"the {rng.choice(others)}", 1)
    return _replace(turns, i, text)


def add_passage(turns, template, skeleton, rng):
    i = rng.choice(_passage_turns(template))
    source = next(f for f in template[i].facts if isinstance(f, Passage)).source
    world = skeleton.instance.world
    free = [d for d in Direction if d not in world.exits(source)]
    if not free:
        return None
    target = rng.choice([r for r in world.room_names if r != source])
    return _replace(turns, i, f"{turns[i][1]} Also, {rng.choice(free).value} leads to the {target}.")


def misspell_room(turns, template, skeleton, rng):
    i = rng.choice(_passage_turns(template))
    target = next(f for f in template[i].facts if isinstance(f, Passage)).target
    return _replace(turns, i, turns[i][1].replace(target, target.lower(), 1))


def forbidden_direction(turns, template, skeleton, rng):
    i = rng.choice(_passage_turns(template))
    text = turns[i][1]
    m = re.search(r"\b(north|south|east|west)\b", text)
    return _replace(turns, i, text[:m.start()] + m.group(1) + "ward" + text[m.end():])


def negate_passage(turns, template, skeleton, rng):
    i = rng.choice(_passage_turns(template))
    text = turns[i][1]
    for phrase, negated in (("takes you to", "never takes you to"), ("leads to", "does not lead to"),
                            ("there is a passage", "there is no passage")):
        if phrase in text:
            return _replace(turns, i, text.replace(phrase, negated, 1))
    return None


def reversed_relation(turns, template, skeleton, rng):
    """'the <source> is <d> of the <target>' reads as (source, d, target) but means the opposite passage."""
    i = rng.choice(_passage_turns(template))
    passage = next(f for f in template[i].facts if isinstance(f, Passage))
    if len([f for f in template[i].facts if isinstance(f, Passage)]) > 1:
        return None
    text = (f"From the {passage.source}: the {passage.target} lies {passage.direction.value}, "
            f"so the {passage.source} is {passage.direction.opposite.value} of the {passage.target}.")
    return _replace(turns, i, text)


def _navigator_append(sentence: str):
    def mutate(turns, template, skeleton, rng):
        navigator = [i for i, (s, _) in enumerate(turns) if s == "navigator"]
        if not navigator:
            return None
        i = rng.choice(navigator)
        room = rng.choice(skeleton.instance.world.room_names)
        return _replace(turns, i, f"{turns[i][1]} {sentence.format(room=room)}")
    return mutate


def _guide_aside(sentence: str):
    def mutate(turns, template, skeleton, rng):
        i = rng.choice(_passage_turns(template))
        return _replace(turns, i, f"{turns[i][1]} {sentence}")
    return mutate


MUTATIONS: dict[str, Mutation] = {
    "drop_passage": drop_passage,
    "flip_direction": flip_direction,
    "wrong_target": wrong_target,
    "add_passage": add_passage,
    "misspell_room": misspell_room,
    "forbidden_direction": forbidden_direction,
    "negate_passage": negate_passage,
    "reversed_relation": reversed_relation,
    "navigator_names_room": _navigator_append("I like the {room}."),
    "leak_in_aside": _guide_aside("Do not worry, nothing here is far."),
    "count_in_aside": _guide_aside("It is just two doors down."),
    "spatial_in_aside": _guide_aside("The garden is behind the house."),
    "unnamed_room_in_aside": _guide_aside("The next room is cozy."),
}


@dataclass
class SelftestResult:
    clean_total: int
    clean_passed: int
    detection: dict[str, tuple[int, int]]  # mutation -> (rejected, applied)
    failures: list[str]  # descriptions of clean rejections and undetected mutations

    @property
    def ok(self) -> bool:
        return self.clean_passed == self.clean_total and all(r == a for r, a in self.detection.values())

    def table(self) -> str:
        lines = [f"clean dialogues passing: {self.clean_passed}/{self.clean_total}", "",
                 f"{'mutation':<24}{'rejected':>10}{'applied':>10}{'rate':>8}"]
        for name, (rejected, applied) in self.detection.items():
            rate = f"{rejected / applied:.0%}" if applied else "n/a"
            lines.append(f"{name:<24}{rejected:>10}{applied:>10}{rate:>8}")
        return "\n".join(lines)


def run_selftest(n: int = 50, seed: int = 42, map_config: MapConfig | None = None, asides: int = 2) -> SelftestResult:
    task = ShortestRouteTask(RouteConfig(min_length=2))
    rng = random.Random(seed)
    clean_total = clean_passed = 0
    detection = {name: [0, 0] for name in MUTATIONS}
    failures: list[str] = []

    for skeleton in build_skeletons(task, map_config or MapConfig(n_extra_passages=1), n, seed):
        template, turns = template_dialogue(skeleton)
        cases = [(turns, AsideCondition()),
                 (insert_asides(turns, asides, rng), AsideCondition(f"asides-{asides}", asides, asides))]
        for dialogue, condition in cases:
            validator = DialogueValidator(skeleton.instance, template, condition)
            clean_total += 1
            report = validator.check_dialogue(dialogue)
            if report.accepted:
                clean_passed += 1
            else:
                failures.append(f"clean {skeleton.skeleton_id} ({condition.name}): {report.violations[0]}")
            for name, mutate in MUTATIONS.items():
                mutated = mutate(dialogue, template, skeleton, rng)
                if mutated is None or mutated == dialogue:
                    continue
                detection[name][1] += 1
                if validator.check_dialogue(mutated).accepted:
                    failures.append(f"undetected {name} in {skeleton.skeleton_id}: {mutated}")
                else:
                    detection[name][0] += 1

    return SelftestResult(clean_total, clean_passed, {k: tuple(v) for k, v in detection.items()}, failures)
