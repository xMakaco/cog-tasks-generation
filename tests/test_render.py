"""Renderings must carry exactly the facts of the instance: parse each one back and compare."""

import json
import random
import re

import pytest

from cogtasks.core.directions import Direction
from cogtasks.core.generation import MapConfig, generate_map
from cogtasks.core.ir import Passage, RoomInventory
from cogtasks.render import ConversationalRenderer, Perspective, EnvironmentalRenderer
from cogtasks.render import conversational as conv
from cogtasks.render.shared import task_block
from cogtasks.tasks import RouteConfig, ShortestRouteTask

RENDERERS = [
    EnvironmentalRenderer(),
    EnvironmentalRenderer(indent=None),
    ConversationalRenderer(perspective=Perspective.OBSERVER),
    ConversationalRenderer(perspective=Perspective.PARTICIPANT),
    ConversationalRenderer(perspective=Perspective.OBSERVER, acknowledgements=False),
    ConversationalRenderer(perspective=Perspective.PARTICIPANT, acknowledgements=False),
]


def instance(seed, order="tour"):
    rng = random.Random(seed)
    world = generate_map(MapConfig(width=4, height=4, n_rooms=9, n_extra_passages=2), rng)
    return ShortestRouteTask(RouteConfig(fact_order=order)).build(world, rng)


def expected_content(inst):
    rooms = next(f for f in inst.facts if isinstance(f, RoomInventory)).rooms
    passages = {f.undirected_key() for f in inst.facts if isinstance(f, Passage)}
    return sorted(rooms), passages


# --- inverse parsers -------------------------------------------------------------------------------------------

def parse_environmental(text):
    doc = json.loads(re.search(r"```json\n(.*?)\n```", text, re.S).group(1))
    passages = {Passage(p["from"], Direction(p["direction"]), p["to"]).undirected_key() for p in doc["passages"]}
    return sorted(doc["rooms"]), passages


def _template_regex(template, **groups):
    pattern = re.escape(template)
    for name, group in groups.items():
        pattern = pattern.replace(re.escape("{" + name + "}"), f"(?P<{name}>{group})")
    return re.compile(f"^{pattern}$")


_LIST_SPLIT = re.compile(r",? and |, ")
_INVENTORY = _template_regex(conv.INVENTORY_TEMPLATE, n=r"\d+", rooms=".+")
_TURNS = [_template_regex(t, source="the .+?", clauses=".+") for t in conv.PASSAGE_TURN_TEMPLATES]
_CLAUSES = [_template_regex(t, direction="north|south|east|west", target="the .+")
            for t in conv.PASSAGE_CLAUSE_TEMPLATES]


def parse_guide_text(utterances):
    rooms, passages = None, set()
    for text in utterances:
        if m := _INVENTORY.match(text):
            rooms = sorted(r.removeprefix("the ") for r in _LIST_SPLIT.split(m["rooms"]))
            assert int(m["n"]) == len(rooms)
            continue
        turn = next((m for rx in _TURNS if (m := rx.match(text))), None)
        if turn is None:
            continue
        source = turn["source"].removeprefix("the ")
        for clause in _LIST_SPLIT.split(turn["clauses"]):
            c = next(m for rx in _CLAUSES if (m := rx.match(clause)))
            passages.add(Passage(source, Direction(c["direction"]), c["target"].removeprefix("the ")).undirected_key())
    return rooms, passages


def parse_conversational(prompt, renderer):
    if renderer.perspective is Perspective.OBSERVER:
        prefix = f"{renderer.guide}: "
        utterances = [line[len(prefix):] for line in prompt.text.splitlines() if line.startswith(prefix)]
    else:
        utterances = [part for m in prompt.messages if m["role"] == "user" for part in m["content"].split("\n\n")]
    return parse_guide_text(utterances)


def parse(prompt, renderer):
    if isinstance(renderer, EnvironmentalRenderer):
        return parse_environmental(prompt.text)
    return parse_conversational(prompt, renderer)


# --- tests -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("renderer", RENDERERS, ids=lambda r: f"{r.key}-{r.meta}")
@pytest.mark.parametrize("order", ["tour", "shuffled"])
@pytest.mark.parametrize("seed", range(15))
def test_rendering_carries_exactly_the_facts(seed, order, renderer):
    inst = instance(seed, order)
    prompt = renderer.render(inst, random.Random(seed))
    assert parse(prompt, renderer) == expected_content(inst)


@pytest.mark.parametrize("renderer", RENDERERS, ids=lambda r: f"{r.key}-{r.meta}")
def test_question_is_shared_verbatim_and_last(renderer):
    inst = instance(0)
    prompt = renderer.render(inst, random.Random(0))
    assert prompt.messages[-1]["role"] == "user"
    assert prompt.messages[-1]["content"].endswith(task_block(inst.query))


@pytest.mark.parametrize("acks", [True, False])
def test_participant_roles_alternate(acks):
    renderer = ConversationalRenderer(perspective=Perspective.PARTICIPANT, acknowledgements=acks)
    roles = [m["role"] for m in renderer.render(instance(0), random.Random(0)).messages]
    assert roles[0] == roles[-1] == "user"
    assert all(a != b for a, b in zip(roles, roles[1:]))


@pytest.mark.parametrize("renderer", RENDERERS, ids=lambda r: f"{r.key}-{r.meta}")
def test_rendering_is_deterministic(renderer):
    inst = instance(4)
    assert renderer.render(inst, random.Random(1)) == renderer.render(inst, random.Random(1))
