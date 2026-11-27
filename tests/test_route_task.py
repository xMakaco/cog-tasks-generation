import random

import pytest

from cogtasks.core.description import describe_map
from cogtasks.core.directions import Direction
from cogtasks.core.generation import MapConfig, generate_map
from cogtasks.core.ir import Passage, RoomInventory
from cogtasks.tasks import NoValidInstance, RouteConfig, ShortestRouteTask, parse_route


def build(seed=0, map_kw=None, **route_kw):
    rng = random.Random(seed)
    world = generate_map(MapConfig(**(map_kw or {"n_extra_passages": 2})), rng)
    return ShortestRouteTask(RouteConfig(**route_kw)).build(world, rng)


@pytest.mark.parametrize("order", ["tour", "shuffled"])
@pytest.mark.parametrize("seed", range(10))
def test_facts_describe_the_whole_map_exactly_once(seed, order):
    world = generate_map(MapConfig(n_extra_passages=2), random.Random(seed))
    facts = describe_map(world, random.Random(seed), order)
    inventory, passages = facts[0], facts[1:]
    assert isinstance(inventory, RoomInventory) and sorted(inventory.rooms) == sorted(world.room_names)
    assert all(isinstance(p, Passage) for p in passages)
    keys = [p.undirected_key() for p in passages]
    assert len(keys) == len(set(keys)) == len(world.passages())
    for p in passages:
        assert world.step(p.source, p.direction) == p.target


@pytest.mark.parametrize("seed", range(10))
def test_length_constraints(seed):
    inst = build(seed, min_length=3, max_length=4)
    assert 3 <= inst.gold.length <= 4
    assert inst.difficulty["optimal_length"] == inst.gold.length


@pytest.mark.parametrize("seed", range(10))
def test_unique_optimal(seed):
    assert len(build(seed, unique_optimal=True).gold.routes) == 1


def test_impossible_constraints_raise():
    with pytest.raises(NoValidInstance):
        build(0, map_kw={"n_rooms": 3}, min_length=5)


@pytest.mark.parametrize("answer, expected", [
    ("north, east, east", ("north", "east", "east")),
    ("GO: north\nGO: east", ("north", "east")),
    ("North -> East.", ("north", "east")),
    ("go to the kitchen", None),
    ("northeast", None),
    ("", None),
])
def test_parse_route(answer, expected):
    parsed = parse_route(answer)
    assert (None if parsed is None else tuple(d.value for d in parsed)) == expected


def test_scoring():
    task = ShortestRouteTask(RouteConfig(min_length=2))
    rng = random.Random(1)
    inst = task.build(generate_map(MapConfig(n_extra_passages=2), rng), rng)
    gold = inst.gold.routes[0]
    say = lambda route: ", ".join(d.value for d in route)  # noqa: E731

    for route in inst.gold.routes:
        assert task.score(inst, say(route))["optimal"]

    detour = gold + (gold[-1].opposite, gold[-1])
    s = task.score(inst, say(detour))
    assert s["valid"] and s["reaches_target"] and not s["optimal"] and s["length"] == len(gold) + 2

    blocked = next(d for d in Direction if d not in inst.world.exits(inst.query.start))
    s = task.score(inst, say((blocked,)))
    assert s["well_formed"] and not s["valid"]

    assert task.score(inst, "I don't know") == {**s, "well_formed": False, "length": None}
