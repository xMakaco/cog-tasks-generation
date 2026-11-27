import random

import networkx as nx
import pytest

from cogtasks.core.directions import Direction
from cogtasks.core.generation import DEFAULT_ROOM_NAMES, MapConfig, MapGenerationError, generate_map
from cogtasks.core.world import GridMap, InvalidMove, Room


def make(seed=0, **kw):
    return generate_map(MapConfig(**kw), random.Random(seed))


def test_generation_is_deterministic():
    assert make(7, n_extra_passages=2).to_dict() == make(7, n_extra_passages=2).to_dict()
    assert make(7).to_dict() != make(8).to_dict()


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("extra", [0, 2])
def test_generated_map_properties(seed, extra):
    world = make(seed, width=4, height=4, n_rooms=9, n_extra_passages=extra)
    assert len(world.rooms) == 9
    assert nx.is_connected(world.graph)
    assert len(world.passages()) == 9 - 1 + extra
    assert world.n_cycles == extra
    for a, b in world.passages():  # every passage joins grid neighbours
        world.direction_between(a, b)


def test_too_many_extra_passages():
    with pytest.raises(MapGenerationError):
        make(0, width=5, height=1, n_rooms=5, n_extra_passages=1)  # a line has no room for cycles


def test_room_names_are_safe_for_running_text():
    assert all("," not in n and " and " not in n for n in DEFAULT_ROOM_NAMES)


def test_constructor_validation():
    rooms = [Room("A", (0, 0)), Room("B", (1, 0)), Room("C", (1, 1))]
    with pytest.raises(ValueError, match="not grid-adjacent"):
        GridMap(2, 2, rooms, [("A", "C")])
    with pytest.raises(ValueError, match="not connected"):
        GridMap(2, 2, rooms, [("A", "B")])
    with pytest.raises(ValueError, match="duplicate"):
        GridMap(2, 2, [Room("A", (0, 0)), Room("A", (1, 0))], [])


def test_movement_and_exits():
    world = GridMap(2, 2, [Room("A", (0, 0)), Room("B", (1, 0)), Room("C", (1, 1))], [("A", "B"), ("B", "C")])
    assert world.exits("B") == {Direction.NORTH: "C", Direction.WEST: "A"}
    assert world.follow("A", [Direction.EAST, Direction.NORTH]) == ["A", "B", "C"]
    with pytest.raises(InvalidMove):
        world.step("A", Direction.NORTH)


@pytest.mark.parametrize("seed", range(10))
def test_shortest_routes_are_all_optimal_routes(seed):
    world = make(seed, width=4, height=4, n_rooms=10, n_extra_passages=3)
    names = world.room_names
    for start in names:
        for target in names:
            routes = world.shortest_routes(start, target)
            assert len(routes) == len(list(nx.all_shortest_paths(world.graph, start, target)))
            for route in routes:
                assert len(route) == world.distance(start, target)
                assert world.follow(start, route)[-1] == target


def test_serialisation_roundtrip():
    world = make(3, n_extra_passages=1)
    assert GridMap.from_dict(world.to_dict()) == world
