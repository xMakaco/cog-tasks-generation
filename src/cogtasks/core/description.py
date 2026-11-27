"""Turning a GridMap into map facts. Shared by every task that shows the model (part of) the layout."""

from __future__ import annotations

import random
from collections import deque
from typing import Literal

from cogtasks.core.ir import Fact, Passage, RoomInventory
from cogtasks.core.world import GridMap

FactOrder = Literal["tour", "shuffled"]


def describe_map(world: GridMap, rng: random.Random, order: FactOrder = "tour") -> tuple[Fact, ...]:
    """Room inventory followed by one Passage per undirected passage.

    order="tour": breadth-first from a random room; each passage is stated from the first of its rooms reached,
    so consecutive passages share a source room (reads like a guide walking through the house).
    order="shuffled": random order and random orientation of each passage.
    """
    if order == "tour":
        start = rng.choice(world.room_names)
        visited = [start]
        seen = {start}
        queue = deque([start])
        stated: set[frozenset[str]] = set()
        passages: list[Passage] = []
        while queue:
            room = queue.popleft()
            for direction, neighbour in world.exits(room).items():
                edge = frozenset((room, neighbour))
                if edge not in stated:
                    stated.add(edge)
                    passages.append(Passage(room, direction, neighbour))
                if neighbour not in seen:
                    seen.add(neighbour)
                    visited.append(neighbour)
                    queue.append(neighbour)
        rooms = visited
    elif order == "shuffled":
        passages = []
        for a, b in sorted(tuple(sorted(p)) for p in world.passages()):
            if rng.random() < 0.5:
                a, b = b, a
            passages.append(Passage(a, world.direction_between(a, b), b))
        rng.shuffle(passages)
        rooms = list(world.room_names)
        rng.shuffle(rooms)
    else:
        raise ValueError(f"unknown fact order {order!r}")

    return (RoomInventory(tuple(rooms)), *passages)
