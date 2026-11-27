"""(1,0,0): find a shortest route between two rooms on a fully known map."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, ClassVar

import networkx as nx

from cogtasks.core.description import FactOrder, describe_map
from cogtasks.core.directions import Direction
from cogtasks.core.ir import Gold, RouteQuery, register
from cogtasks.core.world import GridMap, InvalidMove
from cogtasks.tasks.base import Demand, NoValidInstance, Task, TaskInstance, register_task


@register
@dataclass(frozen=True)
class RouteGold(Gold):
    """All optimal routes; any of them is correct."""

    type_name: ClassVar[str] = "route_gold"
    routes: tuple[tuple[Direction, ...], ...]

    @property
    def length(self) -> int:
        return len(self.routes[0])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouteGold:
        return cls(routes=tuple(tuple(Direction(d) for d in route) for route in data["routes"]))


@dataclass(frozen=True)
class RouteConfig:
    min_length: int = 2
    max_length: int | None = None
    unique_optimal: bool = False  # only keep start/target pairs with exactly one shortest route
    fact_order: FactOrder = "tour"


_DIRECTION_WORDS = {d.value: d for d in Direction}
_ALLOWED_ANSWER = re.compile(r"^(?:\s|,|;|->|\bgo\b:?|\bnorth\b|\bsouth\b|\beast\b|\bwest\b)*$")


def parse_route(answer: str) -> tuple[Direction, ...] | None:
    """Parse a direction sequence such as "north, east, east" or "GO: north\\nGO: east".

    Strict on purpose: anything other than direction words, an optional "go"/"go:" and separators
    (commas, semicolons, arrows, whitespace) makes the answer malformed (None).
    """
    text = answer.strip().lower().rstrip(".")
    if not text or not _ALLOWED_ANSWER.match(text):
        return None
    return tuple(_DIRECTION_WORDS[w] for w in re.findall(r"north|south|east|west", text))


@register_task
class ShortestRouteTask(Task):
    name = "shortest_route"
    demand = Demand(planning=True, world_tracking=False, agent_tracking=False)

    def __init__(self, config: RouteConfig | None = None):
        self.config = config or RouteConfig()

    def build(self, world: GridMap, rng: random.Random) -> TaskInstance:
        cfg = self.config
        lengths = dict(nx.all_pairs_shortest_path_length(world.graph))
        candidates = []
        for start in world.room_names:
            for target in world.room_names:
                if start == target:
                    continue
                length = lengths[start][target]
                if length < cfg.min_length or (cfg.max_length is not None and length > cfg.max_length):
                    continue
                if cfg.unique_optimal and len(world.shortest_routes(start, target)) != 1:
                    continue
                candidates.append((start, target))
        if not candidates:
            raise NoValidInstance("no start/target pair satisfies the route constraints")

        start, target = rng.choice(candidates)
        gold = RouteGold(tuple(world.shortest_routes(start, target)))
        return TaskInstance(
            task=self.name,
            demand=self.demand,
            world=world,
            facts=describe_map(world, rng, cfg.fact_order),
            query=RouteQuery(start, target),
            gold=gold,
            difficulty={
                "n_rooms": len(world.rooms),
                "n_passages": len(world.passages()),
                "n_cycles": world.n_cycles,
                "optimal_length": gold.length,
                "n_optimal_routes": len(gold.routes),
            },
        )

    def score(self, instance: TaskInstance, answer: str) -> dict[str, Any]:
        query, gold = instance.query, instance.gold
        assert isinstance(query, RouteQuery) and isinstance(gold, RouteGold)
        result: dict[str, Any] = {
            "well_formed": False,
            "valid": False,  # every step follows an existing passage
            "reaches_target": False,
            "optimal": False,
            "length": None,
            "optimal_length": gold.length,
        }
        route = parse_route(answer)
        if route is None:
            return result
        result.update(well_formed=True, length=len(route))
        try:
            path = instance.world.follow(query.start, route)
        except InvalidMove:
            return result
        reaches = path[-1] == query.target
        result.update(valid=True, reaches_target=reaches, optimal=reaches and len(route) == gold.length)
        return result
