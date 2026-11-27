from __future__ import annotations

import random
from dataclasses import dataclass

from cogtasks.core.directions import Direction
from cogtasks.core.world import Coord, GridMap, Room

# Room vocabulary taken from clembench textmapworld (graph_generator.py). Names must not contain commas or
# " and ", because the conversational renderer lists them in running text.
DEFAULT_ROOM_NAMES: tuple[str, ...] = (
    "Bedroom", "Living room", "Kitchen", "Bathroom", "Dining room", "Study room", "Guest room", "Game room",
    "Home office", "Laundry room", "Pantry", "Attic", "Basement", "Garage", "Sunroom", "Mudroom", "Closet",
    "Library", "Foyer", "Nursery", "Home gym", "Media room", "Home theater", "Playroom", "Utility room",
    "Workshop", "Conservatory", "Craft room", "Music room", "Gallery", "Sauna", "Billiard room", "Bar",
    "Wine cellar", "Cellar", "Exercise room", "Studio", "Recreation room", "Solarium", "Balcony",
)


class MapGenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MapConfig:
    width: int = 4
    height: int = 4
    n_rooms: int = 8
    n_extra_passages: int = 0  # passages added on top of the spanning tree; each adds one independent cycle
    room_names: tuple[str, ...] = DEFAULT_ROOM_NAMES

    def __post_init__(self) -> None:
        if self.n_rooms < 2:
            raise ValueError("n_rooms must be at least 2")
        if self.n_rooms > self.width * self.height:
            raise ValueError(f"{self.n_rooms} rooms do not fit on a {self.width}x{self.height} grid")
        if len(set(self.room_names)) < self.n_rooms:
            raise ValueError("not enough distinct room names")
        if self.n_extra_passages < 0:
            raise ValueError("n_extra_passages must be non-negative")


def generate_map(config: MapConfig, rng: random.Random, max_attempts: int = 100) -> GridMap:
    """Grow a random spanning tree on the grid, then add extra passages between adjacent rooms to create cycles.

    Some trees (e.g. long corridors) leave fewer adjacent room pairs than n_extra_passages; such trees are
    rejected and regrown. This biases maps with cycles towards compact layouts, which is inherent to the
    request. All randomness comes from rng and candidate lists are sorted before sampling, so a seed fully
    determines the map.
    """
    for _ in range(max_attempts):
        world = _try_generate_map(config, rng)
        if world is not None:
            return world
    raise MapGenerationError(
        f"could not place {config.n_extra_passages} extra passages in {max_attempts} attempts; "
        "use a larger grid, more rooms or fewer extra passages"
    )


def _try_generate_map(config: MapConfig, rng: random.Random) -> GridMap | None:
    def in_bounds(c: Coord) -> bool:
        return 0 <= c[0] < config.width and 0 <= c[1] < config.height

    def neighbour(c: Coord, d: Direction) -> Coord:
        return (c[0] + d.delta[0], c[1] + d.delta[1])

    start = (rng.randrange(config.width), rng.randrange(config.height))
    cells: list[Coord] = [start]
    occupied = {start}
    edges: list[tuple[Coord, Coord]] = []

    while len(cells) < config.n_rooms:
        frontier = sorted(
            (cell, neighbour(cell, d))
            for cell in cells
            for d in Direction
            if in_bounds(neighbour(cell, d)) and neighbour(cell, d) not in occupied
        )
        cell, new = rng.choice(frontier)
        cells.append(new)
        occupied.add(new)
        edges.append((cell, new))

    if config.n_extra_passages:
        existing = {frozenset(e) for e in edges}
        candidates = sorted(
            (cell, neighbour(cell, d))
            for cell in occupied
            for d in (Direction.EAST, Direction.NORTH)
            if neighbour(cell, d) in occupied and frozenset((cell, neighbour(cell, d))) not in existing
        )
        if len(candidates) < config.n_extra_passages:
            return None
        edges.extend(rng.sample(candidates, config.n_extra_passages))

    names = rng.sample(sorted(set(config.room_names)), config.n_rooms)
    name_at = dict(zip(cells, names))
    return GridMap(
        width=config.width,
        height=config.height,
        rooms=[Room(name_at[c], c) for c in cells],
        passages=[(name_at[a], name_at[b]) for a, b in edges],
    )
