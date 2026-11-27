from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import networkx as nx

from cogtasks.core.directions import Direction

Coord = tuple[int, int]


class InvalidMove(ValueError):
    """Raised when a direction does not correspond to a passage from the current room."""


@dataclass(frozen=True)
class Room:
    name: str
    coord: Coord


class GridMap:
    """Rooms placed on a width x height grid, connected by bidirectional passages between grid-adjacent rooms.

    Room names are the identifiers shared by every rendering (the model only ever sees names), so they must be
    unique. The map is immutable after construction.
    """

    def __init__(self, width: int, height: int, rooms: Iterable[Room], passages: Iterable[tuple[str, str]]):
        self.width = width
        self.height = height
        self._rooms: dict[str, Room] = {}
        self._by_coord: dict[Coord, Room] = {}
        for room in rooms:
            x, y = room.coord
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"room {room.name!r} at {room.coord} lies outside the {width}x{height} grid")
            if room.name in self._rooms:
                raise ValueError(f"duplicate room name {room.name!r}")
            if room.coord in self._by_coord:
                raise ValueError(f"two rooms at {room.coord}")
            self._rooms[room.name] = room
            self._by_coord[room.coord] = room

        self._graph = nx.Graph()
        self._graph.add_nodes_from(self._rooms)
        for a, b in passages:
            self.direction_between(a, b)  # validates that both rooms exist and are grid-adjacent
            self._graph.add_edge(a, b)
        if self._rooms and not nx.is_connected(self._graph):
            raise ValueError("map is not connected")

    # --- lookup -----------------------------------------------------------------------------------------------

    @property
    def rooms(self) -> tuple[Room, ...]:
        return tuple(self._rooms.values())

    @property
    def room_names(self) -> tuple[str, ...]:
        return tuple(self._rooms)

    @property
    def graph(self) -> nx.Graph:
        """Read-only view of the passage graph (nodes are room names)."""
        return self._graph.copy(as_view=True)

    def room(self, name: str) -> Room:
        try:
            return self._rooms[name]
        except KeyError:
            raise KeyError(f"no room named {name!r}") from None

    def room_at(self, coord: Coord) -> Room | None:
        return self._by_coord.get(coord)

    def passages(self) -> list[tuple[str, str]]:
        return list(self._graph.edges())

    @property
    def n_cycles(self) -> int:
        """Number of independent cycles (cyclomatic number) of the passage graph."""
        return self._graph.number_of_edges() - self._graph.number_of_nodes() + 1

    # --- geometry and movement ------------------------------------------------------------------------------

    def direction_between(self, a: str, b: str) -> Direction:
        (ax, ay), (bx, by) = self.room(a).coord, self.room(b).coord
        try:
            return Direction.from_delta(bx - ax, by - ay)
        except ValueError:
            raise ValueError(f"rooms {a!r} and {b!r} are not grid-adjacent") from None

    def exits(self, name: str) -> dict[Direction, str]:
        """Passages leaving a room, in canonical direction order."""
        by_direction = {self.direction_between(name, nb): nb for nb in self._graph.neighbors(name)}
        return {d: by_direction[d] for d in Direction if d in by_direction}

    def step(self, name: str, direction: Direction) -> str:
        target = self.exits(name).get(direction)
        if target is None:
            raise InvalidMove(f"no passage {direction.value} from {name!r}")
        return target

    def follow(self, start: str, directions: Sequence[Direction]) -> list[str]:
        """Rooms visited when following directions from start (inclusive). Raises InvalidMove."""
        path = [start]
        for direction in directions:
            path.append(self.step(path[-1], direction))
        return path

    # --- shortest routes ---------------------------------------------------------------------------------------

    def distance(self, start: str, target: str) -> int:
        return nx.shortest_path_length(self._graph, start, target)

    def shortest_routes(self, start: str, target: str) -> list[tuple[Direction, ...]]:
        """All optimal routes as direction sequences, sorted for determinism. start == target gives [()]."""
        routes = {
            tuple(self.direction_between(u, v) for u, v in zip(path, path[1:]))
            for path in nx.all_shortest_paths(self._graph, start, target)
        }
        return sorted(routes, key=lambda route: [d.value for d in route])

    # --- serialisation -------------------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "rooms": [{"name": r.name, "x": r.coord[0], "y": r.coord[1]} for r in self.rooms],
            "passages": [list(p) for p in self.passages()],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GridMap:
        return cls(
            width=data["width"],
            height=data["height"],
            rooms=[Room(r["name"], (r["x"], r["y"])) for r in data["rooms"]],
            passages=[tuple(p) for p in data["passages"]],
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GridMap):
            return NotImplemented
        return (
            (self.width, self.height) == (other.width, other.height)
            and self._rooms == other._rooms
            and {frozenset(e) for e in self._graph.edges()} == {frozenset(e) for e in other._graph.edges()}
        )

    def __repr__(self) -> str:
        return (
            f"GridMap({self.width}x{self.height}, rooms={len(self._rooms)}, "
            f"passages={self._graph.number_of_edges()})"
        )
