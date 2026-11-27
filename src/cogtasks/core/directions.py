from __future__ import annotations

from enum import Enum


class Direction(str, Enum):
    """Compass directions on the grid. North is +y, east is +x (the textmapworld convention)."""

    NORTH = "north"
    EAST = "east"
    SOUTH = "south"
    WEST = "west"

    @property
    def delta(self) -> tuple[int, int]:
        return _DELTAS[self]

    @property
    def opposite(self) -> Direction:
        return _OPPOSITES[self]

    @classmethod
    def from_delta(cls, dx: int, dy: int) -> Direction:
        for direction, delta in _DELTAS.items():
            if delta == (dx, dy):
                return direction
        raise ValueError(f"({dx}, {dy}) is not a unit grid step")


_DELTAS = {
    Direction.NORTH: (0, 1),
    Direction.EAST: (1, 0),
    Direction.SOUTH: (0, -1),
    Direction.WEST: (-1, 0),
}
_OPPOSITES = {
    Direction.NORTH: Direction.SOUTH,
    Direction.SOUTH: Direction.NORTH,
    Direction.EAST: Direction.WEST,
    Direction.WEST: Direction.EAST,
}
