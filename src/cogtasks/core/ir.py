"""Framing-neutral intermediate representation.

Tasks emit Facts (what the model is told), a Query (what it is asked) and a Gold (the answer). Renderers only
format these records and never add content, so both framings carry the same information by construction.

New cells add new record types here (e.g. a Move or Observation fact for the fog-of-war cells) together with
a handler for each renderer.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, ClassVar

from cogtasks.core.directions import Direction

_REGISTRY: dict[str, type[Record]] = {}


def register(cls: type[Record]) -> type[Record]:
    if cls.type_name in _REGISTRY:
        raise ValueError(f"record type {cls.type_name!r} registered twice")
    _REGISTRY[cls.type_name] = cls
    return cls


def record_from_dict(data: dict[str, Any]) -> Record:
    return _REGISTRY[data["type"]].from_dict(data)


def _encode(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (tuple, list)):
        return [_encode(v) for v in value]
    return value


def _to_tuples(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_to_tuples(v) for v in value)
    return value


class Record:
    """Base of all IR records. Subclasses are frozen dataclasses with a unique type_name."""

    type_name: ClassVar[str]

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type_name, **{f.name: _encode(getattr(self, f.name)) for f in fields(self)}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Record:
        return cls(**{k: _to_tuples(v) for k, v in data.items() if k != "type"})


class Fact(Record):
    """Something the model is told about the world."""


class Query(Record):
    """What the model is asked to produce."""


class Gold(Record):
    """The correct answer to a query."""


# --- map facts ------------------------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class RoomInventory(Fact):
    """The rooms that exist."""

    type_name: ClassVar[str] = "room_inventory"
    rooms: tuple[str, ...]


@register
@dataclass(frozen=True)
class Passage(Fact):
    """Moving `direction` from `source` leads to `target` (and the opposite direction leads back)."""

    type_name: ClassVar[str] = "passage"
    source: str
    direction: Direction
    target: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Passage:
        return cls(source=data["source"], direction=Direction(data["direction"]), target=data["target"])

    def undirected_key(self) -> tuple[str, str, str]:
        """Orientation-independent identity, used to check that renderings cover the same passages."""
        forward = (self.source, self.direction.value, self.target)
        backward = (self.target, self.direction.opposite.value, self.source)
        return min(forward, backward)


# --- queries ----------------------------------------------------------------------------------------------------


@register
@dataclass(frozen=True)
class RouteQuery(Query):
    type_name: ClassVar[str] = "route_query"
    start: str
    target: str
