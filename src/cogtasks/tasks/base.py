from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from cogtasks.core.ir import Fact, Gold, Query
from cogtasks.core.world import GridMap


class NoValidInstance(Exception):
    """The task cannot be built on this map with its current config; the dataset builder draws a new map."""


@dataclass(frozen=True)
class Demand:
    """Cognitive demand vector Z = (P, W, A)."""

    planning: bool
    world_tracking: bool
    agent_tracking: bool

    def as_list(self) -> list[int]:
        return [int(self.planning), int(self.world_tracking), int(self.agent_tracking)]

    @property
    def code(self) -> str:
        return "".join(map(str, self.as_list()))


@dataclass(frozen=True)
class TaskInstance:
    """One framing-neutral item: everything a renderer needs, plus gold and difficulty metadata."""

    task: str
    demand: Demand
    world: GridMap
    facts: tuple[Fact, ...]
    query: Query
    gold: Gold
    difficulty: dict[str, Any] = field(default_factory=dict)


class Task(ABC):
    """A cell of the design. Subclasses decide which facts to reveal, what to ask, and how to score answers.

    The answer format is the same in every framing, so parsing and scoring live here, not in the renderers.
    """

    name: ClassVar[str]
    demand: ClassVar[Demand]

    @abstractmethod
    def build(self, world: GridMap, rng: random.Random) -> TaskInstance:
        """Build an instance on world. Raise NoValidInstance if world does not fit the task's constraints."""

    @abstractmethod
    def score(self, instance: TaskInstance, answer: str) -> dict[str, Any]:
        """Score a raw model answer."""


TASKS: dict[str, type[Task]] = {}


def register_task(cls: type[Task]) -> type[Task]:
    if cls.name in TASKS:
        raise ValueError(f"task {cls.name!r} registered twice")
    TASKS[cls.name] = cls
    return cls
