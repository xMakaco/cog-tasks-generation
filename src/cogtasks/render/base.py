from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

from cogtasks.core.ir import Fact
from cogtasks.tasks.base import TaskInstance


class UnsupportedFact(NotImplementedError):
    pass


@dataclass(frozen=True)
class Prompt:
    """Chat-format prompt. Single-turn framings use one user message."""

    messages: tuple[dict[str, str], ...]
    meta: dict[str, Any] = field(default_factory=dict)
    dialogue: tuple[tuple[str, str], ...] | None = None  # (speaker, text) turns, for conversational framings

    @property
    def text(self) -> str:
        return "\n\n".join(m["content"] for m in self.messages)


class Renderer(ABC):
    """Formats a TaskInstance for one framing. Must not add or drop information.

    Fact handlers are looked up by name: a renderer supports a fact type `foo` by defining a method whose name is
    `<handler_prefix>foo`. New cells add facts and their handlers without touching the dispatch logic.
    """

    framing: ClassVar[str]

    @property
    def key(self) -> str:
        """Identifies the renderer variant in records and ids (framing plus any options that change output)."""
        return self.framing

    @property
    def meta(self) -> dict[str, Any]:
        return {}

    @abstractmethod
    def render(self, instance: TaskInstance, rng: random.Random) -> Prompt:
        ...

    def _handler(self, prefix: str, fact: Fact) -> Callable[..., Any]:
        handler = getattr(self, f"{prefix}{fact.type_name}", None)
        if handler is None:
            raise UnsupportedFact(f"{type(self).__name__} cannot render fact type {fact.type_name!r}")
        return handler


def merge_consecutive(messages: list[dict[str, str]], sep: str = "\n\n") -> tuple[dict[str, str], ...]:
    """Merge consecutive messages of the same role so roles alternate."""
    merged: list[dict[str, str]] = []
    for message in messages:
        if merged and merged[-1]["role"] == message["role"]:
            merged[-1] = {"role": message["role"], "content": merged[-1]["content"] + sep + message["content"]}
        else:
            merged.append(dict(message))
    return tuple(merged)
