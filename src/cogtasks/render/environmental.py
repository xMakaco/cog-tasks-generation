"""Environmental framing: the map as a JSON graph."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any, ClassVar

from cogtasks.core.ir import Passage, RoomInventory
from cogtasks.render.base import Prompt, Renderer
from cogtasks.render.shared import WORLD_RULES, task_block
from cogtasks.tasks.base import TaskInstance

INTRO = (
    "The layout of a house is given below as a JSON graph. Each passage means that moving in `direction` "
    "from the room `from` leads to the room `to`."
)


@dataclass(frozen=True)
class EnvironmentalRenderer(Renderer):
    framing: ClassVar[str] = "environmental"
    indent: int | None = 2  # None gives compact single-line JSON

    @property
    def meta(self) -> dict[str, Any]:
        return {"indent": self.indent}

    def document(self, instance: TaskInstance) -> dict[str, Any]:
        """The JSON document for the instance's facts (also handed to LLM prompts as the map)."""
        document: dict[str, Any] = {}
        for fact in instance.facts:
            self._handler("_add_", fact)(document, fact)
        return document

    def render(self, instance: TaskInstance, rng: random.Random) -> Prompt:
        body = json.dumps(self.document(instance), indent=self.indent, ensure_ascii=False)
        content = f"{INTRO} {WORLD_RULES}\n\n```json\n{body}\n```\n\n{task_block(instance.query)}"
        return Prompt(messages=({"role": "user", "content": content},), meta=self.meta)

    # --- fact handlers: add the fact to the JSON document -----------------------------------------------------

    def _add_room_inventory(self, document: dict[str, Any], fact: RoomInventory) -> None:
        document["rooms"] = list(fact.rooms)

    def _add_passage(self, document: dict[str, Any], fact: Passage) -> None:
        document.setdefault("passages", []).append(
            {"from": fact.source, "direction": fact.direction.value, "to": fact.target}
        )
