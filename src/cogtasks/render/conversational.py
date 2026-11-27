"""Conversational framing: the map conveyed in a dialogue in which a guide describes the house to a navigator.

Two perspectives:
- observer: the model reads the whole transcript from outside (one user message);
- participant: the model is the navigator; guide turns are user messages, navigator turns are assistant messages.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum
from itertools import groupby
from typing import Any, ClassVar

from cogtasks.core.ir import Fact, Passage, RoomInventory
from cogtasks.render.base import Prompt, Renderer, merge_consecutive
from cogtasks.render.shared import WORLD_RULES, join_list, task_block, the
from cogtasks.tasks.base import TaskInstance

# Templates are module constants so tests can invert them (information-equivalence check).
INVENTORY_TEMPLATE = "The house has {n} rooms: {rooms}."
PASSAGE_TURN_TEMPLATES = ("From {source}, {clauses}.", "In {source}, {clauses}.")
PASSAGE_CLAUSE_TEMPLATES = (
    "going {direction} takes you to {target}",
    "{direction} leads to {target}",
    "there is a passage {direction} to {target}",
)
ACKNOWLEDGEMENTS = ("Okay.", "Got it.", "Understood.", "Alright.")

OBSERVER_INTRO = "Below is a conversation in which {guide} describes the layout of a house to {navigator}."
PARTICIPANT_INTRO = "I am going to describe the layout of a house to you."


@dataclass(frozen=True)
class TemplateTurn:
    """A template dialogue turn and the facts it states (empty for navigator turns)."""

    speaker: str  # "guide" or "navigator"
    text: str
    facts: tuple[Fact, ...]


class Perspective(str, Enum):
    OBSERVER = "observer"
    PARTICIPANT = "participant"


@dataclass(frozen=True)
class ConversationalRenderer(Renderer):
    framing: ClassVar[str] = "conversational"
    perspective: Perspective = Perspective.OBSERVER
    guide: str = "A"
    navigator: str = "B"
    acknowledgements: bool = True  # navigator acknowledges each guide turn (no information, only dialogue form)

    @property
    def key(self) -> str:
        """"conversational" for the observer perspective (the default condition), "conversational-participant"
        otherwise."""
        if self.perspective is Perspective.OBSERVER:
            return self.framing
        return f"{self.framing}-{self.perspective.value}"

    @property
    def meta(self) -> dict[str, Any]:
        return {
            "perspective": self.perspective.value,
            "guide": self.guide,
            "navigator": self.navigator,
            "acknowledgements": self.acknowledgements,
        }

    def render(self, instance: TaskInstance, rng: random.Random) -> Prompt:
        turns = self.template_turns(instance.facts, rng)
        return self.format_dialogue([(t.speaker, t.text) for t in turns], instance)

    def format_dialogue(self, turns: list[tuple[str, str]], instance: TaskInstance) -> Prompt:
        """Format (speaker, text) turns, speaker being "guide" or "navigator", for this renderer's perspective.

        Used for template dialogues and for LLM-generated ones alike, so both are presented identically.
        """
        if self.perspective is Perspective.OBSERVER:
            intro = OBSERVER_INTRO.format(guide=self.guide, navigator=self.navigator)
            names = {"guide": self.guide, "navigator": self.navigator}
            transcript = "\n".join(f"{names[speaker]}: {text}" for speaker, text in turns)
            content = f"{intro} {WORLD_RULES}\n\n{transcript}\n\n{task_block(instance.query)}"
            messages: tuple[dict[str, str], ...] = ({"role": "user", "content": content},)
        else:
            role = {"guide": "user", "navigator": "assistant"}
            raw = [{"role": "user", "content": f"{PARTICIPANT_INTRO} {WORLD_RULES}"}]
            raw += [{"role": role[speaker], "content": text} for speaker, text in turns]
            raw.append({"role": "user", "content": task_block(instance.query)})
            messages = merge_consecutive(raw)
        return Prompt(messages=messages, meta=self.meta, dialogue=tuple(turns))

    # --- turn construction --------------------------------------------------------------------------------------

    def template_turns(self, facts: tuple[Fact, ...], rng: random.Random) -> list[TemplateTurn]:
        """One guide turn per group of consecutive facts (see _group_key), each optionally acknowledged."""
        turns: list[TemplateTurn] = []
        for _, group in groupby(facts, key=self._group_key):
            group = tuple(group)
            turns.append(TemplateTurn("guide", self._handler("_say_", group[0])(list(group), rng), group))
            if self.acknowledgements:
                turns.append(TemplateTurn("navigator", rng.choice(ACKNOWLEDGEMENTS), ()))
        return turns

    @staticmethod
    def _group_key(fact: Fact) -> tuple[Any, ...]:
        if isinstance(fact, Passage):
            return ("passage", fact.source)  # passages from the same room are said in one turn
        return (fact.type_name, id(fact))  # everything else gets its own turn

    # --- fact handlers: say a group of facts of one type -----------------------------------------------------

    def _say_room_inventory(self, facts: list[RoomInventory], rng: random.Random) -> str:
        (fact,) = facts
        return INVENTORY_TEMPLATE.format(n=len(fact.rooms), rooms=join_list([the(r) for r in fact.rooms]))

    def _say_passage(self, facts: list[Passage], rng: random.Random) -> str:
        clauses = [
            rng.choice(PASSAGE_CLAUSE_TEMPLATES).format(direction=f.direction.value, target=the(f.target))
            for f in facts
        ]
        return rng.choice(PASSAGE_TURN_TEMPLATES).format(source=the(facts[0].source), clauses=join_list(clauses))
