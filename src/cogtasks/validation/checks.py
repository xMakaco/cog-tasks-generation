"""Checks 1-6: does a conversational rendering state exactly the item's facts, and nothing more?

Terms:
- map-bearing sentence: mentions a room (any name in the room pool), a direction word (allowed or forbidden form)
  or a generic room noun. Only these can state facts, so they are parsed strictly.
- aside: any other sentence. Allowed, but counted (aside budget) and searched for leaks.

The dialogue is compared turn by turn with the template dialogue it was generated from: same speakers in the same
order, and each guide turn must state exactly the facts of its template turn.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

from cogtasks.core.ir import Fact, Passage, RoomInventory
from cogtasks.core.directions import Direction
from cogtasks.render.conversational import TemplateTurn
from cogtasks.tasks.base import TaskInstance
from cogtasks.validation.lexicon import (
    DEFAULT_LEXICON, AnalysedText, Lexicon, MentionFinder, number_value, split_sentences,
)

FactKey = tuple[str, ...]


@dataclass(frozen=True)
class AsideCondition:
    """Allowed number of aside sentences per dialogue: aside sentences in guide turns plus navigator sentences
    beyond the first of each navigator turn (the first one is the acknowledgement slot the template also has)."""

    name: str = "asides-0"
    min_asides: int = 0
    max_asides: int = 0


@dataclass(frozen=True)
class Violation:
    check: str  # triage | vocabulary | leak | alignment | round_trip | aside_budget
    turn: int | None
    sentence: str
    detail: str


@dataclass
class TurnResult:
    turn: int
    speaker: str
    violations: list[Violation] = field(default_factory=list)
    expected: set[FactKey] = field(default_factory=set)
    extracted: set[FactKey] = field(default_factory=set)
    asides: int = 0
    aside_tokens: int = 0
    tokens: int = 0

    @property
    def ok(self) -> bool:
        return not self.violations


@dataclass
class DialogueReport:
    accepted: bool
    violations: list[Violation]
    precision: float
    recall: float
    jaccard: float
    n_expected: int
    n_extracted: int
    asides: int
    aside_tokens: int
    aside_ratio: float
    aside_condition: AsideCondition
    turns: list[TurnResult] = field(repr=False, default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "violations": [asdict(v) for v in self.violations],
            "precision": self.precision,
            "recall": self.recall,
            "jaccard": self.jaccard,
            "n_expected": self.n_expected,
            "n_extracted": self.n_extracted,
            "asides": self.asides,
            "aside_tokens": self.aside_tokens,
            "aside_ratio": self.aside_ratio,
            "aside_condition": asdict(self.aside_condition),
        }


def fact_keys(facts: Sequence[Fact]) -> set[FactKey]:
    keys: set[FactKey] = set()
    for fact in facts:
        if isinstance(fact, RoomInventory):
            keys |= {("room", r) for r in fact.rooms}
        elif isinstance(fact, Passage):
            keys.add(("passage", *fact.undirected_key()))
        else:
            raise NotImplementedError(f"no fact key for {type(fact).__name__}")
    return keys


def _whitespace_tokens(text: str) -> int:
    return len(text.split())


class DialogueValidator:
    def __init__(
        self,
        instance: TaskInstance,
        template: Sequence[TemplateTurn],
        aside_condition: AsideCondition = AsideCondition(),
        lexicon: Lexicon = DEFAULT_LEXICON,
        count_tokens: Callable[[str], int] = _whitespace_tokens,
    ):
        self.instance = instance
        self.template = list(template)
        self.aside_condition = aside_condition
        self.rooms = set(instance.world.room_names)
        self.finder = MentionFinder(set(lexicon.room_pool) | self.rooms, lexicon)
        self.spatial = lexicon.compile(lexicon.spatial)
        self.negations = lexicon.compile(lexicon.negations)
        self.leaks = lexicon.compile(lexicon.route_leaks)
        self.count_tokens = count_tokens

    # --- per turn --------------------------------------------------------------------------------------------

    def check_turn(self, index: int, text: str) -> TurnResult:
        template_turn = self.template[index]
        result = TurnResult(index, template_turn.speaker, expected=fact_keys(template_turn.facts))
        inventory = next((f for f in template_turn.facts if isinstance(f, RoomInventory)), None)
        source = next((f.source for f in template_turn.facts if isinstance(f, Passage)), None)
        extracted: list[FactKey] = []
        source_mentioned = False

        for position, sentence in enumerate(split_sentences(text)):
            analysed = self.finder.analyse(sentence)
            tokens = self.count_tokens(sentence)
            result.tokens += tokens
            self._check_everywhere(result, analysed, n_rooms=len(inventory.rooms) if inventory else None)

            # 1. triage
            if not analysed.mentions:
                if template_turn.speaker == "guide" or position > 0:
                    result.asides += 1
                    result.aside_tokens += tokens
                continue
            if template_turn.speaker == "navigator":
                result.violations.append(Violation("triage", index, sentence, "navigator mentions the map"))
                continue

            # 2. vocabulary
            self._check_vocabulary(result, analysed, allow_generic=inventory is not None)
            # 5. extraction
            if inventory is not None:
                self._extract_inventory(result, analysed, extracted)
            else:
                source_mentioned |= any(m.canonical == source for m in analysed.of_kind("room"))
                self._extract_passages(result, analysed, source, extracted)

        # 4. alignment: a turn that states passages must name the room it describes
        if source is not None and not source_mentioned:
            result.violations.append(Violation("alignment", index, text, f"source room {source!r} not named"))
        # 5. round-trip comparison
        result.extracted = set(extracted)
        self._compare(result, extracted)
        return result

    def _check_everywhere(self, result: TurnResult, analysed: AnalysedText, n_rooms: int | None) -> None:
        """3. route leaks and spatial relations, in every sentence including asides."""
        for hit in analysed.search(self.leaks):
            result.violations.append(Violation("leak", result.turn, analysed.text, f"route/distance word {hit!r}"))
        for hit in analysed.search(self.spatial):
            result.violations.append(Violation("leak", result.turn, analysed.text, f"spatial relation {hit!r}"))
        for number in analysed.numbers():
            if n_rooms is None or number_value(number) != n_rooms:
                result.violations.append(Violation("leak", result.turn, analysed.text, f"number {number!r}"))

    def _check_vocabulary(self, result: TurnResult, analysed: AnalysedText, allow_generic: bool) -> None:
        for m in analysed.of_kind("room"):
            if m.canonical not in self.rooms:
                result.violations.append(Violation("vocabulary", result.turn, analysed.text,
                                                   f"room {m.canonical!r} is not in this map"))
            elif m.surface != m.canonical:
                result.violations.append(Violation("vocabulary", result.turn, analysed.text,
                                                   f"room written {m.surface!r}, expected {m.canonical!r}"))
        for m in analysed.of_kind("forbidden_direction"):
            result.violations.append(Violation("vocabulary", result.turn, analysed.text,
                                               f"direction wording {m.surface!r}"))
        for hit in analysed.search(self.negations):
            result.violations.append(Violation("vocabulary", result.turn, analysed.text, f"negation {hit!r}"))
        if not allow_generic:
            for m in analysed.of_kind("generic_room"):
                result.violations.append(Violation("vocabulary", result.turn, analysed.text,
                                                   f"unnamed room reference {m.surface!r}"))

    def _extract_inventory(self, result: TurnResult, analysed: AnalysedText, extracted: list[FactKey]) -> None:
        if analysed.of_kind("direction"):
            result.violations.append(Violation("round_trip", result.turn, analysed.text,
                                               "direction in the room list"))
        extracted += [("room", m.canonical) for m in analysed.of_kind("room") if m.canonical in self.rooms]

    def _extract_passages(
        self, result: TurnResult, analysed: AnalysedText, source: str | None, extracted: list[FactKey]
    ) -> None:
        """Passages are read relative to the turn's source room. After any mentions of the source (the anchor,
        e.g. "From the Kitchen"), the remaining room and direction mentions must pair up in order, each pair one
        direction and one room: "north leads to the Hall", "the Study is east", "if you head west, you reach the
        Bar". The source may not reappear after a pair: "the Kitchen is east of the Hall" says the opposite of
        what pairing would read, so such sentences are rejected."""
        mentions = [m for m in analysed.mentions if m.kind in ("room", "direction")]
        start = next((i for i, m in enumerate(mentions) if not (m.kind == "room" and m.canonical == source)),
                     len(mentions))
        content = mentions[start:]
        if not content:
            return  # anchor only, e.g. "So, the Kitchen."
        if any(m.kind == "room" and m.canonical == source for m in content):
            result.violations.append(Violation("round_trip", result.turn, analysed.text,
                                               f"described room {source!r} named after a passage"))
            return
        pairs = [content[i:i + 2] for i in range(0, len(content), 2)]
        for pair in pairs:
            kinds = sorted(m.kind for m in pair)
            if kinds != ["direction", "room"]:
                words = " ".join(m.surface for m in pair)
                result.violations.append(Violation("round_trip", result.turn, analysed.text,
                                                   f"mentions do not pair into a passage: {words!r}"))
                continue
            direction = next(m for m in pair if m.kind == "direction").canonical
            target = next(m for m in pair if m.kind == "room").canonical
            passage = Passage(source, Direction(direction), target)
            extracted.append(("passage", *passage.undirected_key()))

    def _compare(self, result: TurnResult, extracted: list[FactKey]) -> None:
        for key in {k for k in extracted if extracted.count(k) > 1}:
            result.violations.append(Violation("round_trip", result.turn, "", f"stated twice: {key}"))
        missing = result.expected - result.extracted
        extra = result.extracted - result.expected
        flipped = {(m, e) for m in missing for e in extra if m[0] == e[0] == "passage" and
                   {m[1], m[3]} == {e[1], e[3]}}
        for m, e in flipped:
            result.violations.append(Violation("round_trip", result.turn, "", f"wrong direction: {e} for {m}"))
        missing -= {m for m, _ in flipped}
        extra -= {e for _, e in flipped}
        for key in sorted(missing):
            result.violations.append(Violation("round_trip", result.turn, "", f"missing: {key}"))
        for key in sorted(extra):
            result.violations.append(Violation("round_trip", result.turn, "", f"not in the map/turn: {key}"))

    # --- whole dialogue ---------------------------------------------------------------------------------------

    def check_dialogue(self, turns: Sequence[tuple[str, str]]) -> DialogueReport:
        speakers = [s for s, _ in turns]
        expected_speakers = [t.speaker for t in self.template]
        if speakers != expected_speakers:
            violation = Violation("alignment", None, "", f"speakers {speakers} != template {expected_speakers}")
            return self._report([], [violation])

        results = [self.check_turn(i, text) for i, (_, text) in enumerate(turns)]
        violations = [v for r in results for v in r.violations]
        asides = sum(r.asides for r in results)
        cond = self.aside_condition
        if not cond.min_asides <= asides <= cond.max_asides:
            violations.append(Violation("aside_budget", None, "",
                                        f"{asides} asides, condition {cond.name} allows "
                                        f"{cond.min_asides}-{cond.max_asides}"))
        return self._report(results, violations)

    def _report(self, results: list[TurnResult], violations: list[Violation]) -> DialogueReport:
        tp = sum(len(r.expected & r.extracted) for r in results)
        n_expected = sum(len(fact_keys(t.facts)) for t in self.template)
        n_extracted = sum(len(r.extracted) for r in results)
        asides = sum(r.asides for r in results)
        aside_tokens = sum(r.aside_tokens for r in results)
        tokens = sum(r.tokens for r in results)
        union = n_expected + n_extracted - tp
        return DialogueReport(
            accepted=not violations,
            violations=violations,
            precision=tp / n_extracted if n_extracted else 0.0,
            recall=tp / n_expected if n_expected else 1.0,
            jaccard=tp / union if union else 1.0,
            n_expected=n_expected,
            n_extracted=n_extracted,
            asides=asides,
            aside_tokens=aside_tokens,
            aside_ratio=aside_tokens / tokens if tokens else 0.0,
            aside_condition=self.aside_condition,
            turns=results,
        )
