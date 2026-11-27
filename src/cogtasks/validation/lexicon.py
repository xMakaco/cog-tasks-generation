"""Closed vocabulary and blocklists used by the validator, plus mention finding.

Everything here is lexical: the validator never interprets meaning. All lists are data and can be extended,
in particular from failures found in the human audit.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from cogtasks.core.generation import DEFAULT_ROOM_NAMES

NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}  # "one" is left out on purpose: "one moment", "this one" are too common in small talk


@dataclass(frozen=True)
class Lexicon:
    # every room name a rendering could plausibly use; names outside the item count as invented rooms
    room_pool: tuple[str, ...] = DEFAULT_ROOM_NAMES
    directions: tuple[str, ...] = ("north", "south", "east", "west")
    # direction-like wording other than the four allowed words (makes a sentence map-bearing, then fails it)
    forbidden_directions: tuple[str, ...] = (
        r"(?:north|south)(?:-?(?:east|west))(?:ern)?", r"(?:north|south|east|west)(?:ern|wards?)",
        r"upstairs", r"downstairs", r"(?:to|on) the (?:left|right)", r"(?:turn|go|head) (?:left|right)",
        r"straight ahead",
    )
    # room-like nouns that refer to rooms without naming them (make a sentence map-bearing)
    generic_room_nouns: tuple[str, ...] = (r"rooms?", r"hallways?", r"corridors?", r"chambers?")
    # negation in a map-bearing sentence would invert what a passage-shaped clause means
    negations: tuple[str, ...] = (r"not", r"no", r"never", r"neither", r"nor", r"without", r"\w+n't")
    # spatial relations other than passages (checked in every sentence)
    spatial: tuple[str, ...] = (
        r"next to", r"behind", r"opposite", r"adjacent", r"above", r"below", r"beside", r"across from",
        r"in front of", r"beyond", r"between", r"corner",
    )
    # wording that gives distance or route information (checked in every sentence)
    route_leaks: tuple[str, ...] = (
        r"far", r"farther", r"further", r"near", r"nearer", r"nearest", r"nearby", r"close to", r"closer",
        r"closest", r"distance", r"away", r"shortest", r"shorter", r"quickest", r"quicker", r"fastest",
        r"faster", r"paths?", r"routes?", r"way to", r"shortcuts?", r"detours?", r"loops?", r"easy to get",
        r"hard to get", r"straight through", r"directly", r"steps?", r"doors? (?:down|over|away)",
        r"a couple of", r"a few", r"several",
    )

    def compile(self, patterns: Iterable[str]) -> re.Pattern[str]:
        return re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.IGNORECASE)


DEFAULT_LEXICON = Lexicon()

_NUMBER_RX = re.compile(r"\b(?:\d+|" + "|".join(NUMBER_WORDS) + r")\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def number_value(token: str) -> int:
    return int(token) if token.isdigit() else NUMBER_WORDS[token.lower()]


@dataclass(frozen=True)
class Mention:
    kind: str  # "room" | "direction" | "forbidden_direction" | "generic_room"
    surface: str  # text as written
    canonical: str  # room name as in the pool, or lowercase direction
    start: int
    end: int


@dataclass(frozen=True)
class AnalysedText:
    text: str
    masked: str  # text with mentions replaced by "§" (same length), for blocklist searches
    mentions: tuple[Mention, ...]

    def of_kind(self, *kinds: str) -> list[Mention]:
        return [m for m in self.mentions if m.kind in kinds]

    def search(self, pattern: re.Pattern[str]) -> list[str]:
        return [m.group(0) for m in pattern.finditer(self.masked)]

    def numbers(self) -> list[str]:
        return [m.group(0) for m in _NUMBER_RX.finditer(self.masked)]


class MentionFinder:
    """Finds room names (longest first, each character used once), forbidden direction forms, the four direction
    words and generic room nouns. Matching is case-insensitive; the surface form is kept for the spelling check."""

    def __init__(self, room_names: Iterable[str], lexicon: Lexicon = DEFAULT_LEXICON):
        names = sorted(set(room_names), key=lambda n: (-len(n), n))
        self._rooms = [(n, re.compile(rf"(?<!\w){re.escape(n)}(?!\w)", re.IGNORECASE)) for n in names]
        self._forbidden = lexicon.compile(lexicon.forbidden_directions)
        self._directions = lexicon.compile(lexicon.directions)
        self._generic = lexicon.compile(lexicon.generic_room_nouns)

    def analyse(self, text: str) -> AnalysedText:
        masked = list(text)
        mentions: list[Mention] = []

        def take(kind: str, match: re.Match[str], canonical: str) -> None:
            mentions.append(Mention(kind, match.group(0), canonical, match.start(), match.end()))
            masked[match.start():match.end()] = "§" * (match.end() - match.start())

        for name, rx in self._rooms:
            for m in rx.finditer(text):
                if "§" not in "".join(masked[m.start():m.end()]):
                    take("room", m, name)
        for kind, rx in (("forbidden_direction", self._forbidden), ("direction", self._directions),
                         ("generic_room", self._generic)):
            for m in rx.finditer("".join(masked)):
                take(kind, m, m.group(0).lower())
        return AnalysedText(text, "".join(masked), tuple(sorted(mentions, key=lambda m: m.start)))
