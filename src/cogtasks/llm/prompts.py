"""Prompt files for the LLM dialogue generator.

Prompts live as plain-text files in a directory (default: prompts/ in the repository), one per name in
PROMPT_NAMES. Variables are written $name (Python string.Template); a literal dollar sign is $$. Each prompt may
only use the variables listed for it in PROMPT_VARIABLES; anything else raises an error. In particular the
navigator never receives the map.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from pathlib import Path
from string import Template

PLACEHOLDER = "[PROMPT HERE]"

_COMMON = ("guide", "navigator", "aside_condition", "min_asides", "max_asides")
PROMPT_VARIABLES: dict[str, tuple[str, ...]] = {
    "guide_system": _COMMON + ("map_json", "template_transcript", "n_rooms", "n_guide_turns"),
    "guide_turn": _COMMON + ("map_json", "template_transcript", "n_rooms", "n_guide_turns",
                             "history", "template_turn", "turn_number"),
    "navigator_system": _COMMON,
    "navigator_turn": _COMMON + ("history", "guide_turn"),
}
PROMPT_NAMES = tuple(PROMPT_VARIABLES)


@dataclass(frozen=True)
class PromptSet:
    guide_system: str
    guide_turn: str
    navigator_system: str
    navigator_turn: str

    @classmethod
    def from_dir(cls, path: str | Path) -> PromptSet:
        path = Path(path)
        missing = [n for n in PROMPT_NAMES if not (path / f"{n}.txt").exists()]
        if missing:
            raise FileNotFoundError(f"missing prompt files in {path}: {', '.join(m + '.txt' for m in missing)}")
        return cls(**{n: (path / f"{n}.txt").read_text(encoding="utf-8") for n in PROMPT_NAMES})

    @classmethod
    def placeholders(cls) -> PromptSet:
        return cls(**{n: PLACEHOLDER for n in PROMPT_NAMES})

    def unfinished(self) -> list[str]:
        """Prompts that still contain the placeholder."""
        return [f.name for f in fields(self) if PLACEHOLDER in getattr(self, f.name)]

    def hashes(self) -> dict[str, str]:
        """Short content hashes, stored with every generated item to record which prompt version made it."""
        return {f.name: hashlib.sha256(getattr(self, f.name).encode()).hexdigest()[:12] for f in fields(self)}

    def render(self, name: str, variables: dict[str, object]) -> str:
        allowed = PROMPT_VARIABLES[name]
        try:
            return Template(getattr(self, name)).substitute({k: variables[k] for k in allowed})
        except KeyError as e:
            raise ValueError(f"prompt {name!r} uses unknown variable ${e.args[0]}; "
                             f"available: {', '.join('$' + v for v in allowed)}") from None
        except ValueError as e:
            raise ValueError(f"prompt {name!r}: {e} (write $$ for a literal dollar sign)") from None
