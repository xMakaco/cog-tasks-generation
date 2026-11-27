"""Two-agent dialogue generation, turn by turn, aligned with the template dialogue.

For template turn i the guide model writes a natural version of guide turn i (it sees the map and the template
turn), and the navigator model writes navigator turn i (it sees only the dialogue so far). Each turn is validated
as soon as it is written and regenerated if it fails; the finished dialogue gets the full dialogue-level check
(alignment, aside budget). Alignment with the template holds by construction, which makes per-turn validation
possible and keeps the conversational and template framings matched turn for turn.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from cogtasks.dataset import Skeleton
from cogtasks.llm.client import LLMClient, LLMError, LLMRequest
from cogtasks.llm.prompts import PromptSet
from cogtasks.render.conversational import TemplateTurn
from cogtasks.render.environmental import EnvironmentalRenderer
from cogtasks.validation.checks import AsideCondition, DialogueReport, DialogueValidator


class GenerationFailed(RuntimeError):
    def __init__(self, skeleton_id: str, log: list[dict[str, Any]], n_calls: int):
        super().__init__(f"{skeleton_id}: no valid dialogue")
        self.skeleton_id = skeleton_id
        self.log = log
        self.n_calls = n_calls


@dataclass
class GeneratedDialogue:
    turns: list[tuple[str, str]]
    report: DialogueReport
    log: list[dict[str, Any]] = field(default_factory=list)  # every rejected attempt and why
    n_calls: int = 0


class LLMDialogueGenerator:
    def __init__(
        self,
        guide: LLMClient,
        navigator: LLMClient,
        prompts: PromptSet,
        aside_condition: AsideCondition = AsideCondition(),
        guide_name: str = "A",
        navigator_name: str = "B",
        max_turn_attempts: int = 3,
        max_dialogue_attempts: int = 2,
    ):
        self.guide = guide
        self.navigator = navigator
        self.prompts = prompts
        self.aside_condition = aside_condition
        self.names = {"guide": guide_name, "navigator": navigator_name}
        self.max_turn_attempts = max_turn_attempts
        self.max_dialogue_attempts = max_dialogue_attempts

    @property
    def meta(self) -> dict[str, Any]:
        return {
            "source": "llm",
            "guide_model": self.guide.name,
            "navigator_model": self.navigator.name,
            "prompt_hashes": self.prompts.hashes(),
            "aside_condition": asdict(self.aside_condition),
        }

    def generate(self, skeleton: Skeleton, template: list[TemplateTurn]) -> GeneratedDialogue:
        validator = DialogueValidator(skeleton.instance, template, self.aside_condition)
        variables = self._static_variables(skeleton, template)
        log: list[dict[str, Any]] = []
        n_calls = 0

        for d in range(self.max_dialogue_attempts):
            turns: list[tuple[str, str]] = []
            for i, template_turn in enumerate(template):
                text = None
                for t in range(self.max_turn_attempts):
                    request = self._request(skeleton, template_turn, i, turns, variables, f"d{d}-t{t}")
                    n_calls += 1
                    try:
                        candidate = (self.guide if template_turn.speaker == "guide" else self.navigator).complete(request)
                    except LLMError as e:
                        log.append({"dialogue_attempt": d, "turn": i, "attempt": t, "error": str(e)})
                        continue
                    result = validator.check_turn(i, candidate)
                    if result.ok:
                        text = candidate
                        break
                    log.append({"dialogue_attempt": d, "turn": i, "attempt": t, "text": candidate,
                                "violations": [asdict(v) for v in result.violations]})
                if text is None:
                    break  # this dialogue attempt failed; start over
                turns.append((template_turn.speaker, text))
            else:
                report = validator.check_dialogue(turns)
                if report.accepted:
                    return GeneratedDialogue(turns, report, log, n_calls)
                log.append({"dialogue_attempt": d, "turn": None, "turns": turns,
                            "violations": [asdict(v) for v in report.violations]})
        raise GenerationFailed(skeleton.skeleton_id, log, n_calls)

    # --- prompt construction -------------------------------------------------------------------------------------

    def _static_variables(self, skeleton: Skeleton, template: list[TemplateTurn]) -> dict[str, object]:
        cond = self.aside_condition
        return {
            "guide": self.names["guide"],
            "navigator": self.names["navigator"],
            "aside_condition": cond.name,
            "min_asides": cond.min_asides,
            "max_asides": cond.max_asides,
            "map_json": json.dumps(EnvironmentalRenderer().document(skeleton.instance), indent=2, ensure_ascii=False),
            "template_transcript": self._transcript([(t.speaker, t.text) for t in template]),
            "n_rooms": len(skeleton.instance.world.rooms),
            "n_guide_turns": sum(t.speaker == "guide" for t in template),
        }

    def _transcript(self, turns: list[tuple[str, str]]) -> str:
        return "\n".join(f"{self.names[speaker]}: {text}" for speaker, text in turns)

    def _request(
        self,
        skeleton: Skeleton,
        template_turn: TemplateTurn,
        index: int,
        turns: list[tuple[str, str]],
        static: dict[str, object],
        attempt: str,
    ) -> LLMRequest:
        variables = {**static, "history": self._transcript(turns)}
        if template_turn.speaker == "guide":
            variables["template_turn"] = template_turn.text
            variables["turn_number"] = sum(s == "guide" for s, _ in turns) + 1
            system, prompt = self.prompts.render("guide_system", variables), self.prompts.render("guide_turn", variables)
        else:
            variables["guide_turn"] = turns[-1][1] if turns else ""
            system = self.prompts.render("navigator_system", variables)
            prompt = self.prompts.render("navigator_turn", variables)
        return LLMRequest(
            role=template_turn.speaker,
            system=system,
            prompt=prompt,
            attempt=f"{skeleton.skeleton_id}:{index}:{attempt}",
            metadata={"skeleton_id": skeleton.skeleton_id, "turn": index, "template_text": template_turn.text},
        )
