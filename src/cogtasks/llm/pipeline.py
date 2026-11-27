"""Turning existing records into LLM-rendered conversational records."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Sequence

from cogtasks.dataset import Skeleton, shared_fields, skeleton_from_record
from cogtasks.llm.generator import GeneratedDialogue, GenerationFailed, LLMDialogueGenerator
from cogtasks.render.conversational import ConversationalRenderer
from cogtasks.validation.selftest import template_dialogue


@dataclass
class LLMRenderResult:
    records: list[dict[str, Any]]
    failures: list[dict[str, Any]]  # skeletons with no valid dialogue, with the full rejection log
    n_calls: int


def unique_skeletons(records: Iterable[dict[str, Any]]) -> list[Skeleton]:
    seen: dict[str, Skeleton] = {}
    for record in records:
        if record["skeleton_id"] not in seen:
            seen[record["skeleton_id"]] = skeleton_from_record(record)
    return list(seen.values())


def llm_variant(renderer: ConversationalRenderer, generator: LLMDialogueGenerator) -> str:
    """conversational-llm-<aside condition>, plus "-participant" for the participant perspective."""
    return renderer.key.replace(renderer.framing, f"{renderer.framing}-llm-{generator.aside_condition.name}", 1)


def render_with_llm(
    skeletons: Sequence[Skeleton],
    generator: LLMDialogueGenerator,
    renderers: Sequence[ConversationalRenderer],
    workers: int = 1,
    on_done: Callable[[Skeleton, bool], None] | None = None,
) -> LLMRenderResult:
    """Generate one dialogue per skeleton and format it with every renderer (perspective). The source of each
    dialogue is the template dialogue of the conversational variant, so the template records are its
    exact control."""

    def work(skeleton: Skeleton) -> GeneratedDialogue | GenerationFailed:
        template, _ = template_dialogue(skeleton)
        try:
            result: GeneratedDialogue | GenerationFailed = generator.generate(skeleton, template)
        except GenerationFailed as failure:
            result = failure
        if on_done:
            on_done(skeleton, isinstance(result, GeneratedDialogue))
        return result

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(work, skeletons))

    records, failures, n_calls = [], [], 0
    for skeleton, result in zip(skeletons, results):
        if isinstance(result, GenerationFailed):
            failures.append({"skeleton_id": skeleton.skeleton_id, "n_calls": result.n_calls, "log": result.log})
            n_calls += result.n_calls
            continue
        n_calls += result.n_calls
        for renderer in renderers:
            renderer = replace(renderer, guide=generator.names["guide"], navigator=generator.names["navigator"])
            prompt = renderer.format_dialogue(result.turns, skeleton.instance)
            variant = llm_variant(renderer, generator)
            records.append({
                "id": f"{skeleton.skeleton_id}-{variant}",
                "framing": renderer.framing,
                "variant": variant,
                "render_meta": {**prompt.meta, **generator.meta},
                "messages": list(prompt.messages),
                "dialogue": [list(turn) for turn in result.turns],
                "validation": result.report.to_dict(),
                "generation": {"n_calls": result.n_calls, "rejected_attempts": result.log},
                **shared_fields(skeleton),
            })
    return LLMRenderResult(records, failures, n_calls)
