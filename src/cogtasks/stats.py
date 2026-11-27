"""Surface statistics per rendering variant (prompt length etc.), for matching framings.

Token counts use whitespace splitting as a tokenizer-free proxy; swap in the target model's tokenizer for the
real report.
"""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from typing import Any, Callable, Iterable


def _whitespace_tokens(text: str) -> int:
    return len(text.split())


def surface_stats(
    records: Iterable[dict[str, Any]], count_tokens: Callable[[str], int] = _whitespace_tokens
) -> dict[str, dict[str, float]]:
    by_variant: dict[str, list[dict[str, float]]] = defaultdict(list)
    for record in records:
        text = "\n\n".join(m["content"] for m in record["messages"])
        by_variant[record["variant"]].append({
            "tokens": count_tokens(text),
            "chars": len(text),
            "messages": len(record["messages"]),
        })
    report = {}
    for variant, rows in sorted(by_variant.items()):
        report[variant] = {"n": len(rows)}
        for key in ("tokens", "chars", "messages"):
            values = [r[key] for r in rows]
            report[variant].update({f"{key}_mean": round(mean(values), 1), f"{key}_min": min(values),
                                    f"{key}_max": max(values)})
    return report
