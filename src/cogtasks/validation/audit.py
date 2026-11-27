"""Check 8: human audit. Draw a stratified sample of accepted items and bound the residual error rate."""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from cogtasks.dataset import load_instance
from cogtasks.render.environmental import EnvironmentalRenderer

AUDIT_COLUMNS = ("extra_information", "missing_or_wrong_passage", "unnatural", "notes")


def _stratum(record: dict[str, Any], keys: Sequence[str]) -> tuple[Any, ...]:
    """Stratum values are looked up in difficulty first, then render_meta (dict values by their "name")."""
    values = []
    for key in keys:
        value = record.get("difficulty", {}).get(key, record.get("render_meta", {}).get(key))
        values.append(value.get("name") if isinstance(value, dict) else value)
    return tuple(values)


def sample_for_audit(
    records: Iterable[dict[str, Any]],
    n_per_stratum: int,
    seed: int = 42,
    strata: Sequence[str] = ("optimal_length", "aside_condition"),
) -> list[dict[str, Any]]:
    """Accepted records with a dialogue, sampled uniformly within each stratum (one record per skeleton)."""
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        if "dialogue" not in record or not record.get("validation", {"accepted": True})["accepted"]:
            continue
        groups[_stratum(record, strata)].setdefault(record["skeleton_id"], record)
    rng = random.Random(seed)
    sample = []
    for key in sorted(groups, key=repr):
        members = sorted(groups[key].values(), key=lambda r: r["id"])
        sample += rng.sample(members, min(n_per_stratum, len(members)))
    return sample


def write_audit_sheet(sample: Sequence[dict[str, Any]], path: str | Path) -> None:
    """One row per item: the map as JSON next to the transcript, plus empty columns for the annotator."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    environmental = EnvironmentalRenderer()
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "stratum_difficulty", "map_json", "transcript", *AUDIT_COLUMNS])
        for record in sample:
            map_json = json.dumps(environmental.document(load_instance(record)), indent=1, ensure_ascii=False)
            transcript = "\n".join(f"{speaker}: {text}" for speaker, text in record["dialogue"])
            writer.writerow([record["id"], json.dumps(record["difficulty"]), map_json, transcript,
                             *[""] * len(AUDIT_COLUMNS)])


def _binom_cdf(k: int, n: int, p: float) -> float:
    from math import comb
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))


def error_upper_bound(n: int, errors: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) upper bound on the error rate after finding `errors` faulty items in n.
    With 0 errors this is 1 - (1 - confidence)^(1/n), about 3/n at 95% (rule of three)."""
    if not 0 <= errors <= n or n == 0:
        raise ValueError("need 0 <= errors <= n and n > 0")
    if errors == n:
        return 1.0
    alpha = 1 - confidence
    lo, hi = errors / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _binom_cdf(errors, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi
