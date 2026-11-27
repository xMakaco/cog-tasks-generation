"""Building datasets: one framing-neutral skeleton per seed, rendered once per framing."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from cogtasks.core.generation import MapConfig, MapGenerationError, generate_map
from cogtasks.core.ir import record_from_dict
from cogtasks.core.world import GridMap
from cogtasks.render.base import Renderer
from cogtasks.tasks import TASKS, NoValidInstance, Task, TaskInstance


@dataclass(frozen=True)
class Skeleton:
    skeleton_id: str
    seed: int
    instance: TaskInstance


def build_skeletons(
    task: Task, map_config: MapConfig, n: int, seed: int, max_attempts: int = 100
) -> Iterator[Skeleton]:
    """Draw n instances. Each gets its own seed derived from the master seed, so instance i is reproducible on
    its own and does not depend on how many maps earlier instances had to reject."""
    master = random.Random(seed)
    for i in range(n):
        instance_seed = master.getrandbits(32)
        rng = random.Random(instance_seed)
        for _ in range(max_attempts):
            try:
                instance = task.build(generate_map(map_config, rng), rng)
                break
            except (NoValidInstance, MapGenerationError):
                continue
        else:
            raise RuntimeError(f"no valid {task.name} instance after {max_attempts} maps; relax the config")
        yield Skeleton(f"{task.name}-s{seed}-{i:05d}", instance_seed, instance)


def shared_fields(skeleton: Skeleton) -> dict[str, Any]:
    """Fields identical across all renderings of a skeleton."""
    inst = skeleton.instance
    return {
        "skeleton_id": skeleton.skeleton_id,
        "seed": skeleton.seed,
        "task": inst.task,
        "cell": inst.demand.as_list(),
        "world": inst.world.to_dict(),
        "facts": [f.to_dict() for f in inst.facts],
        "query": inst.query.to_dict(),
        "gold": inst.gold.to_dict(),
        "difficulty": inst.difficulty,
    }


def renderer_rng(skeleton: Skeleton, renderer: Renderer) -> random.Random:
    """Each renderer gets its own rng (seeded by instance seed and renderer key), so adding or removing a framing
    never changes the output of the others."""
    return random.Random(f"{skeleton.seed}:{renderer.key}")


def render_skeleton(skeleton: Skeleton, renderers: Sequence[Renderer]) -> list[dict[str, Any]]:
    """One record per renderer."""
    inst = skeleton.instance
    shared = shared_fields(skeleton)
    records = []
    for renderer in renderers:
        prompt = renderer.render(inst, renderer_rng(skeleton, renderer))
        record = {
            "id": f"{skeleton.skeleton_id}-{renderer.key}",
            "framing": renderer.framing,
            "variant": renderer.key,
            "render_meta": prompt.meta,
            "messages": list(prompt.messages),
            **shared,
        }
        if prompt.dialogue is not None:
            record["dialogue"] = [list(turn) for turn in prompt.dialogue]
        records.append(record)
    return records


def build_records(
    task: Task, map_config: MapConfig, renderers: Sequence[Renderer], n: int, seed: int
) -> Iterator[dict[str, Any]]:
    for skeleton in build_skeletons(task, map_config, n, seed):
        yield from render_skeleton(skeleton, renderers)


def skeleton_from_record(record: dict[str, Any]) -> Skeleton:
    return Skeleton(record["skeleton_id"], record["seed"], load_instance(record))


def load_instance(record: dict[str, Any]) -> TaskInstance:
    """Rebuild the framing-neutral instance from a record (e.g. to score model outputs)."""
    task_cls = TASKS[record["task"]]
    return TaskInstance(
        task=record["task"],
        demand=task_cls.demand,
        world=GridMap.from_dict(record["world"]),
        facts=tuple(record_from_dict(f) for f in record["facts"]),
        query=record_from_dict(record["query"]),
        gold=record_from_dict(record["gold"]),
        difficulty=record["difficulty"],
    )


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
