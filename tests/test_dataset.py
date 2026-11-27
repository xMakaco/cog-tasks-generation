import json

from cogtasks.cli import main
from cogtasks.core.generation import MapConfig
from cogtasks.dataset import build_records, load_instance, read_jsonl, render_skeleton, build_skeletons
from cogtasks.render import RENDERERS
from cogtasks.stats import surface_stats
from cogtasks.tasks import RouteConfig, ShortestRouteTask

TASK = ShortestRouteTask(RouteConfig(min_length=2))
CONFIG = MapConfig(n_extra_passages=1)
RENDS = list(RENDERERS.values())


def test_records_pair_framings_per_skeleton():
    records = list(build_records(TASK, CONFIG, RENDS, n=5, seed=3))
    assert len(records) == 5 * len(RENDS)
    assert len({r["id"] for r in records}) == len(records)
    by_skeleton = {}
    for r in records:
        by_skeleton.setdefault(r["skeleton_id"], []).append(r)
    for group in by_skeleton.values():
        assert {r["variant"] for r in group} == set(RENDERERS)
        for key in ("world", "facts", "query", "gold", "cell"):
            assert all(r[key] == group[0][key] for r in group)
    json.dumps(records)  # serialisable


def test_reproducible_and_independent_of_renderer_set():
    a = list(build_records(TASK, CONFIG, RENDS, n=3, seed=9))
    b = list(build_records(TASK, CONFIG, RENDS[:1], n=3, seed=9))
    assert [r for r in a if r["variant"] == RENDS[0].key] == b


def test_load_instance_and_score_from_record():
    (skeleton,) = build_skeletons(TASK, CONFIG, n=1, seed=0)
    record = render_skeleton(skeleton, RENDS)[0]
    inst = load_instance(json.loads(json.dumps(record)))
    assert inst == skeleton.instance
    answer = ", ".join(d.value for d in inst.gold.routes[0])
    assert TASK.score(inst, answer)["optimal"]


def test_cli_and_stats(tmp_path):
    out = tmp_path / "route.jsonl"
    main(["generate", "--n", "4", "--seed", "1", "--out", str(out), "--extra-passages", "1"])
    records = list(read_jsonl(out))
    assert len(records) == 8
    report = surface_stats(records)
    assert set(report) == {"environmental", "conversational"}
    assert all(v["n"] == 4 for v in report.values())
