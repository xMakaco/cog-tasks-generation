from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from cogtasks.core.generation import MapConfig
from cogtasks.dataset import build_records, read_jsonl, write_jsonl
from cogtasks.render import RENDERERS
from cogtasks.stats import surface_stats
from cogtasks.tasks import RouteConfig, ShortestRouteTask

DEFAULT_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"


def _generate(args: argparse.Namespace) -> None:
    map_config = MapConfig(
        width=args.width, height=args.height, n_rooms=args.rooms, n_extra_passages=args.extra_passages
    )
    task = ShortestRouteTask(RouteConfig(
        min_length=args.min_length,
        max_length=args.max_length,
        unique_optimal=args.unique_optimal,
        fact_order=args.fact_order,
    ))
    renderers = [RENDERERS[name] for name in args.renderers]
    count = write_jsonl(build_records(task, map_config, renderers, args.n, args.seed), args.out)
    print(f"wrote {count} records ({args.n} skeletons x {len(renderers)} renderings) to {args.out}")


def _stats(args: argparse.Namespace) -> None:
    json.dump(surface_stats(read_jsonl(args.path)), sys.stdout, indent=2)
    print()


def _llm_render(args: argparse.Namespace) -> None:
    from cogtasks.llm import (
        AnthropicClient, AzureOpenAIClient, CachedClient, LLMDialogueGenerator, PromptSet, TemplateEchoClient,
        render_with_llm, unique_skeletons,
    )
    from cogtasks.render import ConversationalRenderer, Perspective
    from cogtasks.validation import AsideCondition

    prompts = PromptSet.from_dir(args.prompts_dir)
    if args.dry_run:
        guide = navigator = TemplateEchoClient()
    else:
        unfinished = prompts.unfinished()
        if unfinished:
            sys.exit(f"prompts still contain the placeholder: {', '.join(unfinished)} (in {args.prompts_dir}); "
                     "write them first or use --dry-run")
        def make(model: str):
            if args.provider == "azure-openai":
                client = AzureOpenAIClient(model, reasoning_effort=args.effort, api_version=args.azure_api_version)
            else:
                client = AnthropicClient(model, effort=args.effort)
            return CachedClient(client, args.cache)

        default_model = {"anthropic": "claude-opus-5-5", "azure-openai": None}[args.provider]
        guide_model = args.guide_model or default_model
        navigator_model = args.navigator_model or default_model
        if not guide_model or not navigator_model:
            sys.exit("--guide-model and --navigator-model must name your Azure deployments")
        guide, navigator = make(guide_model), make(navigator_model)

    default_name = (f"asides-{args.min_asides}" if args.min_asides == args.max_asides
                    else f"asides-{args.min_asides}-{args.max_asides}")
    condition = AsideCondition(args.aside_name or default_name,
                               args.min_asides, args.max_asides)
    generator = LLMDialogueGenerator(guide, navigator, prompts, condition,
                                     max_turn_attempts=args.max_turn_attempts,
                                     max_dialogue_attempts=args.max_dialogue_attempts)
    skeletons = unique_skeletons(read_jsonl(args.inp))
    if args.limit:
        skeletons = skeletons[:args.limit]
    renderers = [ConversationalRenderer(perspective=Perspective(p)) for p in args.perspectives]
    done = Counter()

    def progress(skeleton, ok):
        done["ok" if ok else "failed"] += 1
        print(f"\r{sum(done.values())}/{len(skeletons)} skeletons ({done['failed']} failed)", end="",
              file=sys.stderr, flush=True)

    result = render_with_llm(skeletons, generator, renderers, workers=args.workers, on_done=progress)
    print(file=sys.stderr)
    write_jsonl(result.records, args.out)
    failures_path = args.failures or str(Path(args.out).with_suffix(".failures.jsonl"))
    write_jsonl(result.failures, failures_path)
    print(f"wrote {len(result.records)} records to {args.out}; {len(result.failures)} skeletons failed "
          f"(see {failures_path}); {result.n_calls} model calls")
    if result.failures:
        print("note: drop failed skeletons from every framing before comparing framings (selection effect)")


def _validate(args: argparse.Namespace) -> None:
    from cogtasks.dataset import skeleton_from_record
    from cogtasks.validation import AsideCondition, DialogueValidator, template_dialogue

    summary: dict[str, dict] = defaultdict(lambda: {"n": 0, "accepted": 0, "tp": 0.0, "n_expected": 0,
                                                    "n_extracted": 0, "violations": Counter()})
    for record in read_jsonl(args.inp):
        if "dialogue" not in record:
            continue
        skeleton = skeleton_from_record(record)
        template, _ = template_dialogue(skeleton)
        condition = AsideCondition(**record["render_meta"].get("aside_condition", {}))
        report = DialogueValidator(skeleton.instance, template, condition).check_dialogue(
            [tuple(turn) for turn in record["dialogue"]])
        row = summary[record["variant"]]
        row["n"] += 1
        row["accepted"] += report.accepted
        row["tp"] += report.precision * report.n_extracted
        row["n_expected"] += report.n_expected
        row["n_extracted"] += report.n_extracted
        row["violations"].update(v.check for v in report.violations)
    out = {}
    for variant, row in sorted(summary.items()):
        tp, e, x = row["tp"], row["n_expected"], row["n_extracted"]
        out[variant] = {
            "n": row["n"],
            "accepted": row["accepted"],
            "acceptance_rate": round(row["accepted"] / row["n"], 4),
            "fact_precision": round(tp / x, 4) if x else None,
            "fact_recall": round(tp / e, 4) if e else None,
            "fact_jaccard": round(tp / (e + x - tp), 4) if e + x - tp else None,
            "violations_by_check": dict(row["violations"]),
        }
    json.dump(out, sys.stdout, indent=2)
    print()


def _selftest(args: argparse.Namespace) -> None:
    from cogtasks.validation import run_selftest

    result = run_selftest(n=args.n, seed=args.seed, asides=args.asides)
    print(result.table())
    for failure in result.failures[:20]:
        print("-", failure)
    if not result.ok:
        sys.exit(1)


def _audit_sample(args: argparse.Namespace) -> None:
    from cogtasks.validation import sample_for_audit, write_audit_sheet

    sample = sample_for_audit(read_jsonl(args.inp), args.n_per_stratum, args.seed)
    write_audit_sheet(sample, args.out)
    print(f"wrote {len(sample)} items to {args.out}")


def _audit_bound(args: argparse.Namespace) -> None:
    from cogtasks.validation import error_upper_bound

    bound = error_upper_bound(args.n, args.errors, args.confidence)
    print(f"{args.errors}/{args.n} faulty -> error rate <= {bound:.2%} ({args.confidence:.0%} one-sided)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cogtasks")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="generate shortest-route (1,0,0) instances")
    gen.add_argument("--n", type=int, default=10)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--out", required=True)
    gen.add_argument("--width", type=int, default=4)
    gen.add_argument("--height", type=int, default=4)
    gen.add_argument("--rooms", type=int, default=8)
    gen.add_argument("--extra-passages", type=int, default=0)
    gen.add_argument("--min-length", type=int, default=2)
    gen.add_argument("--max-length", type=int, default=None)
    gen.add_argument("--unique-optimal", action="store_true")
    gen.add_argument("--fact-order", choices=["tour", "shuffled"], default="tour")
    gen.add_argument("--renderers", nargs="+", choices=sorted(RENDERERS),
                     default=["environmental", "conversational"])
    gen.set_defaults(func=_generate)

    st = sub.add_parser("stats", help="surface statistics per rendering variant of a JSONL file")
    st.add_argument("path")
    st.set_defaults(func=_stats)

    llm = sub.add_parser("llm-render", help="LLM-generated conversational renderings of existing skeletons")
    llm.add_argument("--in", dest="inp", required=True, help="JSONL with records of the skeletons to render")
    llm.add_argument("--out", required=True)
    llm.add_argument("--failures", help="JSONL for skeletons without a valid dialogue (default: <out>.failures.jsonl)")
    llm.add_argument("--prompts-dir", default=str(DEFAULT_PROMPTS_DIR))
    llm.add_argument("--dry-run", action="store_true", help="echo the template turns instead of calling a model")
    llm.add_argument("--provider", choices=["anthropic", "azure-openai"], default="anthropic")
    llm.add_argument("--guide-model", default=None,
                     help="model id (anthropic, default claude-opus-5-5) or deployment name (azure-openai)")
    llm.add_argument("--navigator-model", default=None, help="as --guide-model")
    llm.add_argument("--effort", default="medium", help="effort (anthropic) or reasoning_effort (azure-openai)")
    llm.add_argument("--azure-api-version", default=None, help="default: OPENAI_API_VERSION env var")
    llm.add_argument("--cache", default="data/llm_cache.jsonl", help="raw responses, reused on re-runs")
    llm.add_argument("--perspectives", nargs="+", choices=["observer", "participant"], default=["observer"])
    llm.add_argument("--aside-name", default=None)
    llm.add_argument("--min-asides", type=int, default=0)
    llm.add_argument("--max-asides", type=int, default=0)
    llm.add_argument("--max-turn-attempts", type=int, default=3)
    llm.add_argument("--max-dialogue-attempts", type=int, default=2)
    llm.add_argument("--workers", type=int, default=4)
    llm.add_argument("--limit", type=int, default=None, help="only the first N skeletons")
    llm.set_defaults(func=_llm_render)

    val = sub.add_parser("validate", help="re-run checks 1-6 on every record that has a dialogue")
    val.add_argument("--in", dest="inp", required=True)
    val.set_defaults(func=_validate)

    selftest = sub.add_parser("validator-selftest", help="check 7: clean dialogues pass, planted errors are caught")
    selftest.add_argument("--n", type=int, default=100)
    selftest.add_argument("--seed", type=int, default=42)
    selftest.add_argument("--asides", type=int, default=2)
    selftest.set_defaults(func=_selftest)

    audit = sub.add_parser("audit-sample", help="check 8: CSV sheet of accepted items for human audit")
    audit.add_argument("--in", dest="inp", required=True)
    audit.add_argument("--out", required=True)
    audit.add_argument("--n-per-stratum", type=int, default=10)
    audit.add_argument("--seed", type=int, default=42)
    audit.set_defaults(func=_audit_sample)

    bound = sub.add_parser("audit-bound", help="check 8: upper bound on the error rate after an audit")
    bound.add_argument("--n", type=int, required=True)
    bound.add_argument("--errors", type=int, default=0)
    bound.add_argument("--confidence", type=float, default=0.95)
    bound.set_defaults(func=_audit_bound)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
