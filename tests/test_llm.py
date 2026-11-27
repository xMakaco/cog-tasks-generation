import json

import pytest

from cogtasks.cli import main
from cogtasks.core.generation import MapConfig
from cogtasks.dataset import build_skeletons, read_jsonl
from cogtasks.llm import (
    PLACEHOLDER, CachedClient, LLMDialogueGenerator, LLMError, PromptSet, TemplateEchoClient, render_with_llm,
)
from cogtasks.render import ConversationalRenderer, Perspective
from cogtasks.tasks import RouteConfig, ShortestRouteTask
from cogtasks.validation import AsideCondition

SKELETONS = list(build_skeletons(ShortestRouteTask(RouteConfig()), MapConfig(n_extra_passages=1), n=3, seed=5))
RENDERERS = [ConversationalRenderer(perspective=p) for p in Perspective]


class ScriptedClient:
    """Returns queued bad outputs first, then echoes the template; records every request."""

    name = "scripted"

    def __init__(self, bad_outputs=()):
        self.bad = list(bad_outputs)
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        if self.bad:
            out = self.bad.pop(0)
            if isinstance(out, Exception):
                raise out
            return out
        return request.metadata["template_text"]


def generator(guide, navigator=None, prompts=None, **kw):
    return LLMDialogueGenerator(guide, navigator or TemplateEchoClient(), prompts or PromptSet.placeholders(), **kw)


def test_dry_run_produces_valid_records_for_each_perspective():
    result = render_with_llm(SKELETONS, generator(TemplateEchoClient()), RENDERERS)
    assert not result.failures
    assert len(result.records) == len(SKELETONS) * len(RENDERERS)
    for record in result.records:
        assert record["validation"]["accepted"]
        assert record["render_meta"]["source"] == "llm"
        assert record["variant"] in ("conversational-llm-asides-0", "conversational-llm-asides-0-participant")
        json.dumps(record)


def test_failed_turn_is_retried_and_logged():
    guide = ScriptedClient(["The Kitchen is not far.", LLMError("refusal: None")])
    result = render_with_llm(SKELETONS[:1], generator(guide), RENDERERS[:1])
    assert not result.failures
    log = result.records[0]["generation"]["rejected_attempts"]
    assert log[0]["violations"] and log[1]["error"] == "refusal: None"


def test_persistent_failure_reports_the_skeleton():
    guide = ScriptedClient(["nonsense north"] * 100)
    result = render_with_llm(SKELETONS[:1], generator(guide, max_turn_attempts=2, max_dialogue_attempts=2),
                             RENDERERS[:1])
    assert not result.records and result.failures[0]["skeleton_id"] == SKELETONS[0].skeleton_id
    assert result.failures[0]["n_calls"] == 4


def test_prompt_variables_are_substituted_and_navigator_never_sees_the_map():
    prompts = PromptSet(
        guide_system="Map: $map_json",
        guide_turn="Rewrite: $template_turn (turn $turn_number of $n_guide_turns)\nSo far:\n$history",
        navigator_system="You are $navigator.",
        navigator_turn="$guide said: $guide_turn",
    )
    guide, navigator = ScriptedClient(), ScriptedClient()
    render_with_llm(SKELETONS[:1], generator(guide, navigator, prompts), RENDERERS[:1])
    assert '"passages"' in guide.requests[0].system
    assert "Rewrite: The house has" in guide.requests[0].prompt and "(turn 1 of" in guide.requests[0].prompt
    assert navigator.requests[0].prompt.startswith("A said: The house has")
    room = SKELETONS[0].instance.query.start
    assert all("passages" not in r.system for r in navigator.requests)

    with pytest.raises(ValueError, match="unknown variable \\$map_json"):
        PromptSet(**{**prompts.__dict__, "navigator_turn": "$map_json"}).render(
            "navigator_turn", {k: "" for k in ("guide", "navigator", "aside_condition", "min_asides",
                                               "max_asides", "history", "guide_turn")})


def test_cache_reuses_responses(tmp_path):
    inner = ScriptedClient()
    cached = CachedClient(inner, tmp_path / "cache.jsonl")
    render_with_llm(SKELETONS[:1], generator(cached), RENDERERS[:1])
    first = len(inner.requests)
    again = CachedClient(inner, tmp_path / "cache.jsonl")  # fresh object, same file
    render_with_llm(SKELETONS[:1], generator(again), RENDERERS[:1])
    assert len(inner.requests) == first and again.hits == first and again.misses == 0


def test_placeholders_detected():
    assert PromptSet.placeholders().unfinished() == ["guide_system", "guide_turn", "navigator_system",
                                                     "navigator_turn"]
    assert PLACEHOLDER == "[PROMPT HERE]"


def test_cli_dry_run_validate_and_audit(tmp_path, capsys):
    src, out, sheet = tmp_path / "src.jsonl", tmp_path / "llm.jsonl", tmp_path / "audit.csv"
    main(["generate", "--n", "4", "--seed", "2", "--out", str(src)])
    main(["llm-render", "--in", str(src), "--out", str(out), "--dry-run", "--perspectives", "observer",
          "participant", "--workers", "2"])
    records = list(read_jsonl(out))
    assert len(records) == 8
    capsys.readouterr()
    main(["validate", "--in", str(out)])
    summary = json.loads(capsys.readouterr().out)
    assert all(v["acceptance_rate"] == 1.0 for v in summary.values())
    main(["audit-sample", "--in", str(out), "--out", str(sheet), "--n-per-stratum", "2"])
    assert sheet.read_text().startswith("id,stratum_difficulty,map_json,transcript")
    with pytest.raises(SystemExit, match="placeholder"):
        main(["llm-render", "--in", str(src), "--out", str(out)])


# --- Azure OpenAI client (with a fake SDK client: no network) ------------------------------------------------------

from types import SimpleNamespace

from cogtasks.llm import AzureOpenAIClient, LLMRequest


class FakeAzure:
    def __init__(self, content="North leads to the Hall.", finish_reason="stop", refusal=None):
        self.calls = []
        message = SimpleNamespace(content=content, refusal=refusal)
        response = SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: (self.calls.append(kw), response)[1]))


REQUEST = LLMRequest(role="guide", system="Be a guide.", prompt="Rewrite this.", attempt="x")


def test_azure_client_request_shape():
    fake = FakeAzure()
    client = AzureOpenAIClient("my-gpt55-deployment", reasoning_effort="low", client=fake)
    assert client.complete(REQUEST) == "North leads to the Hall."
    (call,) = fake.calls
    assert call["model"] == "my-gpt55-deployment" and call["reasoning_effort"] == "low"
    assert call["messages"] == [{"role": "system", "content": "Be a guide."},
                                {"role": "user", "content": "Rewrite this."}]
    assert "max_completion_tokens" in call and "temperature" not in call and "max_tokens" not in call
    assert client.name == "azure-openai:my-gpt55-deployment:effort=low"


@pytest.mark.parametrize("fake, message", [
    (FakeAzure(finish_reason="length"), "truncated"),
    (FakeAzure(finish_reason="content_filter"), "content filter"),
    (FakeAzure(refusal="I can't help with that."), "refusal"),
    (FakeAzure(content="  "), "empty"),
])
def test_azure_client_failures_are_retryable_errors(fake, message):
    with pytest.raises(LLMError, match=message):
        AzureOpenAIClient("d", client=fake).complete(REQUEST)


def test_cli_azure_requires_deployment_names(tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for name in ("guide_system", "guide_turn", "navigator_system", "navigator_turn"):
        (prompts / f"{name}.txt").write_text("Do the thing.")
    src = tmp_path / "src.jsonl"
    main(["generate", "--n", "1", "--out", str(src)])
    with pytest.raises(SystemExit, match="deployment"):
        main(["llm-render", "--in", str(src), "--out", str(tmp_path / "o.jsonl"), "--provider", "azure-openai",
              "--prompts-dir", str(prompts)])
