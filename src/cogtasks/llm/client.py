"""LLM clients. Generation code depends only on the LLMClient protocol, so backends can be swapped."""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class LLMError(RuntimeError):
    """A call that produced no usable text (refusal, truncation). Counted as a failed attempt and retried."""


@dataclass(frozen=True)
class LLMRequest:
    role: str  # "guide" | "navigator"
    system: str
    prompt: str  # the single user message
    attempt: str  # distinguishes retries of the same prompt (part of the cache key)
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)  # not sent to the model


class LLMClient(Protocol):
    @property
    def name(self) -> str: ...

    def complete(self, request: LLMRequest) -> str: ...


class AnthropicClient:
    """Claude via the Anthropic SDK. Credentials are resolved by the SDK (ANTHROPIC_API_KEY or an `ant auth login`
    profile). Server-side refusal fallback is on by default; `fallbacks=None` turns it off."""

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        max_tokens: int = 16000,
        fallbacks: str | None = "default",
        max_retries: int = 5,
    ):
        import anthropic  # optional dependency: pip install -e ".[anthropic]"

        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        self._client = anthropic.Anthropic(max_retries=max_retries)  # SDK retries 429/5xx/connection errors

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}:effort={self.effort}"

    def complete(self, request: LLMRequest) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
            "output_config": {"effort": self.effort},
        }
        if request.system.strip():
            kwargs["system"] = request.system
        if self.fallbacks:
            response = self._client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks=self.fallbacks, **kwargs
            )
        else:
            response = self._client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            raise LLMError(f"refusal: {getattr(response.stop_details, 'category', None)}")
        if response.stop_reason == "max_tokens":
            raise LLMError("output truncated at max_tokens")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise LLMError("empty response")
        return text


class AzureOpenAIClient:
    """OpenAI models (e.g. GPT-5.5) deployed on Azure OpenAI, via the Chat Completions API.

    `deployment` is the name of *your* Azure deployment, not the model family. Endpoint, key and API version come
    from AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY and OPENAI_API_VERSION unless passed explicitly. Reasoning
    models take `reasoning_effort` and `max_completion_tokens` (which also covers reasoning tokens) and no
    temperature.
    """

    def __init__(
        self,
        deployment: str,
        reasoning_effort: str | None = "medium",
        max_completion_tokens: int = 16000,
        api_version: str | None = None,
        azure_endpoint: str | None = None,
        api_key: str | None = None,
        system_role: str = "system",  # some setups prefer "developer" for reasoning models
        max_retries: int = 5,
        client: Any = None,  # inject a preconfigured client (e.g. Entra ID auth) or a fake in tests
    ):
        if client is None:
            from openai import AzureOpenAI  # optional dependency: pip install -e ".[azure]"

            client = AzureOpenAI(api_version=api_version, azure_endpoint=azure_endpoint, api_key=api_key,
                                 max_retries=max_retries)  # SDK retries 429/5xx/connection errors
        self._client = client
        self.deployment = deployment
        self.reasoning_effort = reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.system_role = system_role

    @property
    def name(self) -> str:
        return f"azure-openai:{self.deployment}:effort={self.reasoning_effort}"

    def complete(self, request: LLMRequest) -> str:
        messages = []
        if request.system.strip():
            messages.append({"role": self.system_role, "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        kwargs: dict[str, Any] = {
            "model": self.deployment,
            "messages": messages,
            "max_completion_tokens": self.max_completion_tokens,
        }
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        response = self._client.chat.completions.create(**kwargs)

        choice = response.choices[0]
        if choice.message.refusal:
            raise LLMError(f"refusal: {choice.message.refusal}")
        if choice.finish_reason == "content_filter":
            raise LLMError("blocked by the Azure content filter")
        if choice.finish_reason == "length":
            raise LLMError("output truncated at max_completion_tokens")
        text = (choice.message.content or "").strip()
        if not text:
            raise LLMError("empty response")
        return text


class TemplateEchoClient:
    """Dry-run client: returns the template text the request was built from. Lets the whole pipeline run (and
    every validated item pass) without API keys or finished prompts."""

    name = "template-echo"

    def complete(self, request: LLMRequest) -> str:
        return request.metadata["template_text"]


class CachedClient:
    """Wraps a client with an append-only JSONL cache keyed by (client, system, prompt, attempt), so re-running a
    build reproduces the same outputs at no cost and every raw response is kept for auditing."""

    def __init__(self, client: LLMClient, path: str | Path):
        self.client = client
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cache: dict[str, str] = {}
        self.hits = self.misses = 0
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._cache[entry["key"]] = entry["response"]

    @property
    def name(self) -> str:
        return self.client.name

    def _key(self, request: LLMRequest) -> str:
        payload = json.dumps([self.client.name, request.system, request.prompt, request.attempt])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(self, request: LLMRequest) -> str:
        key = self._key(request)
        with self._lock:
            if key in self._cache:
                self.hits += 1
                return self._cache[key]
        response = self.client.complete(request)  # outside the lock: calls run in parallel
        with self._lock:
            self.misses += 1
            self._cache[key] = response
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "client": self.client.name, "role": request.role,
                                    "attempt": request.attempt, "metadata": request.metadata,
                                    "response": response}, ensure_ascii=False) + "\n")
        return response
