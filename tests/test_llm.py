"""Offline tests for the Ollama client and prompt loader."""

import importlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

import forgeai.config as config
import forgeai.llm as llm_module
from forgeai.llm import FakeLLM, LLMBadOutput, LLM, load_prompt, preflight


class Answer(BaseModel):
    """Minimal structured response used by client tests."""

    answer: str


def test_fake_llm_schema_retry_succeeds_on_second_response(tmp_path: Path) -> None:
    """A validation error is sent back to the model before a successful retry."""
    fake = FakeLLM(["not json", {"answer": "supported"}], cache_dir=tmp_path)

    answer = fake.chat([{"role": "user", "content": "Answer"}], schema=Answer)

    assert answer == Answer(answer="supported")
    assert len(fake.calls) == 2
    second_messages = fake.calls[1]["messages"]
    assert isinstance(second_messages, list)
    assert "Validation error" in second_messages[-1]["content"]


def test_fake_llm_raises_after_schema_retries_are_exhausted(tmp_path: Path) -> None:
    """Invalid structured responses exhaust the initial call and two retries."""
    fake = FakeLLM(["not json", "still not json", "also not json"], cache_dir=tmp_path)

    with pytest.raises(LLMBadOutput, match="after 3 attempts"):
        fake.chat([{"role": "user", "content": "Answer"}], schema=Answer)

    assert len(fake.calls) == 3


def make_chat_response(request: httpx.Request) -> httpx.Response:
    """Return a consistent mocked Ollama chat response."""
    return httpx.Response(
        200,
        json={
            "message": {"content": "cached response"},
            "prompt_eval_count": 7,
            "eval_count": 4,
            "total_duration": 2_500_000,
        },
        request=request,
    )


def test_chat_cache_hit_avoids_second_http_call(tmp_path: Path) -> None:
    """Identical chat inputs are served from disk after the first request."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return make_chat_response(request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        llm = LLM(cache_dir=tmp_path, client=client)
        messages = [{"role": "user", "content": "Say hello"}]

        assert llm.chat(messages) == "cached response"
        assert llm.chat(messages) == "cached response"

    assert len(requests) == 1
    assert llm.usage_summary()["calls"] == 2
    assert llm.usage_summary()["cache_hits"] == 1
    assert llm.usage_summary()["total_prompt_tokens"] == 7
    assert llm.usage_summary()["total_completion_tokens"] == 4


def test_usage_summary_tracks_ollama_tokens_and_latency(tmp_path: Path) -> None:
    """Usage values from Ollama are accumulated for each network call."""
    with httpx.Client(
        transport=httpx.MockTransport(make_chat_response)
    ) as client:
        llm = LLM(cache_dir=tmp_path, client=client, use_cache=False)
        llm.chat([{"role": "user", "content": "Say hello"}])

    summary = llm.usage_summary()
    assert summary["calls"] == 1
    assert summary["total_prompt_tokens"] == 7
    assert summary["total_completion_tokens"] == 4
    assert summary["total_latency_ms"] == pytest.approx(2.5)


def test_chat_sends_json_schema_in_ollama_format_field(tmp_path: Path) -> None:
    """Structured chat requests pass the Pydantic JSON schema to Ollama."""
    request_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_payloads.append(json.loads(request.read()))
        return httpx.Response(
            200,
            json={
                "message": {"content": '{"answer":"ok"}'},
                "prompt_eval_count": 1,
                "eval_count": 1,
                "total_duration": 1_000_000,
            },
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        llm = LLM(cache_dir=tmp_path, client=client)
        answer = llm.chat(
            [{"role": "user", "content": "Answer"}],
            schema=Answer,
        )

    assert answer == Answer(answer="ok")
    assert request_payloads[0]["format"] == Answer.model_json_schema()


def test_chat_sends_tools_and_returns_tool_calls(tmp_path: Path) -> None:
    """Tool-enabled chat forwards function definitions and preserves calls."""
    request_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        request_payloads.append(json.loads(request.read()))
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calculator",
                                "arguments": {"expression": "2 + 2"},
                            }
                        }
                    ],
                },
                "prompt_eval_count": 1,
                "eval_count": 1,
                "total_duration": 1_000_000,
            },
            request=request,
        )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate arithmetic.",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            },
        }
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        llm = LLM(cache_dir=tmp_path, client=client)
        result = llm.chat(
            [{"role": "user", "content": "Calculate 2 + 2"}],
            tools=tools,
        )

    assert request_payloads[0]["tools"] == tools
    assert isinstance(result, dict)
    assert result["tool_calls"][0]["function"]["name"] == "calculator"


def test_embed_cache_is_per_text_and_preserves_input_order(tmp_path: Path) -> None:
    """Only uncached texts are requested and output order follows the input."""
    requested_inputs: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.read())["input"]
        requested_inputs.append(texts)
        return httpx.Response(
            200,
            json={"embeddings": [[float(len(text)), 1.0] for text in texts]},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        llm = LLM(cache_dir=tmp_path, client=client)
        first = llm.embed(["a", "bb"])
        second = llm.embed(["bb", "ccc"])

    assert first == [[1.0, 1.0], [2.0, 1.0]]
    assert second == [[2.0, 1.0], [3.0, 1.0]]
    assert requested_inputs == [["a", "bb"], ["ccc"]]


def test_preflight_reports_missing_models_with_mock_transport() -> None:
    """Preflight compares requested model names with the tags endpoint."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "installed:latest"}]},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        problems = preflight(
            ["installed:latest", "missing:latest"],
            host="http://ollama.test",
            client=client,
        )

    assert problems == ["Model 'missing:latest' is not installed in Ollama"]


def test_preflight_matches_untagged_name_to_latest_tag() -> None:
    """An untagged requested model name matches Ollama's latest tag."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "nomic-embed-text:latest"}]},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        problems = preflight(
            ["nomic-embed-text"],
            host="http://ollama.test",
            client=client,
        )

    assert problems == []


def test_preflight_matches_explicit_model_tag_exactly() -> None:
    """An explicitly tagged requested name matches the same installed tag."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:7b-instruct"}]},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        problems = preflight(
            ["qwen2.5:7b-instruct"],
            host="http://ollama.test",
            client=client,
        )

    assert problems == []


def test_preflight_reports_different_explicit_tag_as_missing() -> None:
    """Explicit model tags remain distinct from other installed tags."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "llama3.1:8b"}]},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        problems = preflight(
            ["llama3.1:70b"],
            host="http://ollama.test",
            client=client,
        )

    assert problems == ["Model 'llama3.1:70b' is not installed in Ollama"]


def test_load_prompt_fails_with_clear_missing_variable_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing template substitutions identify the absent variable."""
    (tmp_path / "needs-input.md").write_text("Hello {audience}", encoding="utf-8")
    monkeypatch.setattr(llm_module, "PROMPTS_DIR", tmp_path)

    with pytest.raises(ValueError, match="Missing variable 'audience'"):
        load_prompt("needs-input")


def test_config_values_are_overridden_by_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All model defaults and the Ollama host are environment configurable."""
    with monkeypatch.context() as environment:
        environment.setenv("FORGE_GEN_MODEL", "generator-test")
        environment.setenv("FORGE_JUDGE_MODEL", "judge-test")
        environment.setenv("FORGE_EMBED_MODEL", "embedding-test")
        environment.setenv("OLLAMA_HOST", "http://ollama.test/")
        importlib.reload(config)

        assert config.GEN_MODEL == "generator-test"
        assert config.JUDGE_MODEL == "judge-test"
        assert config.EMBED_MODEL == "embedding-test"
        assert config.OLLAMA_HOST == "http://ollama.test"

    importlib.reload(config)


def test_config_has_required_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configuration uses the specified local model and host defaults."""
    with monkeypatch.context() as environment:
        for key in (
            "FORGE_GEN_MODEL",
            "FORGE_JUDGE_MODEL",
            "FORGE_EMBED_MODEL",
            "OLLAMA_HOST",
        ):
            environment.delenv(key, raising=False)
        importlib.reload(config)

        assert config.GEN_MODEL == "qwen2.5:7b-instruct"
        assert config.JUDGE_MODEL == "llama3.1:8b"
        assert config.EMBED_MODEL == "nomic-embed-text"
        assert config.OLLAMA_HOST == "http://localhost:11434"

    importlib.reload(config)


def test_fake_llm_callable_receives_each_attempt_without_network() -> None:
    """Callable fakes receive parameters and record their call details."""
    def scripted_response(
        messages: list[dict[str, str]],
        model: str,
        schema: type[BaseModel] | None,
        temperature: float,
        seed: int,
    ) -> str:
        return (
            f"{messages[-1]['content']}:{model}:{schema is None}:"
            f"{temperature}:{seed}"
        )

    fake = FakeLLM(scripted_response)

    result = fake.chat(
        [{"role": "user", "content": "Question"}],
        model="scripted-model",
        temperature=0.25,
        seed=17,
    )

    assert result == "Question:scripted-model:True:0.25:17"
    assert fake.calls[0]["model"] == "scripted-model"
    assert fake.calls[0]["temperature"] == 0.25
    assert fake.calls[0]["seed"] == 17
