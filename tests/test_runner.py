"""Offline tests for grounded agent orchestration."""

from pathlib import Path

import pytest

import forgeai.runner as runner_module
from forgeai.llm import FakeLLM
from forgeai.runner import AgentRunner
from forgeai.schemas import (
    AgentAnswer,
    AgentDef,
    OutputContract,
    RetrievalConfig,
    SystemPrompt,
    ToolSpec,
)


class RunnerFakeLLM(FakeLLM):
    """Fake chat model with deterministic zero vectors for retrieval."""

    def __init__(self, responses: list[str | dict[str, object]]) -> None:
        super().__init__(responses)
        self.embedding_inputs: list[str] = []

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        self.embedding_inputs.extend(texts)
        return [[0.0, 0.0] for _ in texts]


def make_agent(
    docs_path: Path,
    *,
    min_score: float = 0.0,
    query_rewrite: bool = False,
    tool_names: list[str] | None = None,
) -> AgentDef:
    """Create a valid agent definition for runner tests."""
    return AgentDef(
        name="test-agent",
        model="fake-model",
        doc_path=str(docs_path),
        system_prompt=SystemPrompt(
            role="Policy assistant",
            rules=["Use source evidence"],
            tone="clear",
            refusal_template="I cannot answer from the available sources.",
            must_refuse=[],
        ),
        retrieval=RetrievalConfig(
            chunk_size=200,
            chunk_overlap=20,
            top_k=3,
            hybrid_alpha=0.5,
            min_score=min_score,
            query_rewrite=query_rewrite,
        ),
        tools=[
            ToolSpec(name=name, why="Test tool")
            for name in (tool_names or [])
        ],
        output_contract=OutputContract(
            format="JSON",
            fields=["answer", "citations", "refused"],
            max_words=100,
        ),
    )


def make_docs(tmp_path: Path) -> Path:
    """Create a small source folder with one policy document."""
    docs_path = tmp_path / "docs"
    docs_path.mkdir()
    (docs_path / "policy.md").write_text(
        "# Leave Policy\nAnnual vacation days are 24.",
        encoding="utf-8",
    )
    return docs_path


def response(answer: str, citations: list[str] | None = None) -> dict[str, object]:
    """Build a scripted JSON answer."""
    return {
        "answer": answer,
        "citations": citations or [],
        "refused": False,
    }


def calculator_call(expression: str) -> dict[str, object]:
    """Build an Ollama-shaped calculator function call."""
    return {
        "content": "",
        "tool_calls": [
            {
                "function": {
                    "name": "calculator",
                    "arguments": {"expression": expression},
                }
            }
        ],
    }


def test_low_relevance_refuses_without_chat_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieval refusal happens before any model chat request."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM([response("should not be used")])
    runner = AgentRunner(make_agent(docs_path, min_score=0.2), llm)

    answer = runner.run("What is the capital of France?")

    assert answer.refused is True
    assert answer.answer == "I cannot answer from the available sources."
    assert answer.citations == []
    assert "auto-citation fallback" not in answer.raw
    assert not [call for call in llm.calls if "messages" in call]


def test_citations_to_unretrieved_chunks_are_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only citations corresponding to retrieved chunks survive post-checks."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM(
        [response("There are 24 days.", ["policy.md#1", "unknown#9"])]
    )
    runner = AgentRunner(make_agent(docs_path), llm)

    answer = runner.run("How many vacation days?")

    assert answer.refused is False
    assert answer.citations == ["policy.md#1"]
    assert "Removed citations" in answer.raw


def test_invalid_json_retries_then_falls_back_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid structured output is retried and returned as a safe fallback."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM(["not json", "still not json", "final invalid text"])
    runner = AgentRunner(make_agent(docs_path), llm)

    answer = runner.run("How many vacation days?")

    assert answer.refused is False
    assert answer.answer == "final invalid text"
    assert "validation note" in answer.raw
    assert answer.citations == ["policy.md#1"]
    assert "auto-citation fallback" in answer.raw
    assert len([call for call in llm.calls if "messages" in call]) == 4


def test_missing_valid_citation_retries_and_uses_model_citation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A citation-free answer is retried and accepts a valid cited response."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM(
        [
            response("Initial answer.", ["not-retrieved#1"]),
            response("Corrected answer.", ["policy.md#1"]),
        ]
    )
    runner = AgentRunner(make_agent(docs_path), llm)

    answer = runner.run("How many vacation days?")

    assert answer.answer == "Corrected answer."
    assert answer.citations == ["policy.md#1"]
    chat_calls = [call for call in llm.calls if "messages" in call]
    assert len(chat_calls) == 2
    retry_messages = chat_calls[1]["messages"]
    assert str(retry_messages[-1]["content"]).strip() == (
        "Your answer must cite at least one chunk id from the context, "
        "in the citations field"
    )


def test_missing_citation_uses_highest_relevance_chunk_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After one unsuccessful retry, a qualifying retrieved chunk is cited."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM(
        [
            response("Initial answer."),
            response("Still no citation."),
        ]
    )
    runner = AgentRunner(make_agent(docs_path, min_score=0.05), llm)

    answer = runner.run("How many vacation days?")

    assert answer.citations == ["policy.md#1"]
    assert "auto-citation fallback" in answer.raw


def test_no_qualifying_chunk_does_not_invent_a_citation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retrieval refusal remains citation-free when all scores are too low."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM([response("Should not be used.")])
    runner = AgentRunner(make_agent(docs_path, min_score=0.2), llm)

    answer = runner.run("What is the capital of France?")

    assert answer.refused is True
    assert answer.citations == []
    assert "auto-citation fallback" not in answer.raw
    assert not [call for call in llm.calls if "messages" in call]


def test_tool_loop_stops_after_three_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No more than three tools execute before a final model response."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM(
        [
            calculator_call("1 + 1"),
            calculator_call("2 + 2"),
            calculator_call("3 + 3"),
            response("Calculated.", ["policy.md#1"]),
        ]
    )
    runner = AgentRunner(
        make_agent(docs_path, tool_names=["calculator"]),
        llm,
    )

    answer = runner.run("Calculate 2 + 2 from this policy context.")

    assert isinstance(answer, AgentAnswer)
    assert len(answer.tool_calls) == 3
    assert all(" -> " in call for call in answer.tool_calls)
    assert len([call for call in llm.calls if "tools" in call]) == 3


def test_tool_error_is_fed_back_and_does_not_crash_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tool error is visible to the model, which can retry successfully."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM(
        [
            calculator_call("1 / 0"),
            calculator_call("2 + 2"),
            response("The calculation is 4.", ["policy.md#1"]),
        ]
    )
    runner = AgentRunner(
        make_agent(docs_path, tool_names=["calculator"]),
        llm,
    )

    answer = runner.run("Calculate 2 + 2.")

    assert answer.refused is False
    assert len(answer.tool_calls) == 2
    assert "ERROR:" in answer.tool_calls[0]
    second_messages = [
        call["messages"]
        for call in llm.calls
        if "tools" in call
    ][1]
    assert any(
        message.get("role") == "tool" and "ERROR:" in str(message.get("content"))
        for message in second_messages
    )


def test_index_cache_reuses_embeddings_for_second_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second runner with identical content loads the existing index."""
    docs_path = make_docs(tmp_path)
    monkeypatch.setattr(runner_module, "CACHE_DIR", tmp_path / "cache")
    llm = RunnerFakeLLM([])
    agent = make_agent(docs_path)

    first = AgentRunner(agent, llm)
    first_embedding_count = len(llm.embedding_inputs)
    second = AgentRunner(agent, llm)

    assert first.index_path == second.index_path
    assert len(llm.embedding_inputs) == first_embedding_count
