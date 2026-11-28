"""Offline tests for the authenticated FastAPI service."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from forgeai.api import app, get_runner
from forgeai.llm import LLMUnavailable
from forgeai.schemas import AgentAnswer


class StubRunner:
    """Return a fixed answer or simulate an unavailable model backend."""

    agent_def = type("AgentDefinition", (), {"name": "test-agent"})()

    def run(self, question: str) -> AgentAnswer:
        """Answer test questions without performing network requests."""
        if question == "backend failure":
            raise LLMUnavailable("Ollama backend unavailable")
        return AgentAnswer(
            answer=f"Answer: {question}",
            citations=["chunk-1"],
            refused=False,
            retrieved_chunk_ids=["chunk-1"],
            tool_calls=[],
            raw="stub response",
        )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """Inject a no-network runner and configured API token for each test."""
    monkeypatch.setenv("FORGE_API_TOKEN", "test-token")
    app.dependency_overrides[get_runner] = lambda: StubRunner()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_does_not_require_authorization(client: TestClient) -> None:
    """Health reports the active agent without a bearer token."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "agent": "test-agent"}


def test_chat_without_token_is_unauthorized(client: TestClient) -> None:
    """Chat requires an Authorization header."""
    response = client.post("/chat", json={"question": "hello"})

    assert response.status_code == 401


def test_chat_with_wrong_token_is_unauthorized(client: TestClient) -> None:
    """Chat rejects tokens that do not match the configured secret."""
    response = client.post(
        "/chat",
        json={"question": "hello"},
        headers={"Authorization": "Bearer wrong-token"},
    )

    assert response.status_code == 401


def test_chat_with_valid_token_returns_answer(client: TestClient) -> None:
    """Chat returns the serialized answer from the injected runner."""
    response = client.post(
        "/chat",
        json={"question": "hello"},
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Answer: hello"


def test_chat_rejects_empty_question(client: TestClient) -> None:
    """A question must contain between one and two thousand nonblank characters."""
    response = client.post(
        "/chat",
        json={"question": ""},
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 422


def test_chat_reports_backend_failure_as_service_unavailable(
    client: TestClient,
) -> None:
    """Backend errors produce a clear 503 response without traceback details."""
    response = client.post(
        "/chat",
        json={"question": "backend failure"},
        headers={"Authorization": "Bearer test-token"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Ollama model backend is unavailable."
    }
