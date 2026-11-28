"""Minimal authenticated HTTP API for a configured ForgeAI agent."""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Protocol

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

from forgeai.llm import LLM, LLMUnavailable
from forgeai.runner import AgentRunner
from forgeai.schemas import AgentAnswer, AgentDef, load_yaml

logger = logging.getLogger(__name__)
DEFAULT_AGENT_PATH = "runs/demo_ship_spares/agent_v0.yaml"


class ChatRequest(BaseModel):
    """Validated request body for one agent question."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only questions without changing submitted wording."""
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class Runner(Protocol):
    """The subset of AgentRunner required by the API."""

    agent_def: AgentDef

    def run(self, question: str) -> AgentAnswer:
        """Return an answer to a user question."""


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load one agent runner at startup and close its LLM client at shutdown."""
    application.state.runner = None
    application.state.llm = None
    if get_runner not in application.dependency_overrides:
        agent_path = Path(
            os.getenv("FORGE_AGENT_PATH", DEFAULT_AGENT_PATH)
        ).expanduser()
        docs_path = os.getenv("FORGE_DOCS_PATH")
        agent_def = load_yaml(agent_path, AgentDef)
        llm = LLM()
        application.state.llm = llm
        application.state.runner = AgentRunner(
            agent_def,
            llm,
            docs_path=docs_path,
            agent_yaml_path=agent_path,
        )
    try:
        yield
    finally:
        llm = application.state.llm
        if isinstance(llm, LLM):
            llm.close()


app = FastAPI(title="ForgeAI API", lifespan=lifespan)


def get_runner(request: Request) -> Runner:
    """Provide the startup-loaded runner; override this dependency in tests."""
    runner = request.app.state.runner
    if runner is None:
        raise HTTPException(
            status_code=503,
            detail="Agent runner is not available.",
        )
    return runner


def require_api_token(
    authorization: Annotated[str | None, Header()] = None,
) -> None:
    """Require a constant-time-checked Bearer token from the environment."""
    expected = os.getenv("FORGE_API_TOKEN")
    if not expected:
        raise HTTPException(
            status_code=503,
            detail="FORGE_API_TOKEN is not configured.",
        )
    scheme, separator, supplied = (authorization or "").partition(" ")
    if (
        not separator
        or scheme.casefold() != "bearer"
        or not supplied
        or not secrets.compare_digest(
            supplied.encode("utf-8"),
            expected.encode("utf-8"),
        )
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token.")


@app.get("/health")
def health(runner: Annotated[Runner, Depends(get_runner)]) -> dict[str, str]:
    """Report service health and the loaded agent name without authentication."""
    return {"status": "ok", "agent": runner.agent_def.name}


@app.post("/chat")
def chat(
    payload: ChatRequest,
    _authorized: Annotated[None, Depends(require_api_token)],
    runner: Annotated[Runner, Depends(get_runner)],
) -> dict[str, object]:
    """Run one validated question and return the serialized AgentAnswer."""
    try:
        answer = runner.run(payload.question)
    except (LLMUnavailable, httpx.RequestError):
        logger.warning("Ollama backend is unavailable while answering a question")
        raise HTTPException(
            status_code=503,
            detail="Ollama model backend is unavailable.",
        ) from None

    if _answer_reports_backend_failure(answer):
        logger.warning("AgentRunner reported an unavailable Ollama backend")
        raise HTTPException(
            status_code=503,
            detail="Ollama model backend is unavailable.",
        )
    return answer.model_dump(mode="json")


def _answer_reports_backend_failure(answer: AgentAnswer) -> bool:
    """Recognize backend errors converted to safe refusal answers by AgentRunner."""
    raw = answer.raw.casefold()
    return raw.startswith("error:") and any(
        marker in raw
        for marker in (
            "ollama",
            "connecterror",
            "connecttimeout",
            "connection refused",
            "timed out",
        )
    )
