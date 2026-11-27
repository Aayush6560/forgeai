"""Centralized Ollama client, prompt loader, and deterministic test double."""

import hashlib
import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypeVar, cast

import httpx
from pydantic import BaseModel, ValidationError

from forgeai import config
from forgeai.config import CACHE_DIR, EMBED_MODEL, GEN_MODEL, OLLAMA_HOST

ModelT = TypeVar("ModelT", bound=BaseModel)
logger = logging.getLogger(__name__)
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
MAX_SCHEMA_RETRIES = 2


class LLMUnavailable(RuntimeError):
    """Raised when Ollama cannot provide a usable response."""


class LLMBadOutput(ValueError):
    """Raised when the model response fails the requested schema."""

    def __init__(self, message: str, raw_output: str = "") -> None:
        """Store the final invalid response for safe caller fallbacks."""
        super().__init__(message)
        self.raw_output = raw_output


class LLM:
    """Synchronous Ollama client with disk caching and usage accounting."""

    def __init__(
        self,
        *,
        host: str | None = None,
        cache_dir: str | Path | None = None,
        timeout: float | None = None,
        retries: int = 2,
        backoff_base: float = 0.5,
        use_cache: bool = True,
        client: httpx.Client | None = None,
    ) -> None:
        """Create a client; an injected HTTP client is useful for offline tests."""
        if retries < 0:
            raise ValueError("retries must be non-negative")
        selected_timeout = config.LLM_TIMEOUT if timeout is None else timeout
        if selected_timeout <= 0:
            raise ValueError("timeout must be positive")
        if backoff_base < 0:
            raise ValueError("backoff_base must be non-negative")

        self.host = (host or OLLAMA_HOST).rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
        self.timeout = selected_timeout
        self.retries = retries
        self.backoff_base = backoff_base
        self.use_cache = use_cache
        self._client = client or httpx.Client()
        self._owns_client = client is None
        self._usage = {
            "calls": 0,
            "cache_hits": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_latency_ms": 0.0,
        }

    def close(self) -> None:
        """Close the internally-created HTTP client."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "LLM":
        """Allow the client to be used as a context manager."""
        return self

    def __exit__(self, *_: object) -> None:
        """Close owned network resources on context exit."""
        self.close()

    def chat(
        self,
        messages: Sequence[Mapping[str, object]],
        model: str | None = None,
        schema: type[ModelT] | None = None,
        temperature: float = 0.0,
        seed: int = 42,
        tools: list[dict[str, object]] | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> str | ModelT | dict[str, object]:
        """Send a chat request, optionally validating output or offering tools."""
        selected_model = model or GEN_MODEL
        selected_num_ctx = config.NUM_CTX if num_ctx is None else num_ctx
        selected_num_predict = config.MAX_TOKENS if num_predict is None else num_predict
        if selected_num_ctx <= 0 or selected_num_predict <= 0:
            raise ValueError("num_ctx and num_predict must be positive")
        call_started = time.perf_counter()
        prompt_chars = sum(
            len(content)
            for message in messages
            if isinstance((content := message.get("content")), str)
        )
        logger.info(
            "LLM chat started model=%s prompt_chars=%d",
            selected_model,
            prompt_chars,
        )
        cache_path = (
            self._chat_cache_path(
                [dict(message) for message in messages],
                selected_model,
                schema,
                temperature,
                seed,
                selected_num_ctx,
                selected_num_predict,
            )
            if tools is None
            else None
        )
        if self.use_cache and cache_path is not None:
            cached = self._read_cache(cache_path)
            content = cached.get("content") if cached is not None else None
            if isinstance(content, str):
                if schema is None:
                    self._record_usage(calls=1, cache_hits=1)
                    self._log_chat_completion(
                        selected_model,
                        prompt_chars,
                        "hit",
                        call_started,
                    )
                    return content
                try:
                    parsed = schema.model_validate_json(content)
                except ValidationError:
                    logger.warning("Ignoring invalid cached response for %s", selected_model)
                else:
                    self._record_usage(calls=1, cache_hits=1)
                    self._log_chat_completion(
                        selected_model,
                        prompt_chars,
                        "hit",
                        call_started,
                    )
                    return cast(ModelT, parsed)

        current_messages = [dict(message) for message in messages]
        prompt_tokens = 0
        completion_tokens = 0
        server_latency_ms = 0.0
        has_server_latency = False
        cache_content = ""
        result: str | ModelT | dict[str, object]
        try:
            for attempt in range(MAX_SCHEMA_RETRIES + 1):
                response_content, usage = self._request_chat(
                    current_messages,
                    selected_model,
                    schema,
                    temperature,
                    seed,
                    tools,
                    selected_num_ctx,
                    selected_num_predict,
                )
                prompt_tokens += int(usage.get("prompt_tokens", 0))
                completion_tokens += int(usage.get("completion_tokens", 0))
                if "latency_ms" in usage:
                    server_latency_ms += float(usage["latency_ms"])
                    has_server_latency = True

                if schema is None:
                    if tools is not None:
                        result = (
                            response_content
                            if isinstance(response_content, dict)
                            else {"content": response_content, "tool_calls": []}
                        )
                    else:
                        result = (
                            response_content
                            if isinstance(response_content, str)
                            else str(response_content.get("content", ""))
                        )
                    cache_content = result if isinstance(result, str) else ""
                    break

                content = (
                    response_content
                    if isinstance(response_content, str)
                    else response_content.get("content")
                )
                if not isinstance(content, str):
                    raise LLMBadOutput(
                        f"Model output did not contain text for {schema.__name__}",
                        raw_output=json.dumps(response_content, ensure_ascii=False),
                    )
                cache_content = content
                try:
                    result = cast(ModelT, schema.model_validate_json(content))
                except ValidationError as error:
                    if attempt == MAX_SCHEMA_RETRIES:
                        raise LLMBadOutput(
                            f"Model output failed {schema.__name__} validation "
                            f"after {attempt + 1} attempts: {error}",
                            raw_output=content,
                        ) from error
                    repair_prompt = load_prompt(
                        "agent_repair",
                        validation_error=str(error),
                    )
                    current_messages.extend(
                        [
                            {"role": "assistant", "content": content},
                            {"role": "user", "content": repair_prompt},
                        ]
                    )
                else:
                    break

            if self.use_cache and cache_path is not None and cache_content:
                self._write_cache(cache_path, {"content": cache_content})
            return result
        finally:
            latency_ms = (
                server_latency_ms
                if has_server_latency
                else (time.perf_counter() - call_started) * 1000
            )
            self._log_chat_completion(
                selected_model,
                prompt_chars,
                "miss",
                call_started,
            )
            self._record_usage(
                calls=1,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
            )

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Create embeddings, caching each text separately on disk."""
        selected_model = model or EMBED_MODEL
        call_started = time.perf_counter()
        prompt_chars = sum(len(text) for text in texts)
        cache_hits = 0
        latency_ms = 0.0
        has_server_latency = False
        logger.info(
            "LLM embed started model=%s prompt_chars=%d",
            selected_model,
            prompt_chars,
        )
        try:
            embeddings_by_text: dict[str, list[float]] = {}
            missing: list[str] = []
            for text in texts:
                if text in embeddings_by_text:
                    continue
                cache_path = self._embedding_cache_path(selected_model, text)
                cached = self._read_cache(cache_path) if self.use_cache else None
                vector = cached.get("embedding") if cached is not None else None
                if self._is_embedding(vector):
                    embeddings_by_text[text] = [float(value) for value in vector]
                    cache_hits += 1
                elif text not in missing:
                    missing.append(text)

            if missing:
                new_embeddings, latency_ms = self._request_embed(missing, selected_model)
                has_server_latency = True
                for text, vector in zip(missing, new_embeddings):
                    embeddings_by_text[text] = vector
                    if self.use_cache:
                        self._write_cache(
                            self._embedding_cache_path(selected_model, text),
                            {"embedding": vector},
                        )

            return [embeddings_by_text[text] for text in texts]
        finally:
            total_latency = (
                latency_ms
                if has_server_latency
                else (time.perf_counter() - call_started) * 1000
                if cache_hits == 0
                else 0.0
            )
            unique_texts = len(set(texts))
            cache_status = "hit" if cache_hits == unique_texts else "miss"
            logger.info(
                "LLM embed model=%s prompt_chars=%d cache=%s elapsed_seconds=%.3f",
                selected_model,
                prompt_chars,
                cache_status,
                time.perf_counter() - call_started,
            )
            self._record_usage(
                calls=1,
                cache_hits=cache_hits,
                latency_ms=total_latency,
            )

    def usage_summary(self) -> dict[str, int | float]:
        """Return cumulative token, latency, call, and cache-hit totals."""
        return dict(self._usage)

    def _request_chat(
        self,
        messages: list[dict[str, object]],
        model: str,
        schema: type[BaseModel] | None,
        temperature: float,
        seed: int,
        tools: list[dict[str, object]] | None,
        num_ctx: int,
        num_predict: int,
    ) -> tuple[str | dict[str, object], dict[str, int | float]]:
        """Perform one Ollama chat request and return its text and usage."""
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if schema is not None:
            payload["format"] = schema.model_json_schema()
        if tools is not None:
            payload["tools"] = tools

        started = time.perf_counter()
        response = self._post("/api/chat", payload)
        response_data = self._response_json(response)
        message = response_data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if tools is not None and isinstance(message, dict):
            output: str | dict[str, object] = cast(dict[str, object], message)
        elif isinstance(content, str):
            output = content
        else:
            raise LLMUnavailable("Ollama returned a chat response without message.content")

        duration_ns = response_data.get("total_duration")
        latency_ms = (
            float(duration_ns) / 1_000_000
            if isinstance(duration_ns, (int, float))
            else (time.perf_counter() - started) * 1000
        )
        usage: dict[str, int | float] = {
            "prompt_tokens": self._nonnegative_int(response_data.get("prompt_eval_count")),
            "completion_tokens": self._nonnegative_int(response_data.get("eval_count")),
            "latency_ms": latency_ms,
        }
        return output, usage

    def _request_embed(
        self, texts: list[str], model: str
    ) -> tuple[list[list[float]], float]:
        """Perform one Ollama embedding request."""
        started = time.perf_counter()
        response = self._post("/api/embed", {"model": model, "input": texts})
        response_data = self._response_json(response)
        raw_embeddings = response_data.get("embeddings")
        if (
            not isinstance(raw_embeddings, list)
            or len(raw_embeddings) != len(texts)
            or any(not self._is_embedding(vector) for vector in raw_embeddings)
        ):
            raise LLMUnavailable("Ollama returned an invalid embedding response")

        duration_ns = response_data.get("total_duration")
        latency_ms = (
            float(duration_ns) / 1_000_000
            if isinstance(duration_ns, (int, float))
            else (time.perf_counter() - started) * 1000
        )
        vectors = [
            [float(value) for value in vector]
            for vector in raw_embeddings
            if isinstance(vector, list)
        ]
        return vectors, latency_ms

    def _post(self, endpoint: str, payload: dict[str, object]) -> httpx.Response:
        """Post JSON to Ollama, retrying transient connection failures."""
        connection_retries = 0
        read_timeout_retried = False
        while True:
            try:
                response = self._client.post(
                    f"{self.host}{endpoint}",
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                return response
            except httpx.ReadTimeout as error:
                if self.retries > 0 and not read_timeout_retried:
                    read_timeout_retried = True
                    logger.warning(
                        "Retrying Ollama %s model=%s once after read timeout: %s",
                        endpoint,
                        payload.get("model", "unknown"),
                        error,
                    )
                    time.sleep(self.backoff_base)
                    continue
                logger.warning(
                    "Ollama %s model=%s timed out after read timeout: %s",
                    endpoint,
                    payload.get("model", "unknown"),
                    error,
                )
                raise LLMUnavailable(
                    f"Ollama request to {self.host}{endpoint} timed out: {error}"
                ) from error
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                if connection_retries < self.retries:
                    logger.warning(
                        "Retrying Ollama %s model=%s after connection error "
                        "(retry %d/%d): %s",
                        endpoint,
                        payload.get("model", "unknown"),
                        connection_retries + 1,
                        self.retries,
                        error,
                    )
                    time.sleep(self.backoff_base * (2**connection_retries))
                    connection_retries += 1
                    continue
                logger.warning(
                    "Ollama %s model=%s connection failed after %d retries: %s",
                    endpoint,
                    payload.get("model", "unknown"),
                    connection_retries,
                    error,
                )
                raise LLMUnavailable(
                    f"Could not connect to Ollama at {self.host}: {error}"
                ) from error
            except httpx.TimeoutException as error:
                logger.warning(
                    "Ollama %s model=%s timed out without retry: %s",
                    endpoint,
                    payload.get("model", "unknown"),
                    error,
                )
                raise LLMUnavailable(
                    f"Ollama request to {self.host}{endpoint} timed out: {error}"
                ) from error
            except httpx.RequestError as error:
                raise LLMUnavailable(
                    f"Ollama request to {self.host}{endpoint} failed: {error}"
                ) from error
            except httpx.HTTPStatusError as error:
                raise LLMUnavailable(
                    f"Ollama returned HTTP {error.response.status_code}: "
                    f"{error.response.text}"
                ) from error

    @staticmethod
    def _response_json(response: httpx.Response) -> dict[str, object]:
        """Decode an Ollama JSON response or report a clear availability error."""
        try:
            data = response.json()
        except ValueError as error:
            raise LLMUnavailable("Ollama returned invalid JSON") from error
        if not isinstance(data, dict):
            raise LLMUnavailable("Ollama returned a non-object JSON response")
        return cast(dict[str, object], data)

    def _chat_cache_path(
        self,
        messages: list[dict[str, object]],
        model: str,
        schema: type[BaseModel] | None,
        temperature: float,
        seed: int,
        num_ctx: int,
        num_predict: int,
    ) -> Path:
        """Build a cache path from every input that affects a chat response."""
        key = {
            "model": model,
            "messages": messages,
            "schema": schema.model_json_schema() if schema is not None else None,
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        return self.cache_dir / "chat" / f"{self._digest(key)}.json"

    def _embedding_cache_path(self, model: str, text: str) -> Path:
        """Build a distinct cache path for one model and one text."""
        return self.cache_dir / "embeddings" / f"{self._digest([model, text])}.json"

    @staticmethod
    def _digest(value: object) -> str:
        """Hash a stable JSON representation for cache-key material."""
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @staticmethod
    def _is_embedding(value: object) -> bool:
        """Return whether a value has the shape of one numeric embedding."""
        return isinstance(value, list) and all(
            isinstance(item, (int, float)) for item in value
        )

    @staticmethod
    def _nonnegative_int(value: object) -> int:
        """Read a non-negative integer from optional Ollama usage metadata."""
        return value if isinstance(value, int) and value >= 0 else 0

    @staticmethod
    def _read_cache(path: Path) -> dict[str, object] | None:
        """Read a cache entry, ignoring malformed JSON with a warning."""
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed LLM cache entry at %s", path)
            return None
        return cast(dict[str, object], value) if isinstance(value, dict) else None

    @staticmethod
    def _write_cache(path: Path, value: dict[str, object]) -> None:
        """Write a cache entry atomically to avoid partial files."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        temporary_path.write_text(
            json.dumps(value, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(temporary_path, path)

    def _record_usage(
        self,
        *,
        calls: int = 0,
        cache_hits: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        """Add one call's usage to the cumulative summary."""
        self._usage["calls"] += calls
        self._usage["cache_hits"] += cache_hits
        self._usage["total_prompt_tokens"] += prompt_tokens
        self._usage["total_completion_tokens"] += completion_tokens
        self._usage["total_latency_ms"] += latency_ms

    def _log_chat_completion(
        self,
        model: str,
        prompt_chars: int,
        cache_status: str,
        call_started: float,
    ) -> None:
        """Log completion metrics for one logical chat call."""
        logger.info(
            "LLM chat model=%s prompt_chars=%d cache=%s elapsed_seconds=%.3f",
            model,
            prompt_chars,
            cache_status,
            time.perf_counter() - call_started,
        )


class FakeLLM(LLM):
    """Scripted LLM test double that never performs network requests."""

    def __init__(
        self,
        responses: Sequence[str | dict[str, object]] | Callable[..., str | dict[str, object]],
        *,
        use_cache: bool = False,
        cache_dir: str | Path | None = None,
    ) -> None:
        """Create a fake from scripted values or a call-aware response function."""
        super().__init__(cache_dir=cache_dir, use_cache=use_cache)
        self._responses = list(responses) if not callable(responses) else None
        self._response_factory = responses if callable(responses) else None
        self.calls: list[dict[str, object]] = []

    def _request_chat(
        self,
        messages: list[dict[str, object]],
        model: str,
        schema: type[BaseModel] | None,
        temperature: float,
        seed: int,
        tools: list[dict[str, object]] | None,
        num_ctx: int,
        num_predict: int,
    ) -> tuple[str | dict[str, object], dict[str, int | float]]:
        """Return the next scripted chat value and record the attempted call."""
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "model": model,
                "schema": schema,
                "temperature": temperature,
                "seed": seed,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            }
        )
        if tools is not None:
            self.calls[-1]["tools"] = tools
        if self._response_factory is not None:
            response = self._response_factory(messages, model, schema, temperature, seed)
        elif self._responses:
            response = self._responses.pop(0)
        else:
            raise LLMUnavailable("FakeLLM has no scripted response remaining")
        if tools is not None:
            if isinstance(response, dict):
                if "content" in response or "tool_calls" in response:
                    content_response: str | dict[str, object] = response
                else:
                    content_response = {
                        "content": json.dumps(response, ensure_ascii=False),
                        "tool_calls": [],
                    }
            else:
                content_response = {"content": response, "tool_calls": []}
            return content_response, {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "latency_ms": 0.0,
            }
        content = (
            json.dumps(response, ensure_ascii=False)
            if isinstance(response, dict)
            else response
        )
        return content, {"prompt_tokens": 0, "completion_tokens": 0, "latency_ms": 0.0}

    def _request_embed(
        self, texts: list[str], model: str
    ) -> tuple[list[list[float]], float]:
        """Return deterministic vectors without contacting Ollama."""
        self.calls.append({"operation": "embed", "texts": list(texts), "model": model})
        return [[0.0] for _ in texts], 0.0


def preflight(
    models: list[str],
    *,
    host: str | None = None,
    timeout: float = 10.0,
    client: httpx.Client | None = None,
) -> list[str]:
    """Return reachability and missing-model problems for the Ollama service."""
    selected_host = (host or OLLAMA_HOST).rstrip("/")
    owned_client = client is None
    http_client = client or httpx.Client(timeout=timeout)
    try:
        try:
            response = http_client.get(
                f"{selected_host}/api/tags",
                timeout=timeout,
            )
            response.raise_for_status()
        except httpx.RequestError as error:
            return [f"Ollama is unreachable at {selected_host}: {error}"]
        except httpx.HTTPStatusError as error:
            return [
                f"Ollama is unreachable at {selected_host}: "
                f"HTTP {error.response.status_code}"
            ]

        try:
            data = response.json()
        except ValueError:
            return ["Ollama returned invalid JSON from /api/tags"]
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return ["Ollama returned an invalid /api/tags response"]
        installed = {
            _normalize_model_name(item.get("name"))
            for item in data["models"]
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
        return [
            f"Model '{model}' is not installed in Ollama"
            for model in models
            if _normalize_model_name(model) not in installed
        ]
    finally:
        if owned_client:
            http_client.close()


def _normalize_model_name(model: str) -> str:
    """Treat an untagged Ollama model name as an explicit latest tag."""
    return model if ":" in model else f"{model}:latest"


def load_prompt(name: str, **variables: object) -> str:
    """Load a Markdown prompt template and substitute its named variables."""
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("Prompt name must be a simple file name without a path")
    prompt_path = PROMPTS_DIR / f"{name}.md"
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {prompt_path}")
    template = prompt_path.read_text(encoding="utf-8")
    try:
        return template.format(**variables)
    except KeyError as error:
        missing = str(error.args[0])
        raise ValueError(
            f"Missing variable '{missing}' required by prompt '{name}'"
        ) from error
