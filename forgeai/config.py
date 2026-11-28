"""Environment-backed defaults for local model and cache configuration."""

import os
from pathlib import Path

GEN_MODEL = os.getenv("FORGE_GEN_MODEL") or "qwen2.5:7b-instruct"
VERIFY_MODEL = os.getenv("FORGE_VERIFY_MODEL") or GEN_MODEL
JUDGE_MODEL = os.getenv("FORGE_JUDGE_MODEL") or "llama3.1:8b"
EMBED_MODEL = os.getenv("FORGE_EMBED_MODEL") or "nomic-embed-text"
OLLAMA_HOST = (os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
CACHE_DIR = Path(".cache")


def _positive_float(name: str, default: float) -> float:
    """Read a positive floating-point setting from the environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive number") from error
    if value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return value


def _positive_int(name: str, default: int) -> int:
    """Read a positive integer setting from the environment."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


LLM_TIMEOUT = _positive_float("FORGE_LLM_TIMEOUT", 600.0)
NUM_CTX = _positive_int("FORGE_NUM_CTX", 4096)
MAX_TOKENS = _positive_int("FORGE_MAX_TOKENS", 700)

