"""Make every test independent of FORGE_* / OLLAMA_* variables set in the developer's shell."""
import pytest

FORGE_ENV_VARS = [
    "FORGE_MAX_TOKENS", "FORGE_NUM_CTX", "FORGE_LLM_TIMEOUT", "FORGE_GEN_MODEL",
    "FORGE_JUDGE_MODEL", "FORGE_EMBED_MODEL", "FORGE_VERIFY_MODEL", "FORGE_CACHE_DIR", "OLLAMA_HOST",
]


@pytest.fixture(autouse=True)
def _clean_forge_env(monkeypatch):
    for name in FORGE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)