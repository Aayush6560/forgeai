import os

import pytest


@pytest.fixture(autouse=True)
def _clean_forge_env(monkeypatch):
    """Stop FORGE_* / OLLAMA_HOST variables from your shell leaking into tests."""
    for key in list(os.environ):
        if key.startswith("FORGE_") or key == "OLLAMA_HOST":
            monkeypatch.delenv(key, raising=False)