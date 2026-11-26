"""Environment-backed defaults for local model and cache configuration."""

import os
from pathlib import Path

GEN_MODEL = os.getenv("FORGE_GEN_MODEL") or "qwen2.5:7b-instruct"
JUDGE_MODEL = os.getenv("FORGE_JUDGE_MODEL") or "llama3.1:8b"
EMBED_MODEL = os.getenv("FORGE_EMBED_MODEL") or "nomic-embed-text"
OLLAMA_HOST = (os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
CACHE_DIR = Path(".cache")
