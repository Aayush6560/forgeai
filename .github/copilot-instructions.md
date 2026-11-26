# Copilot instructions

- All LLM calls go through `forgeai/llm.py` only.
- All prompts live as files in `prompts/`, never inline strings in code.
- All data structures are Pydantic models from `schemas.py`; never pass raw dicts between modules.
- Every module gets pytest tests in `tests/` using a `FakeLLM` (no real model needed).
- No stage may crash the pipeline: catch errors, log them, use a deterministic fallback.
- Nothing may be hardcoded to a specific demo domain (HR, ships, etc.).
- Temperature 0 and seeded by default; type hints and docstrings everywhere.
