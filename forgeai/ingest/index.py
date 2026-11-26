"""BM25 and dense-vector search with weighted reciprocal rank fusion."""

import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from rank_bm25 import BM25Okapi

from forgeai.ingest.chunker import Chunk
from forgeai.llm import LLM

logger = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", re.IGNORECASE)


class ScoredChunk(BaseModel):
    """A search result containing its source chunk and normalized score."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunk: Chunk
    score: float = Field(ge=0.0, le=1.0)


class HybridIndex:
    """In-memory hybrid search index with portable on-disk persistence."""

    def __init__(
        self,
        chunks: list[Chunk],
        llm: LLM,
        hybrid_alpha: float = 0.5,
        batch_size: int = 64,
    ) -> None:
        """Build lexical and dense indexes, batching all document embeddings."""
        self._validate_alpha(hybrid_alpha)
        if batch_size < 1:
            raise ValueError("batch_size must be at least one")
        self.chunks = list(chunks)
        self.llm = llm
        self.hybrid_alpha = hybrid_alpha
        self._tokens = [_tokenize(chunk.text) for chunk in self.chunks]
        self._bm25 = _build_bm25(self._tokens)
        self._embeddings = self._embed_documents(batch_size)

    @classmethod
    def _from_saved(
        cls,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        llm: LLM,
        hybrid_alpha: float,
    ) -> "HybridIndex":
        """Reconstruct an index while reusing its saved document vectors."""
        instance = cls.__new__(cls)
        instance._validate_alpha(hybrid_alpha)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("Saved index has inconsistent embedding dimensions")
        instance.chunks = chunks
        instance.llm = llm
        instance.hybrid_alpha = hybrid_alpha
        instance._tokens = [_tokenize(chunk.text) for chunk in chunks]
        instance._bm25 = _build_bm25(instance._tokens)
        instance._embeddings = embeddings.astype(float, copy=False)
        return instance

    @staticmethod
    def _validate_alpha(alpha: float) -> None:
        """Require fusion weight to be within its defined range."""
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("hybrid_alpha must be between 0 and 1")

    def _embed_documents(self, batch_size: int) -> np.ndarray:
        """Embed all chunks in bounded batches, falling back deterministically."""
        vectors: list[list[float]] = []
        try:
            for start in range(0, len(self.chunks), batch_size):
                batch = self.chunks[start : start + batch_size]
                vectors.extend(self.llm.embed([chunk.text for chunk in batch]))
            if len(vectors) != len(self.chunks):
                raise ValueError("Embedding response count did not match chunk count")
            return _embedding_matrix(vectors)
        except Exception:
            logger.exception("Could not embed index chunks; using deterministic vectors")
            return _embedding_matrix(
                [_fallback_embedding(chunk.text) for chunk in self.chunks]
            )

    def search(
        self,
        query: str,
        top_k: int,
        min_score: float = 0.0,
    ) -> list[ScoredChunk]:
        """Return the highest-ranked chunks whose fused scores meet the threshold."""
        if top_k <= 0 or not self.chunks:
            return []

        bm25_scores = np.asarray(self._bm25.get_scores(_tokenize(query)), dtype=float)
        query_vector = self._embed_query(query)
        dense_scores = _cosine_scores(self._embeddings, query_vector)
        bm25_ranks = _rank_by_index(bm25_scores)
        dense_ranks = _rank_by_index(dense_scores)

        fused_scores = [
            (1.0 - self.hybrid_alpha) / bm25_ranks[index]
            + self.hybrid_alpha / dense_ranks[index]
            for index in range(len(self.chunks))
        ]
        ordered = sorted(
            range(len(self.chunks)),
            key=lambda index: (-fused_scores[index], index),
        )
        return [
            ScoredChunk(chunk=self.chunks[index], score=float(fused_scores[index]))
            for index in ordered
            if fused_scores[index] >= min_score
        ][:top_k]

    def _embed_query(self, query: str) -> np.ndarray:
        """Embed a query or use the same deterministic fallback as index creation."""
        try:
            vectors = self.llm.embed([query])
            if len(vectors) != 1:
                raise ValueError("Embedding response count did not match query count")
            vector = np.asarray(vectors[0], dtype=float)
            if vector.ndim != 1 or vector.size != self._embeddings.shape[1]:
                raise ValueError("Query embedding dimension did not match index")
            return vector
        except Exception:
            logger.exception("Could not embed search query; using deterministic vector")
            vector = np.asarray(_fallback_embedding(query), dtype=float)
            if vector.size != self._embeddings.shape[1]:
                return np.zeros(self._embeddings.shape[1], dtype=float)
            return vector

    def save(self, directory: str | Path) -> None:
        """Persist source chunks, fusion settings, and vectors without recomputing."""
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        metadata_path = output / "index.json"
        embeddings_path = output / "embeddings.npy"
        metadata_path.write_text(
            json.dumps(
                {
                    "hybrid_alpha": self.hybrid_alpha,
                    "chunks": [chunk.model_dump(mode="json") for chunk in self.chunks],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )
        with embeddings_path.open("wb") as file:
            np.save(file, self._embeddings, allow_pickle=False)

    @classmethod
    def load(cls, directory: str | Path, llm: LLM) -> "HybridIndex":
        """Load an index and reuse saved chunk embeddings."""
        source = Path(directory)
        metadata = json.loads((source / "index.json").read_text(encoding="utf-8"))
        chunks = [Chunk.model_validate(item) for item in metadata["chunks"]]
        with (source / "embeddings.npy").open("rb") as file:
            embeddings = np.load(file, allow_pickle=False)
        return cls._from_saved(
            chunks=chunks,
            embeddings=embeddings,
            llm=llm,
            hybrid_alpha=float(metadata["hybrid_alpha"]),
        )


def _tokenize(text: str) -> list[str]:
    """Tokenize terms for BM25 while retaining part-number punctuation."""
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _build_bm25(tokens: list[list[str]]) -> BM25Okapi:
    """Create BM25 safely, including for an empty chunk collection."""
    return BM25Okapi(
        [token_list or ["__empty__"] for token_list in tokens] or [["__empty__"]]
    )


def _embedding_matrix(vectors: list[list[float]]) -> np.ndarray:
    """Convert vectors into a consistently shaped floating-point matrix."""
    if not vectors:
        return np.empty((0, 0), dtype=float)
    dimensions = {len(vector) for vector in vectors}
    if len(dimensions) != 1:
        raise ValueError("Embedding vectors have inconsistent dimensions")
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("Embedding vectors must contain finite numeric values")
    return matrix


def _cosine_scores(embeddings: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Calculate cosine similarities, assigning zero to zero-norm vectors."""
    if embeddings.size == 0:
        return np.zeros(embeddings.shape[0], dtype=float)
    norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query)
    dot_products = embeddings @ query
    return np.divide(
        dot_products,
        norms,
        out=np.zeros_like(dot_products, dtype=float),
        where=norms > 0,
    )


def _rank_by_index(scores: np.ndarray) -> list[int]:
    """Return each item's one-based stable rank, with larger scores first."""
    ordered = sorted(
        enumerate(scores.tolist()),
        key=lambda item: (-item[1], item[0]),
    )
    ranks = [0] * len(ordered)
    for rank, (index, _) in enumerate(ordered, start=1):
        ranks[index] = rank
    return ranks


def _fallback_embedding(text: str, dimensions: int = 256) -> list[float]:
    """Produce a deterministic hashed bag-of-words vector without a model."""
    vector = [0.0] * dimensions
    for token in _tokenize(text):
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        vector[index] += 1.0
    return vector
