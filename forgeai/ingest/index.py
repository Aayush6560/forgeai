"""BM25 and dense-vector search with weighted reciprocal rank fusion."""

import hashlib
import json
import logging
import re
from collections import Counter
from math import log
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from forgeai.ingest.chunker import Chunk
from forgeai.llm import LLM

logger = logging.getLogger(__name__)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
EXACT_MATCH_BONUS = 0.05
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
        "by", "can", "could", "did", "do", "does", "for", "from", "get",
        "had", "has", "have", "he", "her", "here", "hers", "him", "his",
        "how", "i", "if", "in", "into", "is", "it", "its", "me", "more",
        "many", "most", "my", "no", "not", "of", "on", "or", "our", "ours", "she",
        "should", "so", "than", "that", "the", "their", "them", "there",
        "these", "they", "this", "those", "to", "too", "up", "us", "was",
        "we", "were", "what", "when", "where", "which", "who", "why", "will",
        "with", "would", "you", "your",
    }
)


class ScoredChunk(BaseModel):
    """A search result with ranking, absolute relevance, and raw retrieval signals."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunk: Chunk
    score: float = Field(ge=0.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    dense_sim: float = Field(ge=0.0, le=1.0)
    bm25_raw: float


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
        self._bm25 = _PositiveIdfBM25(self._tokens)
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
        instance._bm25 = _PositiveIdfBM25(instance._tokens)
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
        """Return fused-ranked chunks whose absolute relevance meets the threshold."""
        if top_k <= 0 or not self.chunks:
            return []

        query_tokens = _tokenize(query)
        bm25_scores = self._bm25.get_scores(query_tokens)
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
        query_terms = set(query_tokens).difference(STOPWORDS)
        dense_similarities = np.clip(dense_scores, 0.0, 1.0)
        relevances = [
            min(
                1.0,
                float(dense_similarities[index])
                + (
                    EXACT_MATCH_BONUS
                    if query_terms.intersection(self._tokens[index])
                    else 0.0
                ),
            )
            for index in range(len(self.chunks))
        ]
        return [
            ScoredChunk(
                chunk=self.chunks[index],
                score=float(fused_scores[index]),
                relevance=relevances[index],
                dense_sim=float(dense_similarities[index]),
                bm25_raw=float(bm25_scores[index]),
            )
            for index in ordered
            if relevances[index] >= min_score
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
    """Lowercase alphanumeric terms and strip punctuation from text."""
    return [token.casefold() for token in TOKEN_PATTERN.findall(text)]


class _PositiveIdfBM25:
    """Minimal BM25 scorer whose inverse document frequency is always positive."""

    def __init__(
        self,
        documents: list[list[str]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Precompute document term frequencies and positive IDF values."""
        self.documents = documents
        self.term_frequencies = [Counter(document) for document in documents]
        self.document_lengths = [len(document) for document in documents]
        self.document_count = len(documents)
        self.average_length = (
            sum(self.document_lengths) / self.document_count
            if self.document_count
            else 0.0
        )
        self.k1 = k1
        self.b = b

        document_frequencies: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            document_frequencies.update(frequencies.keys())
        self.idf = {
            term: log(
                1.0
                + (self.document_count - frequency + 0.5)
                / (frequency + 0.5)
            )
            for term, frequency in document_frequencies.items()
        }

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        """Return BM25 scores using positive IDF for every observed term."""
        scores = np.zeros(self.document_count, dtype=float)
        if not self.average_length:
            return scores
        for term in query_tokens:
            term_idf = self.idf.get(term, 0.0)
            if not term_idf:
                continue
            for index, frequencies in enumerate(self.term_frequencies):
                term_frequency = frequencies.get(term, 0)
                if not term_frequency:
                    continue
                length_normalization = self.k1 * (
                    1.0
                    - self.b
                    + self.b * self.document_lengths[index] / self.average_length
                )
                scores[index] += (
                    term_idf
                    * term_frequency
                    * (self.k1 + 1.0)
                    / (term_frequency + length_normalization)
                )
        return scores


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
