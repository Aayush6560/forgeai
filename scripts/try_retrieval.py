"""Build a local hybrid index and try a vacation-policy query."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from forgeai.ingest import HybridIndex, chunk_documents, load_folder
from forgeai.llm import LLM


def main() -> None:
    """Load scratch documents, retrieve relevant chunks, and print results."""
    data_path = PROJECT_ROOT / "data" / "scratch"
    documents = load_folder(data_path)
    chunks = chunk_documents(documents)

    if not chunks:
        print(f"No chunks found in {data_path}")
        return

    with LLM() as llm:
        index = HybridIndex(chunks, llm)
        queries = [
            "how many vacation days do I get?",
            "premium economy",
            "what is the capital of France?",
        ]
        results_by_query = [
            (query, index.search(query, top_k=3)) for query in queries
        ]

    for query, results in results_by_query:
        print(f"\nQuery: {query}")
        for result in results:
            print(
                f"Relevance: {result.relevance:.3f} | "
                f"Dense: {result.dense_sim:.3f} | "
                f"BM25: {result.bm25_raw:.3f} | "
                f"Chunk ID: {result.chunk.id}"
            )
            print(result.chunk.text)


if __name__ == "__main__":
    main()
