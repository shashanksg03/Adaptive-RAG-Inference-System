"""
Part 2: BM25 Keyword Search
Provides term-frequency-based retrieval to complement semantic search.
"""

from typing import List, Tuple

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

from src.ingestion.document_ingester import Chunk


class BM25Index:
    """
    Wraps rank_bm25.BM25Okapi for keyword-based retrieval.

    BM25 is excellent for:
    - Exact keyword matches (names, technical terms, abbreviations)
    - Short, keyword-heavy queries
    - Cases where semantic similarity alone misses the right document
    """

    def __init__(self):
        self.chunks: List[Chunk] = []
        self._bm25 = None

    def build(self, chunks: List[Chunk]) -> None:
        """Tokenizes all chunks and builds the BM25 model."""
        if not BM25_AVAILABLE:
            print("[BM25] rank_bm25 not installed — keyword search disabled.")
            return

        self.chunks = chunks
        # BM25Okapi expects a list of token lists
        tokenized = [c.tokens for c in chunks]
        self._bm25 = BM25Okapi(tokenized)
        print(f"[BM25] Index built over {len(chunks)} chunks.")

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Chunk, float]]:
        """
        Returns top_k chunks ranked by BM25 score.

        Returns:
            List of (Chunk, score) tuples, sorted descending by score.
            Returns empty list if BM25 is unavailable.
        """
        if self._bm25 is None:
            return []

        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)          # shape: (N,)

        # Get indices sorted by score descending
        import numpy as np
        k = min(top_k, len(self.chunks))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

        results = [
            (self.chunks[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0          # filter zero-score results
        ]
        return results

    def is_available(self) -> bool:
        return self._bm25 is not None
