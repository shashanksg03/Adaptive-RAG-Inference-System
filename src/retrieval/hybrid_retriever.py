"""
Part 2: Hybrid Retriever
Combines vector search + BM25 keyword search, then re-ranks results.
"""

import time
from dataclasses import dataclass
from typing import List, Tuple, Dict

from src.ingestion.document_ingester import Chunk
from src.retrieval.vector_index import VectorIndex
from src.retrieval.bm25_index import BM25Index


@dataclass
class RetrievalResult:
    """A single retrieved chunk with its combined relevance score."""
    chunk: Chunk
    vector_score: float = 0.0
    bm25_score: float = 0.0
    combined_score: float = 0.0
    rank: int = 0


class HybridRetriever:
    """
    Fuses results from FAISS (semantic) and BM25 (keyword) search using
    Reciprocal Rank Fusion (RRF), then optionally re-ranks using a
    simple cross-encoder heuristic.

    Design decisions:
    - RRF is used instead of score normalization because BM25 and cosine
      scores live in very different ranges. RRF only uses ranks, making
      it scale-independent.
    - Alpha parameter lets callers bias toward vector or keyword results.
    - Re-ranking uses query-term overlap as a fast proxy for a cross-encoder.
    """

    # RRF constant — 60 is the standard choice from the original paper
    RRF_K = 60

    def __init__(
        self,
        vector_index: VectorIndex,
        bm25_index: BM25Index,
        alpha: float = 0.7,          # weight for vector vs BM25 in RRF blending
    ):
        """
        Args:
            vector_index: Built VectorIndex instance.
            bm25_index:   Built BM25Index instance.
            alpha:        How much to weight vector results vs BM25 (0–1).
                          alpha=1.0 → pure vector; alpha=0.0 → pure BM25.
        """
        self.vector_index = vector_index
        self.bm25_index = bm25_index
        self.alpha = alpha
        self._last_retrieval_time: float = 0.0

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        use_reranking: bool = True,
        strategy: str = "hybrid",   # "hybrid" | "vector" | "bm25"
    ) -> List[RetrievalResult]:
        """
        Main retrieval entry point.

        Args:
            query:         User query string.
            top_k:         Number of results to return.
            use_reranking: Whether to apply re-ranking after fusion.
            strategy:      Which retrieval method to use.

        Returns:
            List of RetrievalResult objects, best first.
        """
        t0 = time.perf_counter()

        # Fetch more candidates than needed, then prune after fusion/reranking
        fetch_k = min(top_k * 3, len(self.vector_index.chunks))

        if strategy == "vector":
            results = self._vector_only(query, top_k)
        elif strategy == "bm25":
            results = self._bm25_only(query, top_k)
        else:
            results = self._hybrid(query, fetch_k, top_k)

        if use_reranking and len(results) > top_k:
            results = self._rerank(query, results, top_k)
        else:
            results = results[:top_k]

        # Assign final ranks
        for i, r in enumerate(results):
            r.rank = i + 1

        self._last_retrieval_time = time.perf_counter() - t0
        return results

    def get_last_retrieval_time(self) -> float:
        return self._last_retrieval_time

    # ------------------------------------------------------------------ #
    #  Retrieval strategies                                                #
    # ------------------------------------------------------------------ #

    def _vector_only(self, query: str, top_k: int) -> List[RetrievalResult]:
        hits = self.vector_index.search(query, top_k)
        return [
            RetrievalResult(chunk=c, vector_score=s, combined_score=s)
            for c, s in hits
        ]

    def _bm25_only(self, query: str, top_k: int) -> List[RetrievalResult]:
        hits = self.bm25_index.search(query, top_k)
        if not hits:
            return self._vector_only(query, top_k)   # graceful fallback
        max_score = max(s for _, s in hits) or 1.0
        return [
            RetrievalResult(chunk=c, bm25_score=s, combined_score=s / max_score)
            for c, s in hits
        ]

    def _hybrid(
        self, query: str, fetch_k: int, top_k: int
    ) -> List[RetrievalResult]:
        """
        Reciprocal Rank Fusion of vector and BM25 results.
        RRF score = alpha * 1/(rank + K) + (1-alpha) * 1/(rank + K)
        """
        vec_hits = self.vector_index.search(query, fetch_k)
        bm25_hits = self.bm25_index.search(query, fetch_k)

        # Build per-chunk score accumulators
        scores: Dict[str, Dict] = {}

        for rank, (chunk, score) in enumerate(vec_hits, start=1):
            cid = chunk.chunk_id
            if cid not in scores:
                scores[cid] = {"chunk": chunk, "vec": 0.0, "bm25": 0.0, "rrf": 0.0}
            scores[cid]["vec"] = score
            scores[cid]["rrf"] += self.alpha * (1.0 / (rank + self.RRF_K))

        for rank, (chunk, score) in enumerate(bm25_hits, start=1):
            cid = chunk.chunk_id
            if cid not in scores:
                scores[cid] = {"chunk": chunk, "vec": 0.0, "bm25": 0.0, "rrf": 0.0}
            scores[cid]["bm25"] = score
            scores[cid]["rrf"] += (1 - self.alpha) * (1.0 / (rank + self.RRF_K))

        # Sort by RRF score descending
        sorted_items = sorted(scores.values(), key=lambda x: x["rrf"], reverse=True)

        results = [
            RetrievalResult(
                chunk=item["chunk"],
                vector_score=item["vec"],
                bm25_score=item["bm25"],
                combined_score=item["rrf"],
            )
            for item in sorted_items[:max(fetch_k, top_k)]
        ]
        return results

    # ------------------------------------------------------------------ #
    #  Re-ranking                                                          #
    # ------------------------------------------------------------------ #

    def _rerank(
        self,
        query: str,
        candidates: List[RetrievalResult],
        top_k: int,
    ) -> List[RetrievalResult]:
        """
        Lightweight re-ranker based on query-term overlap ratio.

        A proper cross-encoder (e.g. sentence-transformers cross-encoder/ms-marco)
        would be more accurate but adds ~200ms per query. This heuristic is
        fast (~1ms) and works well for short factual queries.

        Re-rank score = 0.7 * combined_score + 0.3 * term_overlap
        """
        query_terms = set(query.lower().split())

        for result in candidates:
            chunk_terms = set(result.chunk.tokens)
            if query_terms:
                overlap = len(query_terms & chunk_terms) / len(query_terms)
            else:
                overlap = 0.0
            result.combined_score = (
                0.7 * result.combined_score + 0.3 * overlap
            )

        candidates.sort(key=lambda r: r.combined_score, reverse=True)
        return candidates[:top_k]

    def format_context(self, results: List[RetrievalResult]) -> str:
        """Formats retrieved chunks into a prompt-ready context string."""
        parts = []
        for r in results:
            parts.append(
                f"[Source: {r.chunk.source} | chunk {r.chunk.chunk_index}]\n"
                f"{r.chunk.text}"
            )
        return "\n\n---\n\n".join(parts)
