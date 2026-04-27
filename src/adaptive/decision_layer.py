"""
Part 3: Adaptive Decision Layer
Decides top-K, retrieval strategy, and depth at runtime based on query
characteristics and system feedback.
"""

import re
from dataclasses import dataclass
from typing import Tuple


@dataclass
class RetrievalPlan:
    """The retrieval plan produced by the adaptive layer."""
    top_k: int
    strategy: str           # "hybrid" | "vector" | "bm25"
    use_reranking: bool
    reason: str             # Human-readable explanation of the decision


class AdaptiveDecisionLayer:
    """
    Rule-based runtime selector that adapts retrieval parameters per query.

    Rules (applied in priority order):
    1. Latency guard     — if recent P95 latency is high, reduce K
    2. Query complexity  — long / multi-clause queries get larger K
    3. Query type        — keyword-heavy queries prefer BM25; conceptual queries prefer vector
    4. Query length      — very short queries get smaller K

    All thresholds are easily tunable via __init__ parameters, so they can
    be driven by the feedback loop without any retraining.
    """

    def __init__(
        self,
        base_k: int = 5,
        min_k: int = 2,
        max_k: int = 10,
        latency_threshold_ms: float = 2000.0,   # P95 latency that triggers K reduction
    ):
        self.base_k = base_k
        self.min_k = min_k
        self.max_k = max_k
        self.latency_threshold_ms = latency_threshold_ms

        # These are updated externally by the FeedbackLoop
        self.current_p95_latency_ms: float = 0.0
        self.quality_trend: float = 1.0      # 0–1; 1 = high quality

        # Patterns for detecting query types
        self._keyword_indicators = re.compile(
            r"\b(what is|define|definition of|meaning of|abbreviation|acronym)\b",
            re.IGNORECASE,
        )
        self._complex_indicators = re.compile(
            r"\b(compare|difference|how does|explain|why|relationship|impact|"
            r"tradeoff|advantages|disadvantages|pros|cons)\b",
            re.IGNORECASE,
        )
        self._multi_clause_splitter = re.compile(r"[,;]|\band\b|\balso\b", re.IGNORECASE)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def plan(self, query: str) -> RetrievalPlan:
        """
        Analyses the query and current system state to produce a RetrievalPlan.
        """
        query = query.strip()
        word_count = len(query.split())
        clauses = len(self._multi_clause_splitter.split(query))
        is_complex = bool(self._complex_indicators.search(query))
        is_keyword_query = bool(self._keyword_indicators.search(query))
        is_short = word_count <= 4
        latency_high = self.current_p95_latency_ms > self.latency_threshold_ms
        quality_low = self.quality_trend < 0.4

        # ---- Determine strategy ----------------------------------------
        if is_keyword_query:
            strategy = "bm25"
        elif is_complex:
            strategy = "hybrid"
        else:
            strategy = "hybrid"   # default

        # ---- Determine top-K -------------------------------------------
        k = self.base_k

        if latency_high:
            # System is slow — cut retrieval depth to protect latency
            k = max(self.min_k, k - 2)
            reason = f"Latency guard (P95={self.current_p95_latency_ms:.0f}ms > threshold)"
        elif quality_low:
            # Recent answers have been low quality — retrieve more context
            k = min(self.max_k, k + 2)
            reason = f"Quality recovery (trend={self.quality_trend:.2f})"
        elif is_short:
            k = max(self.min_k, self.base_k - 1)
            reason = f"Short query ({word_count} words) → smaller K"
        elif is_complex or clauses >= 3:
            k = min(self.max_k, self.base_k + 3)
            reason = f"Complex / multi-clause query ({clauses} clauses) → larger K"
        elif word_count > 15:
            k = min(self.max_k, self.base_k + 1)
            reason = f"Long query ({word_count} words) → slightly larger K"
        else:
            reason = f"Standard query → base K"

        # ---- Reranking -------------------------------------------------
        # Skip re-ranking when latency is already high
        use_reranking = not latency_high

        return RetrievalPlan(
            top_k=k,
            strategy=strategy,
            use_reranking=use_reranking,
            reason=reason,
        )

    def update_from_feedback(
        self,
        p95_latency_ms: float,
        quality_trend: float,
    ) -> None:
        """Called by FeedbackLoop to push runtime metrics into this layer."""
        self.current_p95_latency_ms = p95_latency_ms
        self.quality_trend = quality_trend

    def adjust_base_k(self, delta: int) -> None:
        """Directly nudge the base K (called by the feedback loop)."""
        self.base_k = max(self.min_k, min(self.max_k, self.base_k + delta))
