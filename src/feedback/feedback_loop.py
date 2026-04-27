"""
Part 4: Feedback Loop
Tracks latency and response quality, then adjusts adaptive parameters.
No training required — pure runtime heuristics.
"""

import time
import statistics
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional


@dataclass
class QueryRecord:
    """Stores metrics for a single query execution."""
    query: str
    top_k_used: int
    strategy_used: str
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    answer_length: int          # chars in the generated answer
    num_results: int            # chunks actually returned
    quality_score: float        # heuristic [0, 1]
    timestamp: float = field(default_factory=time.time)


class FeedbackLoop:
    """
    Maintains a rolling window of QueryRecords and computes aggregate
    metrics (P50, P95 latency; quality trend). Pushes adjustments back
    to the AdaptiveDecisionLayer after every query.

    Quality proxy heuristic (no ground truth needed):
      - Answers shorter than MIN_ANSWER_LEN chars score 0.2
      - Answers that repeat query words score slightly higher
      - Longer, diverse answers score higher (up to 1.0)

    This is intentionally simple — the goal is directional signal,
    not precision measurement.
    """

    WINDOW_SIZE = 20            # rolling window for stats
    MIN_ANSWER_LEN = 50         # chars; below this → low quality signal
    TARGET_P95_MS = 3000.0      # desired P95 latency ceiling (ms)
    QUALITY_UPGRADE_THRESHOLD = 0.6
    QUALITY_DOWNGRADE_THRESHOLD = 0.35

    def __init__(self, decision_layer=None):
        """
        Args:
            decision_layer: AdaptiveDecisionLayer instance.
                            If provided, feedback automatically adjusts it.
        """
        self.decision_layer = decision_layer
        self._records: Deque[QueryRecord] = deque(maxlen=self.WINDOW_SIZE)
        self._all_records: List[QueryRecord] = []   # full history for reports

    # ------------------------------------------------------------------ #
    #  Recording                                                           #
    # ------------------------------------------------------------------ #

    def record(
        self,
        query: str,
        top_k_used: int,
        strategy_used: str,
        retrieval_time_ms: float,
        generation_time_ms: float,
        answer: str,
        num_results: int,
    ) -> QueryRecord:
        """
        Records a completed query and triggers adaptive adjustments.

        Returns the created QueryRecord (useful for logging).
        """
        total_time_ms = retrieval_time_ms + generation_time_ms
        quality_score = self._compute_quality(query, answer)

        record = QueryRecord(
            query=query,
            top_k_used=top_k_used,
            strategy_used=strategy_used,
            retrieval_time_ms=retrieval_time_ms,
            generation_time_ms=generation_time_ms,
            total_time_ms=total_time_ms,
            answer_length=len(answer),
            num_results=num_results,
            quality_score=quality_score,
        )
        self._records.append(record)
        self._all_records.append(record)

        # Push updated stats to the decision layer
        self._push_adjustments()

        return record

    # ------------------------------------------------------------------ #
    #  Statistics                                                          #
    # ------------------------------------------------------------------ #

    def p50_latency_ms(self) -> float:
        if not self._records:
            return 0.0
        return statistics.median(r.total_time_ms for r in self._records)

    def p95_latency_ms(self) -> float:
        if not self._records:
            return 0.0
        vals = sorted(r.total_time_ms for r in self._records)
        idx = max(0, int(len(vals) * 0.95) - 1)
        return vals[idx]

    def avg_retrieval_time_ms(self) -> float:
        if not self._records:
            return 0.0
        return statistics.mean(r.retrieval_time_ms for r in self._records)

    def avg_generation_time_ms(self) -> float:
        if not self._records:
            return 0.0
        return statistics.mean(r.generation_time_ms for r in self._records)

    def quality_trend(self) -> float:
        """Exponential moving average of quality scores (most recent = higher weight)."""
        if not self._records:
            return 1.0
        alpha = 0.3     # EMA smoothing factor
        ema = self._records[0].quality_score
        for r in list(self._records)[1:]:
            ema = alpha * r.quality_score + (1 - alpha) * ema
        return ema

    def get_all_records(self) -> List[QueryRecord]:
        return list(self._all_records)

    def summary(self) -> dict:
        """Returns a dictionary of aggregate stats."""
        return {
            "total_queries": len(self._all_records),
            "p50_latency_ms": round(self.p50_latency_ms(), 1),
            "p95_latency_ms": round(self.p95_latency_ms(), 1),
            "avg_retrieval_ms": round(self.avg_retrieval_time_ms(), 1),
            "avg_generation_ms": round(self.avg_generation_time_ms(), 1),
            "quality_trend": round(self.quality_trend(), 3),
            "window_size": len(self._records),
        }

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #

    def _compute_quality(self, query: str, answer: str) -> float:
        """
        Heuristic quality proxy — no ground truth needed.

        Factors:
        - Answer length (longer = more likely substantive)
        - Query word coverage in answer (answer addresses the question)
        - Lexical diversity (not just repeating the same words)
        """
        if not answer or len(answer) < 10:
            return 0.1

        # Length score (sigmoid-ish)
        length_score = min(1.0, len(answer) / 300.0)

        # Query coverage: what fraction of query words appear in the answer?
        query_words = set(query.lower().split()) - {"what", "is", "the", "a", "an", "of"}
        answer_lower = answer.lower()
        if query_words:
            coverage = sum(1 for w in query_words if w in answer_lower) / len(query_words)
        else:
            coverage = 0.5

        # Lexical diversity: unique words / total words
        answer_tokens = answer.lower().split()
        if answer_tokens:
            diversity = len(set(answer_tokens)) / len(answer_tokens)
        else:
            diversity = 0.0

        score = 0.4 * length_score + 0.4 * coverage + 0.2 * diversity
        return min(1.0, max(0.0, score))

    def _push_adjustments(self) -> None:
        """
        After recording a query, re-evaluate system state and nudge the
        decision layer if needed.
        """
        if self.decision_layer is None or len(self._records) < 3:
            return

        p95 = self.p95_latency_ms()
        qt = self.quality_trend()

        # Update decision layer with current stats
        self.decision_layer.update_from_feedback(p95, qt)

        # Adjust base_k based on quality trend
        if qt < self.QUALITY_DOWNGRADE_THRESHOLD:
            # Quality is poor → fetch more context
            self.decision_layer.adjust_base_k(+1)
        elif qt > self.QUALITY_UPGRADE_THRESHOLD and p95 < self.TARGET_P95_MS:
            # Quality is good AND latency is fine → we could try with less context
            pass   # don't reduce aggressively; keep current K
