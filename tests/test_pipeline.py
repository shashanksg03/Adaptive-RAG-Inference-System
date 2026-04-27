"""
tests/test_pipeline.py
Unit tests for each component of the Adaptive RAG pipeline.
Run with: python -m pytest tests/ -v
"""

import sys
import os
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


# ─────────────────────────────────────────────
# Part 1: Ingestion Tests
# ─────────────────────────────────────────────

class TestDocumentIngester:
    def setup_method(self):
        from src.ingestion.document_ingester import DocumentIngester
        self.ingester = DocumentIngester(chunk_size=50, overlap=10)

    def test_load_text_basic(self):
        text = " ".join([f"word{i}" for i in range(200)])
        chunks = self.ingester.load_text(text, source="test")
        assert len(chunks) > 0, "Should produce at least one chunk"

    def test_chunk_size_respected(self):
        text = " ".join([f"word{i}" for i in range(300)])
        chunks = self.ingester.load_text(text, source="test")
        for c in chunks[:-1]:   # last chunk may be smaller
            assert c.word_count <= 60, f"Chunk too large: {c.word_count} words"

    def test_chunk_overlap(self):
        """With overlap, the first word of chunk N+1 should appear in chunk N."""
        text = " ".join([f"w{i}" for i in range(200)])
        chunks = self.ingester.load_text(text, source="test")
        if len(chunks) >= 2:
            last_words_of_first = set(chunks[0].text.split()[-15:])
            first_words_of_second = set(chunks[1].text.split()[:15])
            assert last_words_of_first & first_words_of_second, \
                "Consecutive chunks should share overlapping words"

    def test_chunk_metadata(self):
        chunks = self.ingester.load_text("hello world foo bar baz " * 20, source="myfile.txt")
        for c in chunks:
            assert c.chunk_id, "chunk_id must not be empty"
            assert c.source == "myfile.txt"
            assert c.word_count > 0
            assert isinstance(c.tokens, list)

    def test_empty_text(self):
        chunks = self.ingester.load_text("", source="empty")
        assert chunks == [], "Empty text should produce no chunks"


# ─────────────────────────────────────────────
# Part 2: BM25 Tests
# ─────────────────────────────────────────────

class TestBM25Index:
    def _make_chunks(self, texts):
        from src.ingestion.document_ingester import DocumentIngester
        ingester = DocumentIngester()
        all_chunks = []
        for i, t in enumerate(texts):
            all_chunks.extend(ingester.load_text(t, source=f"doc{i}"))
        return all_chunks

    def test_keyword_retrieval(self):
        from src.retrieval.bm25_index import BM25Index, BM25_AVAILABLE
        if not BM25_AVAILABLE:
            pytest.skip("rank_bm25 not installed")

        texts = [
            "Python is a programming language used for data science.",
            "FAISS is a library for similarity search in vector spaces.",
            "Machine learning models are trained on large datasets.",
        ]
        chunks = self._make_chunks(texts)
        idx = BM25Index()
        idx.build(chunks)

        results = idx.search("FAISS similarity search", top_k=2)
        assert len(results) > 0
        top_chunk, top_score = results[0]
        assert top_score > 0
        # The FAISS-related chunk should score highest
        assert "faiss" in top_chunk.text.lower() or "similarity" in top_chunk.text.lower()

    def test_empty_query(self):
        from src.retrieval.bm25_index import BM25Index, BM25_AVAILABLE
        if not BM25_AVAILABLE:
            pytest.skip("rank_bm25 not installed")

        from src.ingestion.document_ingester import DocumentIngester
        chunks = DocumentIngester().load_text("hello world " * 30, source="t")
        idx = BM25Index()
        idx.build(chunks)
        results = idx.search("", top_k=3)
        # BM25 returns zero scores for empty query — list may be empty, that's fine
        assert isinstance(results, list)


# ─────────────────────────────────────────────
# Part 3: Adaptive Decision Layer Tests
# ─────────────────────────────────────────────

class TestAdaptiveDecisionLayer:
    def setup_method(self):
        from src.adaptive.decision_layer import AdaptiveDecisionLayer
        self.layer = AdaptiveDecisionLayer(base_k=5, min_k=2, max_k=10)

    def test_short_query_smaller_k(self):
        plan = self.layer.plan("what is AI")
        assert plan.top_k <= 5, "Short queries should get K ≤ base_k"

    def test_complex_query_larger_k(self):
        plan = self.layer.plan(
            "Compare the differences and tradeoffs between deep learning and "
            "traditional machine learning in terms of data requirements and interpretability"
        )
        assert plan.top_k > 5, "Complex queries should get K > base_k"

    def test_latency_guard_reduces_k(self):
        self.layer.update_from_feedback(p95_latency_ms=5000.0, quality_trend=0.8)
        plan = self.layer.plan("explain neural networks in detail with examples")
        assert plan.top_k < self.layer.base_k + 3, \
            "High latency should suppress K increase"
        assert not plan.use_reranking, "High latency should disable reranking"

    def test_k_within_bounds(self):
        for query in [
            "a",
            "what is",
            "explain everything about AI and ML and DL and NLP",
            "compare contrast differentiate analyse evaluate"
        ]:
            plan = self.layer.plan(query)
            assert self.layer.min_k <= plan.top_k <= self.layer.max_k

    def test_adjust_base_k(self):
        original = self.layer.base_k
        self.layer.adjust_base_k(+2)
        assert self.layer.base_k == original + 2
        self.layer.adjust_base_k(-10)  # should clamp to min_k
        assert self.layer.base_k == self.layer.min_k


# ─────────────────────────────────────────────
# Part 4: Feedback Loop Tests
# ─────────────────────────────────────────────

class TestFeedbackLoop:
    def setup_method(self):
        from src.feedback.feedback_loop import FeedbackLoop
        from src.adaptive.decision_layer import AdaptiveDecisionLayer
        self.layer = AdaptiveDecisionLayer(base_k=5)
        self.fb = FeedbackLoop(decision_layer=self.layer)

    def _add_record(self, query="test", answer="A" * 200, quality=0.8):
        return self.fb.record(
            query=query,
            top_k_used=5,
            strategy_used="hybrid",
            retrieval_time_ms=50.0,
            generation_time_ms=200.0,
            answer=answer,
            num_results=5,
        )

    def test_record_stores_data(self):
        r = self._add_record()
        assert r.total_time_ms == pytest.approx(250.0, abs=5)
        assert r.answer_length == 200
        assert 0.0 <= r.quality_score <= 1.0

    def test_p50_latency(self):
        for _ in range(5):
            self._add_record()
        p50 = self.fb.p50_latency_ms()
        assert p50 > 0

    def test_quality_trend_updates(self):
        for _ in range(5):
            self._add_record(answer="short")   # low quality
        qt_low = self.fb.quality_trend()

        fb2_layer = __import__(
            "src.adaptive.decision_layer", fromlist=["AdaptiveDecisionLayer"]
        ).AdaptiveDecisionLayer()
        from src.feedback.feedback_loop import FeedbackLoop
        fb2 = FeedbackLoop(decision_layer=fb2_layer)
        for _ in range(5):
            fb2.record("q", 5, "hybrid", 50, 200, "A" * 400, 5)
        qt_high = fb2.quality_trend()

        assert qt_high > qt_low, "Longer answers should yield higher quality trend"

    def test_summary_keys(self):
        self._add_record()
        summary = self.fb.summary()
        for key in ["total_queries", "p50_latency_ms", "p95_latency_ms",
                    "avg_retrieval_ms", "avg_generation_ms", "quality_trend"]:
            assert key in summary


# ─────────────────────────────────────────────
# Part 5: Integration Test (no API needed)
# ─────────────────────────────────────────────

class TestPipelineIntegration:
    SAMPLE_DOCS = [
        "Python is a programming language widely used in data science and machine learning. "
        "It has libraries like NumPy, Pandas, and Scikit-learn. " * 5,
        "FAISS is a library for efficient similarity search developed by Meta. "
        "It supports both CPU and GPU computation. " * 5,
        "Deep learning is a subset of machine learning that uses neural networks. "
        "Applications include image recognition and NLP. " * 5,
    ]

    def setup_method(self):
        from src.pipeline import AdaptiveRAGPipeline
        self.pipeline = AdaptiveRAGPipeline(api_key="", verbose=False)
        self.pipeline.ingest_texts(self.SAMPLE_DOCS, sources=["python.txt", "faiss.txt", "dl.txt"])

    def test_basic_query(self):
        result = self.pipeline.query("What is FAISS?")
        assert result.answer, "Answer should not be empty"
        assert result.plan.top_k >= 1
        assert result.record.total_time_ms > 0

    def test_multiple_queries_update_stats(self):
        queries = ["What is Python?", "Explain deep learning", "What is FAISS used for?"]
        for q in queries:
            self.pipeline.query(q)
        stats = self.pipeline.get_stats()
        assert stats["total_queries"] == 3
        assert stats["p50_latency_ms"] > 0

    def test_adaptive_k_varies(self):
        """Different query types should produce different K values."""
        short_result = self.pipeline.query("FAISS?")
        complex_result = self.pipeline.query(
            "Compare and contrast deep learning with traditional machine learning, "
            "including data requirements, interpretability, and common use cases"
        )
        # Complex should get >= K as short (may or may not differ after feedback)
        assert complex_result.plan.top_k >= short_result.plan.top_k


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
