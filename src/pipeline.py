"""
Main RAG Pipeline
Orchestrates all components: ingestion → indexing → adaptive retrieval → generation → feedback.
"""

import time
from dataclasses import dataclass
from typing import List, Optional

from src.ingestion.document_ingester import DocumentIngester, Chunk
from src.retrieval.vector_index import VectorIndex
from src.retrieval.bm25_index import BM25Index
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalResult
from src.adaptive.decision_layer import AdaptiveDecisionLayer, RetrievalPlan
from src.feedback.feedback_loop import FeedbackLoop, QueryRecord
from src.generation.generator import Generator


@dataclass
class QueryResult:
    """Complete result for a single query including all metadata."""
    query: str
    answer: str
    plan: RetrievalPlan
    retrieved_chunks: List[RetrievalResult]
    record: QueryRecord


class AdaptiveRAGPipeline:
    """
    End-to-end Adaptive RAG pipeline.

    Usage:
        pipeline = AdaptiveRAGPipeline()
        pipeline.ingest_directory("data/documents")
        result = pipeline.query("What is deep learning?")
        print(result.answer)
    """


    def __init__(self, api_key=None, verbose=False, chunk_size=100, overlap=20):
        self.verbose = verbose

        # Component initialization
        self.ingester = DocumentIngester(chunk_size=300, overlap=50)
        self.vector_index = VectorIndex()
        self.bm25_index = BM25Index()
        self.decision_layer = AdaptiveDecisionLayer(base_k=5)
        self.feedback_loop = FeedbackLoop(decision_layer=self.decision_layer)
        self.retriever: Optional[HybridRetriever] = None
        self.generator = Generator(api_key=api_key)
        self._ready = False
        self.ingester = DocumentIngester(chunk_size=chunk_size, overlap=overlap)


    # ------------------------------------------------------------------ #
    #  Setup                                                               #
    # ------------------------------------------------------------------ #

    def ingest_directory(self, directory: str) -> None:
        """Loads documents from disk and builds all indexes."""
        chunks = self.ingester.load_directory(directory)
        self._build_indexes(chunks)

    def ingest_texts(self, texts: List[str], sources: Optional[List[str]] = None) -> None:
        """Ingests raw text strings directly (useful for testing)."""
        all_chunks: List[Chunk] = []
        for i, text in enumerate(texts):
            source = sources[i] if sources else f"text_{i}"
            chunks = self.ingester.load_text(text, source=source)
            all_chunks.extend(chunks)
        self._build_indexes(all_chunks)

    def _build_indexes(self, chunks: List[Chunk]) -> None:
        self.vector_index.build(chunks)
        self.bm25_index.build(chunks)
        self.retriever = HybridRetriever(self.vector_index, self.bm25_index)
        self._ready = True
        print("[Pipeline] All indexes ready. System is online.\n")

    # ------------------------------------------------------------------ #
    #  Query                                                               #
    # ------------------------------------------------------------------ #

    def query(self, query_text: str) -> QueryResult:
        """
        Runs the full adaptive RAG pipeline for a single query.

        1. Decision layer selects K, strategy, and reranking flag.
        2. Hybrid retriever fetches relevant chunks.
        3. Generator produces an answer.
        4. Feedback loop records metrics and adjusts future decisions.
        """
        if not self._ready:
            raise RuntimeError("Pipeline not initialized. Call ingest_directory() first.")

        query_text = query_text.strip()

        # Step 1: Adaptive planning
        plan = self.decision_layer.plan(query_text)
        if self.verbose:
            print(f"[Plan] K={plan.top_k} | strategy={plan.strategy} | "
                  f"rerank={plan.use_reranking} | reason: {plan.reason}")

        # Step 2: Retrieval
        t_ret_start = time.perf_counter()
        retrieved = self.retriever.retrieve(
            query=query_text,
            top_k=plan.top_k,
            use_reranking=plan.use_reranking,
            strategy=plan.strategy,
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000

        if self.verbose:
            print(f"[Retrieval] Retrieved {len(retrieved)} chunks in {retrieval_ms:.1f}ms")
            for r in retrieved:
                print(f"  [{r.rank}] score={r.combined_score:.3f} | {r.chunk.source} | "
                      f"{r.chunk.text[:80]}...")

        # Step 3: Generation
        answer = self.generator.generate(query_text, retrieved, verbose=False)
        generation_ms = self.generator.get_last_generation_time_ms()

        if self.verbose:
            print(f"[Generation] {generation_ms:.1f}ms | answer length: {len(answer)} chars")

        # Step 4: Feedback
        record = self.feedback_loop.record(
            query=query_text,
            top_k_used=plan.top_k,
            strategy_used=plan.strategy,
            retrieval_time_ms=retrieval_ms,
            generation_time_ms=generation_ms,
            answer=answer,
            num_results=len(retrieved),
        )

        return QueryResult(
            query=query_text,
            answer=answer,
            plan=plan,
            retrieved_chunks=retrieved,
            record=record,
        )

    # ------------------------------------------------------------------ #
    #  Reporting                                                           #
    # ------------------------------------------------------------------ #

    def get_stats(self) -> dict:
        """Returns aggregated performance statistics."""
        return self.feedback_loop.summary()

    def print_report(self) -> None:
        """Prints a formatted performance report to stdout."""
        stats = self.get_stats()
        records = self.feedback_loop.get_all_records()

        print("\n" + "=" * 60)
        print("  ADAPTIVE RAG — PERFORMANCE REPORT")
        print("=" * 60)
        print(f"  Total queries      : {stats['total_queries']}")
        print(f"  P50 latency        : {stats['p50_latency_ms']} ms")
        print(f"  P95 latency        : {stats['p95_latency_ms']} ms")
        print(f"  Avg retrieval time : {stats['avg_retrieval_ms']} ms")
        print(f"  Avg generation time: {stats['avg_generation_ms']} ms")
        print(f"  Quality trend (EMA): {stats['quality_trend']}")
        print(f"  Current base K     : {self.decision_layer.base_k}")
        print()

        if records:
            print("  Query History:")
            print(f"  {'#':<4} {'K':<4} {'Strategy':<10} {'Total ms':<10} "
                  f"{'Quality':<8} {'Query'}")
            print("  " + "-" * 70)
            for i, r in enumerate(records, 1):
                q_preview = r.query[:35] + "..." if len(r.query) > 35 else r.query
                print(f"  {i:<4} {r.top_k_used:<4} {r.strategy_used:<10} "
                      f"{r.total_time_ms:<10.1f} {r.quality_score:<8.2f} {q_preview}")
        print("=" * 60 + "\n")
