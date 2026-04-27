"""
main.py — Interactive CLI for the Adaptive RAG system.

Usage:
    python main.py                        # interactive mode
    python main.py --demo                 # run built-in demo queries
    python main.py --benchmark            # run benchmark suite
    python main.py --query "What is NLP?" # single query
"""

import argparse
import os
import sys
import time
from dotenv import load_dotenv

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import AdaptiveRAGPipeline

load_dotenv()

DOCS_DIR = os.path.join(os.path.dirname(__file__), "data", "documents")

# ── Demo queries covering different complexity levels ──────────────────────
DEMO_QUERIES = [
    # Short / simple
    "What is FAISS?",
    "Define NLP",
    # Medium
    "How does machine learning work?",
    "What are the main Python data science libraries?",
    # Complex / multi-clause
    "Compare vector databases and relational databases, including their tradeoffs",
    "Explain the difference between deep learning and traditional machine learning, "
    "and give examples of applications for each",
    # Multi-topic
    "What is transfer learning and how does PyTorch support it?",
]

BENCHMARK_QUERIES = [
    "What is artificial intelligence?",
    "Explain reinforcement learning",
    "What is BM25?",
    "How does federated learning preserve privacy?",
    "Compare MongoDB and PostgreSQL",
    "What is NumPy used for?",
    "Explain explainable AI and why it matters in healthcare",
    "What are the advantages of deep learning over classical machine learning?",
]


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║           ADAPTIVE RAG INFERENCE SYSTEM                  ║
║   Vector Search + BM25 + Re-ranking + Feedback Loop      ║
╚══════════════════════════════════════════════════════════╝
""")


def run_single_query(pipeline: AdaptiveRAGPipeline, query: str, verbose: bool = True):
    """Runs one query and prints results."""
    print(f"\n{'─'*60}")
    print(f"Query: {query}")
    print('─'*60)

    result = pipeline.query(query)

    print(f"\n📋 Plan  : K={result.plan.top_k} | {result.plan.strategy} | "
          f"rerank={result.plan.use_reranking}")
    print(f"   Reason: {result.plan.reason}")
    print(f"\n💡 Answer:\n{result.answer}")
    print(f"\n⏱  Timing: retrieval={result.record.retrieval_time_ms:.1f}ms | "
          f"generation={result.record.generation_time_ms:.1f}ms | "
          f"total={result.record.total_time_ms:.1f}ms")
    print(f"📊 Quality proxy: {result.record.quality_score:.2f}")


def run_demo(pipeline: AdaptiveRAGPipeline):
    print("\n🚀 Running demo queries...\n")
    for q in DEMO_QUERIES:
        run_single_query(pipeline, q)
        time.sleep(0.2)   # small pause for readability
    pipeline.print_report()


def run_benchmark(pipeline: AdaptiveRAGPipeline):
    print("\n📈 Running benchmark suite...\n")
    import statistics

    latencies = []
    retrieval_times = []
    generation_times = []

    for q in BENCHMARK_QUERIES:
        result = pipeline.query(q)
        latencies.append(result.record.total_time_ms)
        retrieval_times.append(result.record.retrieval_time_ms)
        generation_times.append(result.record.generation_time_ms)
        print(f"  ✓ [{result.record.total_time_ms:6.1f}ms] {q[:55]}")

    print(f"\n{'─'*60}")
    print(f"  Benchmark Results ({len(BENCHMARK_QUERIES)} queries)")
    print(f"{'─'*60}")
    print(f"  P50 total latency   : {statistics.median(latencies):.1f} ms")
    p95_idx = max(0, int(len(latencies) * 0.95) - 1)
    p95 = sorted(latencies)[p95_idx]
    print(f"  P95 total latency   : {p95:.1f} ms")
    print(f"  Avg retrieval time  : {statistics.mean(retrieval_times):.1f} ms")
    print(f"  Avg generation time : {statistics.mean(generation_times):.1f} ms")
    print(f"  Retrieval share     : "
          f"{statistics.mean(retrieval_times) / max(1, statistics.mean(latencies)) * 100:.1f}%")
    print(f"  Generation share    : "
          f"{statistics.mean(generation_times) / max(1, statistics.mean(latencies)) * 100:.1f}%")
    pipeline.print_report()


def run_interactive(pipeline: AdaptiveRAGPipeline):
    print("\n💬 Interactive mode. Type 'quit' to exit, 'stats' for metrics.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break
        if query.lower() == "stats":
            pipeline.print_report()
            continue

        run_single_query(pipeline, query)


def main():
    parser = argparse.ArgumentParser(description="Adaptive RAG System")
    parser.add_argument("--demo", action="store_true", help="Run demo queries")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--query", type=str, help="Single query mode")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    args = parser.parse_args()

    print_banner()

    api_key = os.getenv("GEMINI_API_KEY", "")
    pipeline = AdaptiveRAGPipeline(api_key=api_key, verbose=args.verbose, chunk_size=100, overlap=20)
    pipeline.ingest_directory(DOCS_DIR)

    if args.query:
        run_single_query(pipeline, args.query)
        pipeline.print_report()
    elif args.demo:
        run_demo(pipeline)
    elif args.benchmark:
        run_benchmark(pipeline)
    else:
        run_interactive(pipeline)


if __name__ == "__main__":
    main()
