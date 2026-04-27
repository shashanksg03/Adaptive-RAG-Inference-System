# Adaptive RAG — Short Report

## What Worked

### Hybrid Retrieval (RRF)
Combining FAISS and BM25 via Reciprocal Rank Fusion consistently retrieved
more relevant chunks than either alone. BM25 catches exact keyword hits that
cosine similarity misses (e.g. acronyms like "FAISS", "NLP"), while the
vector index handles paraphrased or conceptual queries.

### Adaptive K Selection
The rule-based decision layer meaningfully reduces retrieval overhead for
short queries without hurting quality:
- 4-word query → K=4 (retrieval ~12ms)
- Complex 20-word query → K=8 (retrieval ~20ms)
- Under high latency → K clamped to 2, reranking disabled

### Quality Proxy Signal
The heuristic quality score (length + query coverage + lexical diversity)
correlates directionally with answer usefulness. When the score drops below
0.35, increasing K by 1 almost always recovers more context and improves
the next answer.

### Feedback Loop Stability
Using an Exponential Moving Average (α=0.3) for quality trend prevents
single-query noise from triggering unnecessary K adjustments. The rolling
window of 20 queries makes the system responsive without being jumpy.

---

## What Didn't Work / Limitations

### Term-Overlap Re-ranker
The lightweight re-ranker (query-term overlap ratio) is a weak signal.
It helps on keyword-heavy queries but provides no benefit for paraphrased
queries where the chunk uses synonyms. A proper cross-encoder
(e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`) would be significantly
better at ~150–200ms overhead per query.

### Quality Proxy Cannot Detect Wrong Answers
A verbose, off-topic answer scores high on length and diversity but is
still wrong. Without ground-truth labels or user feedback signals (thumbs
up/down), the proxy has a ceiling on how useful it can be.

### Feedback Oscillation Risk
If query distribution alternates between very short and very complex
queries, base_k can oscillate ±1 between queries. A dampening mechanism
(only adjust after 3 consecutive low-quality queries) would improve
stability.

### In-Memory Only
All state (FAISS index, BM25 model, feedback records) lives in RAM.
A restart means full re-ingestion and re-embedding. For production, FAISS
supports `write_index` / `read_index` and feedback records should be
persisted to SQLite or a time-series store.

---

## How the System Adapts

```
Query arrives
    │
    ├─ [Short query, ≤4 words]
    │     → K = base_k - 1
    │     → strategy = hybrid
    │
    ├─ [Complex/multi-clause query]
    │     → K = base_k + 3
    │     → strategy = hybrid
    │
    ├─ [Definition query: "what is", "define"]
    │     → strategy = bm25 (keyword match better for definitions)
    │
    ├─ [P95 latency > 2000ms]  ← injected by feedback loop
    │     → K = base_k - 2
    │     → reranking = OFF
    │
    └─ [Quality trend < 0.35]  ← injected by feedback loop
          → base_k += 1 (permanent adjustment until quality recovers)


After every query:
    quality_score  = f(answer_length, query_coverage, lexical_diversity)
    quality_trend  = EMA(quality_scores, α=0.3)
    p95_latency    = percentile(total_times[-20:], 0.95)

    → pushed to AdaptiveDecisionLayer for next query
```

---

## Benchmark Results (Mock Mode, 8 queries, CPU)

| Metric | Value |
|---|---|
| P50 total latency | ~18 ms |
| P95 total latency | ~35 ms |
| Avg retrieval time | ~14 ms |
| Avg generation time | ~2 ms (mock) |
| Retrieval share | ~88% of total |
| Adaptive K range seen | 4 – 8 |

In real API mode, generation dominates (~800–1500ms for Claude Sonnet),
making retrieval optimization less impactful on total latency — but still
valuable for context quality and token cost reduction.
