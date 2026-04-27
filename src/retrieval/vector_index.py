"""
Part 1 & 2: Vector Index (FAISS)
Builds and queries a FAISS index over document chunk embeddings.
"""

import os
import time
import numpy as np
from typing import List, Tuple, Optional

# Lazy imports — we check availability at runtime
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

from src.ingestion.document_ingester import Chunk


class VectorIndex:
    """
    Wraps a FAISS flat L2 index for semantic similarity search.
    Falls back to a pure-NumPy cosine-similarity search when FAISS
    is not installed (handy in restricted environments).
    """

    # Small, fast model — good balance of quality vs speed
    DEFAULT_MODEL = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.chunks: List[Chunk] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None          # FAISS index object (or None)
        self.dimension: int = 0
        self._model = None         # Loaded lazily
        self._build_time: float = 0.0

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def build(self, chunks: List[Chunk]) -> None:
        """
        Encodes all chunks and builds the FAISS index.
        Call this once after ingestion.
        """
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        self.chunks = chunks
        print(f"[VectorIndex] Encoding {len(chunks)} chunks with '{self.model_name}'...")

        t0 = time.time()
        texts = [c.text for c in chunks]
        self.embeddings = self._encode(texts)          # (N, D) float32
        self.dimension = self.embeddings.shape[1]

        self._build_faiss_index()
        self._build_time = time.time() - t0

        print(f"[VectorIndex] Index ready — dim={self.dimension}, "
              f"vectors={len(chunks)}, build_time={self._build_time:.2f}s\n")

    def search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        """
        Returns the top_k most similar chunks and their similarity scores.

        Returns:
            List of (Chunk, score) tuples, sorted by descending score.
            score is cosine similarity in [0, 1].
        """
        if self.embeddings is None:
            raise RuntimeError("Index not built. Call build() first.")

        q_vec = self._encode([query])           # (1, D)
        results = self._query(q_vec, top_k)
        return results

    def get_build_time(self) -> float:
        return self._build_time

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _load_model(self):
        if self._model is None:
            if not ST_AVAILABLE:
                return None          # will use TF-IDF fallback
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _encode(self, texts: List[str]) -> np.ndarray:
        """
        Encodes texts into L2-normalized float32 vectors.
        Uses sentence-transformers when available; falls back to a simple
        TF-IDF bag-of-words representation otherwise.
        """
        model = self._load_model()
        if model is not None:
            vecs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            return np.array(vecs, dtype=np.float32)
        # ── TF-IDF fallback (no external deps beyond numpy) ──────────────
        return self._tfidf_encode(texts)

    def _tfidf_encode(self, texts: List[str]) -> np.ndarray:
        """
        Minimal TF-IDF vectorizer using only numpy.
        Vocabulary is built lazily from the corpus on first call.
        Query vectors are projected into the same vocab space.
        """
        import math

        # Build or reuse vocabulary
        if not hasattr(self, "_vocab"):
            # Build vocab from all chunk texts (stored before first encode call)
            corpus = [c.text for c in self.chunks] if self.chunks else texts
            token_sets = [set(t.lower().split()) for t in corpus]
            vocab_set: set = set()
            for ts in token_sets:
                vocab_set.update(ts)
            self._vocab = {w: i for i, w in enumerate(sorted(vocab_set))}
            # IDF
            N = len(corpus)
            self._idf = np.zeros(len(self._vocab), dtype=np.float32)
            for word, idx in self._vocab.items():
                df = sum(1 for ts in token_sets if word in ts)
                self._idf[idx] = math.log((N + 1) / (df + 1)) + 1.0

        V = len(self._vocab)
        matrix = np.zeros((len(texts), V), dtype=np.float32)

        for i, text in enumerate(texts):
            tokens = text.lower().split()
            tf: dict = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            for word, count in tf.items():
                if word in self._vocab:
                    j = self._vocab[word]
                    matrix[i, j] = (count / len(tokens)) * self._idf[j]

        # L2 normalize
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return (matrix / norms).astype(np.float32)

    def _build_faiss_index(self):
        """Builds a FAISS IndexFlatIP (inner product = cosine on normalized vecs)."""
        if FAISS_AVAILABLE:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.index.add(self.embeddings)
        else:
            # Fall back: we'll do brute-force cosine in _query
            print("[VectorIndex] FAISS not found — using NumPy fallback.")
            self.index = None

    def _query(
        self, q_vec: np.ndarray, top_k: int
    ) -> List[Tuple[Chunk, float]]:
        """Runs nearest-neighbor search and returns (Chunk, score) pairs."""
        k = min(top_k, len(self.chunks))

        if FAISS_AVAILABLE and self.index is not None:
            scores, indices = self.index.search(q_vec, k)
            results = [
                (self.chunks[idx], float(scores[0][rank]))
                for rank, idx in enumerate(indices[0])
                if idx >= 0
            ]
        else:
            # Brute-force cosine similarity with NumPy
            sims = (self.embeddings @ q_vec.T).flatten()   # cosine (vecs normalized)
            top_indices = np.argsort(sims)[::-1][:k]
            results = [(self.chunks[i], float(sims[i])) for i in top_indices]

        return results
