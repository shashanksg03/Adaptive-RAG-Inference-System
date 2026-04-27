"""
Generator using Google Gemini API instead of Anthropic Claude.
"""

import os
import time
from typing import List, Optional

from src.retrieval.hybrid_retriever import RetrievalResult


class Generator:
    MODEL = "gemini-1.5-flash"   # free tier model

    SYSTEM_PROMPT = (
        "You are a precise, helpful assistant. "
        "Answer the user's question using ONLY the provided context. "
        "If the context does not contain enough information, say so clearly. "
        "Be concise but complete."
    )

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self._client = None
        self._last_generation_time_ms: float = 0.0

        if self.api_key and self.api_key != "your_key_here":
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._client = genai.GenerativeModel(
                    model_name=self.MODEL,
                    system_instruction=self.SYSTEM_PROMPT
                )
                print(f"[Generator] Gemini client ready ({self.MODEL}).")
            except ImportError:
                print("[Generator] google-generativeai not installed.")
                print("            Run: pip install google-generativeai")
        else:
            print("[Generator] No Gemini API key found — using mock generator.")

    def generate(
        self,
        query: str,
        retrieval_results: List[RetrievalResult],
        verbose: bool = False,
    ) -> str:
        context = self._build_context(retrieval_results)
        prompt = self._build_prompt(query, context)

        if verbose:
            print("\n[Generator] Prompt:\n" + "=" * 60)
            print(prompt)
            print("=" * 60 + "\n")

        t0 = time.perf_counter()
        if self._client is not None:
            answer = self._call_api(prompt)
        else:
            answer = self._mock_generate(query, retrieval_results)
        self._last_generation_time_ms = (time.perf_counter() - t0) * 1000

        return answer

    def get_last_generation_time_ms(self) -> float:
        return self._last_generation_time_ms

    def _build_context(self, results: List[RetrievalResult]) -> str:
        parts = []
        for i, r in enumerate(results, 1):
            parts.append(
                f"[Context {i} | {r.chunk.source}]\n{r.chunk.text}"
            )
        return "\n\n".join(parts)

    def _build_prompt(self, query: str, context: str) -> str:
        return (
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

    def _call_api(self, prompt: str) -> str:
        try:
            response = self._client.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            return f"[Gemini API Error: {e}]"

    def _mock_generate(
        self, query: str, results: List[RetrievalResult]
    ) -> str:
        if not results:
            return "No relevant context found to answer the question."

        top_text = results[0].chunk.text
        sentences = top_text.replace("\n", " ").split(". ")
        excerpt = ". ".join(sentences[:2]).strip()
        if excerpt and not excerpt.endswith("."):
            excerpt += "."

        return (
            f"[Mock Answer — set GEMINI_API_KEY for real responses]\n\n"
            f"Based on the retrieved context: {excerpt}\n\n"
            f"(Retrieved {len(results)} chunks for query: '{query}')"
        )