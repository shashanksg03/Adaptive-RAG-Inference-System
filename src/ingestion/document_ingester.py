"""
Part 1: Document Ingestion
Handles loading, chunking, and preprocessing of documents.
"""

import os
import re
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class Chunk:
    """Represents a single document chunk with metadata."""
    chunk_id: str
    doc_id: str
    text: str
    source: str
    chunk_index: int
    word_count: int = 0
    tokens: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.word_count = len(self.text.split())
        self.tokens = self.text.lower().split()


class DocumentIngester:
    """
    Loads documents from disk, splits them into overlapping chunks,
    and prepares them for indexing.
    """

    def __init__(self, chunk_size: int = 300, overlap: int = 50):
        """
        Args:
            chunk_size: Target number of words per chunk.
            overlap: Number of words to overlap between consecutive chunks
                     (helps avoid losing context at boundaries).
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: List[Chunk] = []
        self._doc_counter = 0

    def load_directory(self, directory: str) -> List[Chunk]:
        """
        Recursively loads all .txt files from a directory.
        Returns a flat list of Chunk objects.
        """
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        all_chunks = []
        txt_files = list(directory.rglob("*.txt"))

        if not txt_files:
            raise ValueError(f"No .txt files found in {directory}")

        print(f"[Ingestion] Found {len(txt_files)} document(s) to load.")

        for filepath in txt_files:
            chunks = self.load_file(str(filepath))
            all_chunks.extend(chunks)
            print(f"  ✓ {filepath.name} → {len(chunks)} chunks")

        self.chunks = all_chunks
        print(f"[Ingestion] Total chunks created: {len(all_chunks)}\n")
        return all_chunks

    def load_file(self, filepath: str) -> List[Chunk]:
        """Loads a single text file and returns its chunks."""
        filepath = Path(filepath)
        doc_id = f"doc_{self._doc_counter:04d}"
        self._doc_counter += 1

        with open(filepath, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # Clean and normalize whitespace
        text = self._clean_text(raw_text)

        # Split into paragraphs first, then chunk
        paragraphs = self._split_paragraphs(text)
        chunks = self._chunk_paragraphs(paragraphs, doc_id, str(filepath.name))

        return chunks

    def load_text(self, text: str, source: str = "inline") -> List[Chunk]:
        """Loads raw text directly (useful for testing)."""
        doc_id = f"doc_{self._doc_counter:04d}"
        self._doc_counter += 1
        text = self._clean_text(text)
        paragraphs = self._split_paragraphs(text)
        return self._chunk_paragraphs(paragraphs, doc_id, source)

    def _clean_text(self, text: str) -> str:
        """Removes excess whitespace and normalizes line endings."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Collapse multiple blank lines into a single blank line
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _split_paragraphs(self, text: str) -> List[str]:
        """Splits text on blank lines to get paragraph-level segments."""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        return paragraphs

    def _chunk_paragraphs(
        self, paragraphs: List[str], doc_id: str, source: str
    ) -> List[Chunk]:
        """
        Merges paragraphs into word-count-based chunks with overlap.
        Strategy:
          1. Accumulate paragraphs until we reach chunk_size words.
          2. Start the next chunk overlapping by `overlap` words from the end
             of the previous chunk.
        """
        chunks: List[Chunk] = []
        chunk_index = 0

        # Flatten all words while keeping track of paragraph boundaries
        all_words = []
        for para in paragraphs:
            all_words.extend(para.split())

        if not all_words:
            return chunks

        start = 0
        while start < len(all_words):
            end = min(start + self.chunk_size, len(all_words))
            chunk_words = all_words[start:end]
            chunk_text = " ".join(chunk_words)

            chunk = Chunk(
                chunk_id=f"{doc_id}_chunk_{chunk_index:03d}",
                doc_id=doc_id,
                text=chunk_text,
                source=source,
                chunk_index=chunk_index,
            )
            chunks.append(chunk)
            chunk_index += 1

            # Advance by chunk_size - overlap so chunks share context
            step = self.chunk_size - self.overlap
            start += step

        return chunks

    def get_all_chunks(self) -> List[Chunk]:
        return self.chunks

    def get_corpus_texts(self) -> List[str]:
        """Returns the raw text of every chunk (used by BM25)."""
        return [c.text for c in self.chunks]
