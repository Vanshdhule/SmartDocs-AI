# backend/text_chunker.py
"""
Text Chunking Module
Splits cleaned text into overlapping chunks for embedding and retrieval.
Supports token-based and sentence-based strategies.
"""

import hashlib
import logging
from typing import List, Dict, Optional

import tiktoken
import nltk
from nltk.tokenize import sent_tokenize

try:
    from config import (
        DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP,
    )
except ImportError:
    DEFAULT_CHUNK_SIZE   = 1000
    DEFAULT_CHUNK_OVERLAP = 200

logger = logging.getLogger("smartdocs.text_chunker")

# Download punkt tokenizer data quietly on first import
nltk.download("punkt_tab", quiet=True)


class TextChunker:
    def __init__(
        self,
        default_chunk_size: int = DEFAULT_CHUNK_SIZE,
        default_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        # Use cl100k_base for approximate local token counting.
        # This is a tokenizer encoding, not a model inference call.
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.default_chunk_size = default_chunk_size
        self.default_overlap    = default_overlap

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count_tokens(self, text: str) -> int:
        return len(self.encoding.encode(text))

    def calculate_optimal_chunk_size(self, text: str) -> int:
        """Scale chunk size to document length."""
        total = self.count_tokens(text)
        if total < 3_000:   return 500
        if total < 20_000:  return 1_000
        return 1_500

    def merge_small_chunks(
        self, chunks: List[Dict], min_tokens: int = 300
    ) -> List[Dict]:
        """Merge under-sized chunks with their neighbour."""
        if not chunks:
            return []
        merged = []
        buf = chunks[0]
        for chunk in chunks[1:]:
            if buf["token_count"] < min_tokens:
                buf["text"]        += " " + chunk["text"]
                buf["token_count"] += chunk["token_count"]
                buf["char_count"]  += chunk["char_count"]
                buf["word_count"]  += chunk["word_count"]
            else:
                merged.append(buf)
                buf = chunk
        merged.append(buf)
        return merged

    # ── Strategies ────────────────────────────────────────────────────────────

    def chunk_by_tokens(
        self,
        text: str,
        source_file: str,
        page_number: int,
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None,
        document_id: Optional[str] = None,
    ) -> List[Dict]:
        """Fixed-size token windows with overlap."""
        if not text.strip():
            return []
        chunk_size = int(chunk_size or self.default_chunk_size)
        overlap = self.default_overlap if overlap is None else int(overlap)
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1.")
        if overlap < 0:
            raise ValueError("overlap cannot be negative.")
        # A window must always advance; overlap >= chunk_size causes an
        # infinite loop because the next start position never moves forward.
        overlap = min(overlap, chunk_size - 1)
        tokens = self.encoding.encode(text)
        chunks, start, idx = [], 0, 0
        while start < len(tokens):
            end        = start + chunk_size
            chunk_text = self.encoding.decode(tokens[start:end])
            chunks.append(self._build_chunk(
                chunk_text, idx, source_file, page_number, document_id=document_id
            ))
            start = end - overlap
            idx  += 1
        return chunks

    def chunk_by_sentences(
        self,
        text: str,
        source_file: str,
        page_number: int,
        max_tokens: Optional[int] = None,
        overlap_sentences: int = 2,
        document_id: Optional[str] = None,
    ) -> List[Dict]:
        """Sentence-boundary-aware chunking."""
        if not text.strip():
            return []
        max_tokens = int(max_tokens or self.default_chunk_size)
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1.")
        overlap_sentences = max(0, int(overlap_sentences))
        sentences = sent_tokenize(text)
        chunks             = []
        current_sentences  = []
        current_tokens     = 0
        idx                = 0
        for sentence in sentences:
            s_tokens = self.count_tokens(sentence)
            if current_tokens + s_tokens > max_tokens and current_sentences:
                chunks.append(
                    self._build_chunk(
                        " ".join(current_sentences), idx, source_file, page_number,
                        document_id=document_id,
                    )
                )
                if overlap_sentences:
                    current_sentences = current_sentences[-overlap_sentences:]
                else:
                    current_sentences = []
                current_tokens = self.count_tokens(" ".join(current_sentences))
                idx += 1
            current_sentences.append(sentence)
            current_tokens += s_tokens
        if current_sentences:
            chunks.append(
                self._build_chunk(
                    " ".join(current_sentences), idx, source_file, page_number,
                    document_id=document_id,
                )
            )
        return chunks

    # ── Master entry point ────────────────────────────────────────────────────

    def create_chunks(
        self,
        text: str,
        source_file: str,
        page_number: int,
        strategy: str = "tokens",
        document_id: Optional[str] = None,
    ) -> List[Dict]:
        # Respect the chunk size selected by the caller/UI. The old adaptive
        # calculation silently replaced the selected size for every page.
        configured_size = max(1, int(self.default_chunk_size))
        if strategy == "sentences":
            chunks = self.chunk_by_sentences(
                text, source_file, page_number,
                max_tokens=configured_size, document_id=document_id,
            )
        else:
            chunks = self.chunk_by_tokens(
                text, source_file, page_number,
                chunk_size=configured_size,
                overlap=self.default_overlap,
                document_id=document_id,
            )
        return self.merge_small_chunks(chunks)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _generate_doc_id(self, source_file: str) -> str:
        return hashlib.md5(source_file.encode()).hexdigest()[:12]

    def _build_chunk(
        self,
        text: str,
        chunk_index: int,
        source_file: str,
        page_number: int,
        document_id: Optional[str] = None,
    ) -> Dict:
        # document_id may be a content fingerprint supplied by ingestion.
        # The page and chunk components make IDs unique across page boundaries.
        doc_id = document_id or self._generate_doc_id(source_file)
        # Chunk indexes restart at zero for every page, so page_number must be
        # part of the ID to prevent collisions within a multi-page document.
        return {
            "chunk_id":    f"{doc_id}_p{page_number}_c{chunk_index}",
            "chunk_index": chunk_index,
            "text":        text,
            "source_file": source_file,
            "page_number": page_number,
            "token_count": self.count_tokens(text),
            "char_count":  len(text),
            "word_count":  len(text.split()),
        }