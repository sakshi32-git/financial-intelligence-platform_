"""
chunker.py
==========
Utility for splitting raw text into overlapping chunks suitable for embedding.
"""

from typing import List, Dict

DEFAULT_CHUNK_SIZE = 500  # tokens (approx words)
DEFAULT_OVERLAP = 100


def _split_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """Very simple whitespace tokenizer based splitter.
    Returns a list of chunk strings.
    """
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        # advance by chunk_size - overlap to create overlap
        start += chunk_size - overlap
    return chunks


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> List[Dict[str, object]]:
    """Return list of dicts with ``content`` and positional info.
    ``start`` and ``end`` are word indices.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        content = " ".join(words[start:end])
        chunks.append({"content": content, "start": start, "end": end})
        start += chunk_size - overlap
    return chunks
