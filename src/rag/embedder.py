"""
embedder.py
==========
Simple wrapper around a sentence‑transformers model for generating embeddings.
The embedding dimension must match the ``PGVECTOR_DIM`` defined in ``.env.example``.
"""

from typing import List
import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

# Resolve model directory – we use a lightweight pretrained model.
_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_MODEL = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the SentenceTransformer model, preferring local cache."""
    global _MODEL
    if _MODEL is None:
        try:
            _MODEL = SentenceTransformer(_MODEL_NAME, local_files_only=True)
        except Exception:
            _MODEL = SentenceTransformer(_MODEL_NAME)
    return _MODEL


def embed_texts(texts: List[str]) -> np.ndarray:
    """Return a NumPy array of shape (len(texts), dim) with embeddings.
    The function normalises the vectors to unit length to make cosine similarity
    equivalent to inner‑product used by pgvector (`<=>`).
    """
    model = _get_model()
    if not texts:
        return np.empty((0, model.get_sentence_embedding_dimension()))
    embeddings = model.encode(texts, normalize_embeddings=True)
    return np.asarray(embeddings)
