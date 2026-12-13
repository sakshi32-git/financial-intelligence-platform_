"""
retriever.py
============
Query the ``document_chunks`` table using cosine similarity over stored
float32 embeddings. Works on both PostgreSQL (``bytea``) and SQLite without
requiring the ``pgvector`` SQL operator. Falls back gracefully on errors.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)


def retrieve(
    query: str,
    top_k: int = 5,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Return the most similar chunks for ``query``.

    ``filters`` can contain ``ticker`` and ``doc_type`` keys which are matched
    against the ``meta`` JSON column.
    Returns an empty list on any error so the caller degrades gracefully.
    """
    try:
        import numpy as np
        from sqlalchemy import select
        from .embedder import embed_texts
        from src.database.database import DocumentChunk, get_session
    except ImportError as exc:
        log.warning("RAG retriever dependencies not available: %s", exc)
        return []

    try:
        query_vec = embed_texts([query])[0].astype(np.float32)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm > 0:
            query_vec = query_vec / q_norm

        with get_session() as session:
            stmt = select(DocumentChunk).limit(500)
            rows = session.execute(stmt).scalars().all()

            scored: List[tuple[float, Dict[str, Any]]] = []
            for chunk in rows:
                meta = chunk.meta or {}
                if filters:
                    if not all(
                        str(meta.get(k, "")).upper() == str(v).upper()
                        for k, v in filters.items()
                    ):
                        continue

                if not chunk.embedding:
                    continue
                vec = np.frombuffer(chunk.embedding, dtype=np.float32)
                if vec.shape[0] != query_vec.shape[0]:
                    continue
                v_norm = float(np.linalg.norm(vec))
                sim = float(np.dot(vec, query_vec) / v_norm) if v_norm > 0 else 0.0

                scored.append((
                    sim,
                    {
                        "content": chunk.content,
                        "metadata": meta,
                        "source_url": chunk.source_url,
                        "fetched_at": chunk.fetched_at,
                        "score": round(sim, 4),
                    },
                ))

            scored.sort(key=lambda item: item[0], reverse=True)
            return [item[1] for item in scored[:top_k]]
    except Exception as exc:
        log.warning("RAG retrieval failed: %s", exc)
        return []
