"""
ingestor.py
==========
Utilities to chunk raw text, embed chunks, and bulk‑insert them into the
``document_chunks`` table.
"""

from typing import List, Dict, Any
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from .chunker import chunk_text
from .embedder import embed_texts
from ..database import DocumentChunk, get_session


def ingest_text(
    raw_text: str,
    source_url: str | None = None,
    metadata: Dict[str, Any] | None = None,
    batch_size: int = 100,
) -> int:
    """Chunk ``raw_text``, embed the chunks, and store them.

    Returns the number of inserted rows.
    """
    # Step 1: split into chunks
    chunks = chunk_text(raw_text)
    if not chunks:
        return 0

    # Step 2: embed all chunk contents in one batch
    texts = [c["content"] for c in chunks]
    embeddings = embed_texts(texts)  # shape (n, dim)

    # Step 3: create DocumentChunk ORM objects
    objects = []
    for idx, chunk in enumerate(chunks):
        obj = DocumentChunk(
            content=chunk["content"],
            meta=metadata,
            embedding=np.asarray(embeddings[idx], dtype=np.float32).tobytes(),
            source_url=source_url,
        )
        objects.append(obj)

    # Step 4: bulk insert via session
    inserted = 0
    with get_session() as session:
        for i in range(0, len(objects), batch_size):
            batch = objects[i : i + batch_size]
            session.bulk_save_objects(batch)
            inserted += len(batch)
    return inserted
