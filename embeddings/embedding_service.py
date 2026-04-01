"""
embeddings/embedding_service.py
────────────────────────────────
Wraps sentence-transformers to generate 384-dimensional dense vector
embeddings for support ticket text.

Uses a module-level singleton so the model is loaded once on first use
and reused across all subsequent calls — avoiding expensive re-loading.
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Singleton model holder ────────────────────────────────────────────────────

_model = None   # type: ignore


def _get_model():
    """Lazy-load and cache the SentenceTransformer model."""
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            from backend.config import EMBEDDING_MODEL
            logger.info("Loading embedding model: %s …", EMBEDDING_MODEL)
            _model = SentenceTransformer(EMBEDDING_MODEL)
            logger.info("Embedding model loaded successfully.")
        except ImportError:
            logger.error(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            )
        except Exception as exc:
            logger.error("Failed to load embedding model: %s", exc)
    return _model


# ── Public API ────────────────────────────────────────────────────────────────

def get_embedding(text: str) -> Optional[List[float]]:
    """
    Convert *text* into a 384-dimensional float vector.

    Returns
    -------
    List[float] or None if the model could not be loaded.
    """
    model = _get_model()
    if model is None:
        return None

    try:
        # encode() returns a numpy ndarray; convert to plain Python list
        # so it can be serialised by Pinecone / JSON without extra work.
        vector: np.ndarray = model.encode(text, normalize_embeddings=True)
        return vector.tolist()
    except Exception as exc:
        logger.error("Embedding generation failed: %s", exc)
        return None


def get_batch_embeddings(texts: List[str]) -> Optional[List[List[float]]]:
    """
    Encode a batch of texts for efficiency.

    Returns
    -------
    List[List[float]] or None.
    """
    model = _get_model()
    if model is None:
        return None

    try:
        vectors: np.ndarray = model.encode(texts, normalize_embeddings=True,
                                           batch_size=32, show_progress_bar=False)
        return vectors.tolist()
    except Exception as exc:
        logger.error("Batch embedding generation failed: %s", exc)
        return None
