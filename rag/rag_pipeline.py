"""
rag/rag_pipeline.py
────────────────────
Retrieval-Augmented Generation (RAG) pipeline.

Responsibilities
─────────────────
1. Index a processed ticket into Pinecone.
2. Query Pinecone for the top-K similar historical tickets.
3. Format similar tickets as plain text context for LLM prompts.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from backend.config import (
    PINECONE_API_KEY,
    PINECONE_ENV,
    PINECONE_INDEX_NAME,
    EMBEDDING_DIM,
)
from embeddings.embedding_service import get_embedding

logger = logging.getLogger(__name__)

# ── Pinecone client singleton ─────────────────────────────────────────────────

_pinecone_index = None   # type: ignore


def _get_index():
    """
    Lazy-initialise the Pinecone client and return the index object.
    Returns None if Pinecone is not configured or unavailable.
    """
    global _pinecone_index
    if _pinecone_index is not None:
        return _pinecone_index

    if not PINECONE_API_KEY:
        logger.warning("PINECONE_API_KEY is not set — RAG pipeline disabled.")
        return None

    try:
        from pinecone import Pinecone, ServerlessSpec

        pc = Pinecone(api_key=PINECONE_API_KEY)

        # Create the index if it doesn't exist yet
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        if PINECONE_INDEX_NAME not in existing_indexes:
            logger.info("Creating Pinecone index '%s' …", PINECONE_INDEX_NAME)
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=EMBEDDING_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=PINECONE_ENV),
            )
            logger.info("Pinecone index created.")

        _pinecone_index = pc.Index(PINECONE_INDEX_NAME)
        logger.info("Connected to Pinecone index '%s'.", PINECONE_INDEX_NAME)
        return _pinecone_index

    except ImportError:
        logger.error("pinecone package not installed. Run: pip install pinecone")
    except Exception as exc:
        logger.error("Pinecone initialisation failed: %s", exc)

    return None


# ── Public API ────────────────────────────────────────────────────────────────

def index_ticket(
    ticket_id: str,
    text: str,
    metadata: Dict[str, Any],
) -> bool:
    """
    Upsert a ticket embedding into Pinecone.

    Parameters
    ----------
    ticket_id : Unique identifier (UUID string).
    text      : The ticket text to embed (English).
    metadata  : Arbitrary metadata dict (category, urgency, summary, …).

    Returns
    -------
    True on success, False on failure.
    """
    index = _get_index()
    if index is None:
        return False

    vector = get_embedding(text)
    if vector is None:
        logger.warning("Could not generate embedding for ticket %s.", ticket_id)
        return False

    try:
        # Pinecone metadata values must be strings, numbers, or booleans
        safe_meta = {
            k: (str(v) if not isinstance(v, (str, int, float, bool)) else v)
            for k, v in metadata.items()
        }
        index.upsert(vectors=[{"id": ticket_id, "values": vector,
                                "metadata": safe_meta}])
        logger.info("Indexed ticket %s in Pinecone.", ticket_id)
        return True
    except Exception as exc:
        logger.error("Failed to index ticket %s: %s", ticket_id, exc)
        return False


def search_similar_tickets(
    text: str,
    top_k: int = 3,
    exclude_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Find the most similar historical tickets for a given query text.

    Parameters
    ----------
    text       : Query ticket text (English).
    top_k      : Number of results to return.
    exclude_id : Ticket ID to exclude (usually the ticket being processed).

    Returns
    -------
    List of dicts with keys: ticket_id, score, summary, category, urgency.
    """
    index = _get_index()
    if index is None:
        return []

    vector = get_embedding(text)
    if vector is None:
        return []

    try:
        # Request a few extra to allow filtering out the current ticket
        fetch_k = top_k + (1 if exclude_id else 0)
        result = index.query(vector=vector, top_k=fetch_k,
                             include_metadata=True)

        similar: List[Dict[str, Any]] = []
        for match in result.get("matches", []):
            if exclude_id and match["id"] == exclude_id:
                continue
            meta = match.get("metadata", {})
            similar.append({
                "ticket_id": match["id"],
                "score":     round(float(match.get("score", 0.0)), 4),
                "summary":   meta.get("summary", "No summary available"),
                "category":  meta.get("primary_category", "Unknown"),
                "urgency":   meta.get("urgency", "Unknown"),
            })
            if len(similar) >= top_k:
                break

        return similar

    except Exception as exc:
        logger.error("Pinecone query failed: %s", exc)
        return []


def format_similar_tickets_context(similar_tickets: List[Dict[str, Any]]) -> str:
    """
    Convert a list of similar ticket dicts into a readable context block
    for inclusion inside an LLM prompt.
    """
    if not similar_tickets:
        return "No similar tickets found."

    lines = []
    for i, t in enumerate(similar_tickets, start=1):
        lines.append(
            f"{i}. [ID: {t['ticket_id']}] "
            f"Category: {t['category']} | Urgency: {t['urgency']}\n"
            f"   Summary: {t['summary']}"
        )
    return "\n".join(lines)
