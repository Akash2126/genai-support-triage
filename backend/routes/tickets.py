"""
FastAPI router for ticket processing.
"""

import json
import uuid
from datetime import datetime
from typing import List, Dict, Any

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from backend.utils.db import list_tickets, get_ticket
from backend.config import GEMINI_MODEL
from backend.models.ticket import TicketInput, TicketResponse, SimilarTicket
from backend.utils.db import get_db, save_ticket
from backend.utils.language import detect_language, needs_translation, translate_to_english
from backend.services.classifier import classify_ticket
from backend.services.sentiment import analyse_sentiment_urgency
from backend.services.sla import predict_sla
from backend.services.escalation import check_escalation
from backend.services.llm_service import generate_response
from embeddings.embedding_service import get_embedding
from rag.rag_pipeline import search_similar_tickets, index_ticket, format_similar_tickets_context
from prompts.prompt_templates import SUMMARY_PROMPT, RESPONSE_GENERATION_PROMPT
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/process", status_code=201)
async def process_ticket(payload: TicketInput, db: Session = Depends(get_db)):
    """
    Process new support ticket through AI pipeline:
    - Language detection & translation
    - Classification, sentiment, urgency
    - Summarization
    - Similar tickets (RAG)
    - Suggested response
    - SLA & escalation
    - Persist & index
    """
    ticket_id = str(uuid.uuid4())
    original_text = payload.text.strip()

    try:
        # Language detection & translation
        lang = detect_language(original_text)
        translated_text = None
        working_text = original_text
        if needs_translation(lang):
            working_text, was_translated = translate_to_english(original_text, None)
            if was_translated:
                translated_text = working_text

        # Classification
        clf = classify_ticket(working_text, None)
        categories = clf["categories"]
        primary_category = clf["primary_category"]

        # Sentiment & urgency
        sa = analyse_sentiment_urgency(working_text, None)
        sentiment = sa["sentiment"]
        sentiment_score = sa["sentiment_score"]
        urgency = sa["urgency"]
        urgency_reason = sa["urgency_reason"]

        # Summarization
        summary_prompt = SUMMARY_PROMPT.format(ticket_text=working_text)
        summary = generate_response(summary_prompt)

        # Similar tickets
        similar_raw = search_similar_tickets(working_text, top_k=3, exclude_id=ticket_id)
        similar_objs = [
            SimilarTicket(
                ticket_id=t["ticket_id"],
                summary=t["summary"],
                category=t["category"],
                score=t["score"],
            ) for t in similar_raw
        ]

        # Suggested response
        context = format_similar_tickets_context(similar_raw)
        response_prompt = RESPONSE_GENERATION_PROMPT.format(
            ticket_text=working_text,
            category=primary_category,
            urgency=urgency,
            sentiment=sentiment,
            similar_tickets_context=context,
        )
        suggested_response = generate_response(response_prompt)

        # SLA
        sla_hours, sla_deadline = predict_sla(primary_category, urgency)

        # Escalation
        is_escalated, escalation_reason = check_escalation(
            urgency, sentiment, sentiment_score, primary_category, summary, None
        )

        # Persist
        now = datetime.utcnow()
        ticket_data = {
    "ticket_id": ticket_id,
    "original_text": original_text,
    "translated_text": translated_text,
    "language": lang,
    "categories": categories,
    "primary_category": primary_category,
    "confidence_score": clf["confidence"],  
    "sentiment": sentiment,
    "sentiment_score": sentiment_score,
    "sentiment_confidence": sa["sentiment_confidence"],
    "urgency": urgency,
    "urgency_reason": urgency_reason,
    "summary": summary,
    "suggested_response": suggested_response,
    "sla_hours": sla_hours,
    "sla_deadline": sla_deadline,
    "is_escalated": is_escalated,
    "escalation_reason": escalation_reason,
    "status": "Open",
    "created_at": now,
    "updated_at": now,
}
        save_ticket(db, ticket_data)

        # Index
        index_ticket(
            ticket_id=ticket_id,
            text=working_text,
            metadata={
                "primary_category": primary_category,
                "urgency": urgency,
                "sentiment": sentiment,
                "summary": summary,
            },
        )

        # Response
        response_data = TicketResponse(
            ticket_id=ticket_id,
            original_text=original_text,
            translated_text=translated_text,
            language=lang,
            categories=categories,
            primary_category=primary_category,
            confidence_score=clf["confidence"],
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            sentiment_confidence=sa["sentiment_confidence"],
            urgency=urgency,
            urgency_reason=urgency_reason,
            summary=summary,
            suggested_response=suggested_response,
            sla_hours=sla_hours,
            sla_deadline=sla_deadline,
            is_escalated=is_escalated,
            escalation_reason=escalation_reason,
            similar_tickets=similar_objs,
            created_at=now,
        )

        return {"status": "success", "data": response_data.dict()}
    except Exception as e:
        logger.error(f"Ticket processing failed for {ticket_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))   # 👈 CHANGE THIS

@router.get("/", response_model=dict)
async def get_tickets(limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    """Paginated list of tickets."""
    rows = list_tickets(db, limit=limit, offset=offset)
    result = []
    for r in rows:
        try:
            cats = json.loads(r.categories) if r.categories else []
        except:
            cats = [r.categories] if r.categories else []
        result.append(
            {
                "ticket_id": r.ticket_id,
                "primary_category": r.primary_category,
                "urgency": r.urgency,
                "sentiment": r.sentiment,
                "summary": r.summary,
                "is_escalated": r.is_escalated,
                "status": r.status,
                "created_at": r.created_at,
            }
        )
    return {"status": "success", "data": result}

@router.get("/{ticket_id}", response_model=dict)
async def get_single_ticket(ticket_id: str, db: Session = Depends(get_db)):
    """Fetch single ticket."""
    record = get_ticket(db, ticket_id)
    if not record:
        raise HTTPException(status_code=404, detail="Ticket not found.")
    return {"status": "success", "data": record.__dict__}

