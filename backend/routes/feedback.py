"""
backend/routes/feedback.py
───────────────────────────
FastAPI router for the feedback loop.

Endpoints
─────────
POST /api/feedback/          — Submit thumbs-up / thumbs-down feedback.
GET  /api/feedback/{ticket_id} — Retrieve all feedback for a ticket.
"""

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.models.ticket import FeedbackInput, FeedbackResponse
from backend.utils.db import FeedbackDB, get_db, get_ticket, save_feedback

router = APIRouter()


@router.post("/", response_model=FeedbackResponse, status_code=201)
def submit_feedback(payload: FeedbackInput, db: Session = Depends(get_db)):
    """
    Store a thumbs-up (rating=1) or thumbs-down (rating=-1) for a ticket.
    Verifies the ticket exists before saving.
    """
    # Validate the ticket exists
    ticket = get_ticket(db, payload.ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket '{payload.ticket_id}' not found.",
        )

    record = save_feedback(db, payload.ticket_id, payload.rating, payload.comment)

    return FeedbackResponse(
        message=(
            "Feedback recorded — thank you!" if payload.rating == 1
            else "Feedback recorded — we will improve!"
        ),
        ticket_id=record.ticket_id,
        rating=record.rating,
    )


@router.get("/{ticket_id}")
async def get_feedback(ticket_id: str, db: Session = Depends(get_db)):
    """Return all feedback entries for the given ticket ID."""
    rows = (
        db.query(FeedbackDB)
        .filter(FeedbackDB.ticket_id == ticket_id)
        .order_by(FeedbackDB.created_at.desc())
        .all()
    )
    return {
        "status": "success",
        "data": [
            {
                "id": row.id,
                "ticket_id": row.ticket_id,
                "rating": row.rating,
                "comment": row.comment,
                "created_at": row.created_at.isoformat() if row.created_at else "",
            }
            for row in rows
        ]
    }
