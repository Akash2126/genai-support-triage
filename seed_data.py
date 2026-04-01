"""
seed_data.py
One-time seed script for sample tickets.
"""

import sys
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Make sure the project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()

from backend.utils.db import init_db, SessionLocal, save_ticket
from backend.utils.language import detect_language, needs_translation, translate_to_english
from backend.services.classifier import classify_ticket
from backend.services.sentiment import analyse_sentiment_urgency
from backend.services.sla import predict_sla
from backend.services.escalation import check_escalation
from embeddings.embedding_service import get_embedding
from rag.rag_pipeline import index_ticket
from backend.config import GEMINI_API_KEY, GEMINI_MODEL

import uuid
import json
from datetime import datetime

SAMPLE_TICKETS = [
    "I was charged twice for my subscription this month. Please refund the duplicate charge immediately. This is very frustrating.",
    "The mobile app crashes every time I try to open the dashboard on my iPhone 15. Please fix this bug ASAP — it's blocking my whole team.",
    "Hi, I forgot my password and can't login. Could you please send me a reset link?",
    "I'd love to see dark mode added to the desktop application. Many of us work late at night and it would reduce eye strain significantly.",
    "My shipment tracking number shows the package is stuck in transit for 10 days. Order #TRK-9921. Please investigate.",
    "I accidentally bought the annual plan instead of monthly. I need a refund for the price difference.",
    "Getting SSL certificate error when trying to access the API endpoint at api.example.com/v2/data. Error code: SSL_ERROR_RX_RECORD_TOO_LONG",
    "Can you explain how to export data to CSV? I can't find the option in settings.",
    "My account has been suspended without any warning email. I haven't violated any terms. Please restore it urgently.",
    "The bulk import feature doesn't work with UTF-8 encoded CSV files containing Hindi characters. Please add unicode support.",
    "Mera subscription renew nahi ho raha aur payment bhi kat gayi. Koi help karo please — bahut urgent hai!",
    "The payment gateway is returning error 402 for all our enterprise customers. This is causing revenue loss. CRITICAL.",
    "Would it be possible to add Slack integration so we get ticket notifications directly in our workspace channel?",
    "I need an invoice for our Q1 2025 payments for tax purposes. Account ID: ENT-4421.",
    "Two-factor authentication stopped working after the last update. I can't receive the OTP on my registered phone.",
]

def simple_summary(text: str) -> str:
    sentences = text.split(".")
    first = sentences[0].strip() if sentences else text
    if len(first) > 200:
        first = first[:197] + "..."
    return first

def simple_response(category: str, urgency: str) -> str:
    return (
        f"Thank you for contacting support. We have received your {category} "
        f"ticket and classified it as {urgency} priority. Our team will review "
        f"your request and respond within the allotted SLA window."
    )

def seed():
    logger.info("GenAI Support Triage — Seed Script")
    logger.info("Initializing database...")
    init_db()

    gemini = None
    if GEMINI_API_KEY:
        try:
            import google.generativeai as genai
            genai.configure(api_key=GEMINI_API_KEY)
            gemini = genai.GenerativeModel(GEMINI_MODEL)
            logger.info(f"Gemini model '{GEMINI_MODEL}' loaded.")
        except Exception as e:
            logger.warning(f"Gemini unavailable ({e}). Using keyword fallback.")
    else:
        logger.warning("GEMINI_API_KEY not set — using keyword/heuristic fallback for all AI features.")

    db = SessionLocal()
    success_count = 0

    for i, text in enumerate(SAMPLE_TICKETS, start=1):
        logger.info(f"[{i:02d}/{len(SAMPLE_TICKETS)}] Processing: {text[:60]}...")
        try:
            ticket_id = str(uuid.uuid4())

            lang = detect_language(text)
            translated_text = None
            working_text = text
            if needs_translation(lang):
                working_text, was_translated = translate_to_english(text, gemini)
                if was_translated:
                    translated_text = working_text
                    logger.info(f"Translated from '{lang}'")

            clf = classify_ticket(working_text, gemini)
            categories = clf["categories"]
            primary_category = clf["primary_category"]

            sa = analyse_sentiment_urgency(working_text, gemini)
            sentiment       = sa["sentiment"]
            sentiment_score = sa["sentiment_score"]
            urgency         = sa["urgency"]
            urgency_reason  = sa.get("urgency_reason", "")

            summary            = simple_summary(working_text)
            suggested_response = simple_response(primary_category, urgency)

            sla_hours, sla_deadline = predict_sla(primary_category, urgency)

            is_escalated, escalation_reason = check_escalation(
                urgency, sentiment, sentiment_score,
                primary_category, summary, gemini
            )

            now = datetime.utcnow()
            ticket_data = {
                "ticket_id":          ticket_id,
                "original_text":      text,
                "translated_text":    translated_text,
                "language":           lang,
                "categories":         json.dumps(categories),
                "primary_category":   primary_category,
                "sentiment":          sentiment,
                "sentiment_score":    sentiment_score,
                "urgency":            urgency,
                "urgency_reason":     urgency_reason,
                "summary":            summary,
                "suggested_response": suggested_response,
                "sla_hours":          sla_hours,
                "sla_deadline":       sla_deadline,
                "is_escalated":       is_escalated,
                "escalation_reason":  escalation_reason,
                "status":             "Open",
                "created_at":         now,
                "updated_at":         now,
            }
            save_ticket(db, ticket_data)

            index_ticket(
                ticket_id=ticket_id,
                text=working_text,
                metadata={
                    "primary_category": primary_category,
                    "urgency":          urgency,
                    "sentiment":        sentiment,
                    "summary":          summary,
                },
            )

            logger.info(f"Category={primary_category} | Urgency={urgency} | Sentiment={sentiment} | Escalated={is_escalated}")
            success_count += 1

        except Exception as exc:
            logger.error(f"Failed to process ticket {i}: {exc}")

    db.close()
    logger.info(f"Seed complete — {success_count}/{len(SAMPLE_TICKETS)} tickets inserted.")

if __name__ == "__main__":
    seed()

