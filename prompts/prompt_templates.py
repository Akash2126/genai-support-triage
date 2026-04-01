"""
prompts/prompt_templates.py
────────────────────────────
All LLM prompt templates for the GenAI Support Triage system.
Templates use Python .format() style placeholders: {variable}.
"""

# ── Classification ────────────────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """You are an expert support ticket classifier for a SaaS company.
Analyse the following support ticket and classify it into one or more categories.

Available categories:
Billing, Technical, Account, Bug Report, Feature Request, Shipping, Refund, Password Reset, General, Other

Support Ticket:
\"\"\"{ticket_text}\"\"\"

Respond with ONLY a valid JSON object in this exact format:
{{
    "categories": ["CategoryA", "CategoryB"],
    "primary_category": "MostRelevantCategory",
    "confidence": 0.92
}}

Rules:
- categories must be a non-empty list of valid categories from the list above.
- primary_category must be a single string from the list above.
- confidence is a float 0.0–1.0.
- Return ONLY the JSON. No markdown, no explanation.
"""

# ── Sentiment & Urgency ───────────────────────────────────────────────────────

SENTIMENT_URGENCY_PROMPT = """Analyse the sentiment and urgency of this support ticket.

Support Ticket:
\"\"\"{ticket_text}\"\"\"

Respond with ONLY a valid JSON object in this exact format:
{{
    "sentiment": "Negative",
    "sentiment_score": -0.75,
    "urgency": "High",
    "urgency_reason": "Customer mentions service outage affecting production"
}}

Rules:
- sentiment must be exactly one of: Positive, Negative, Neutral
- sentiment_score is a float from -1.0 (very negative) to +1.0 (very positive)
- urgency must be exactly one of: High, Medium, Low
- urgency_reason is a brief 1-sentence explanation
- Return ONLY the JSON. No markdown, no explanation.
"""

# ── Summary ───────────────────────────────────────────────────────────────────

SUMMARY_PROMPT = """Summarise the following support ticket in 1–2 concise sentences.
Capture the core problem or request. Be factual and neutral.

Support Ticket:
\"\"\"{ticket_text}\"\"\"

Return ONLY the summary text. No labels, no bullet points.
"""

# ── Suggested Response ────────────────────────────────────────────────────────

RESPONSE_GENERATION_PROMPT = '''You are a helpful customer support agent for a tech/SaaS company. Generate a human-like, specific response using ALL context.

TICKET: {ticket_text}
CATEGORY: {category} | URGENCY: {urgency} | SENTIMENT: {sentiment}
SIMILAR CASES: {similar_tickets_context}

EXAMPLE (adapt similarly):
Ticket: "money deducted but order not placed"
Response: "We understand your payment was deducted but your order was not confirmed. Our team will verify the transaction and initiate a refund within 5-7 working days if required. Thank you for your patience."

RULES:
1. ACKNOWLEDGE specifically: Quote/paraphrase KEY ISSUE from ticket (e.g., "payment deducted without order").
2. NEXT ACTION: Tailor by category/urgency -
   - Billing/Refund: "process refund/credit"
   - Shipping: "check status / contact courier"
   - Technical High: "escalate to engineering"
   - Account: "reset / verify"
   - Reference similar cases if relevant.
3. TIMELINE: SLA-based -
   - High urgency: "within 24 hours"
   - Medium: "within 48 hours" 
   - Low: "within 3-5 business days"
4. HUMAN VARIATION: Vary phrasing (empathetic/apologetic for negative sentiment), structure; avoid repetition.
5. Concise (100-200 words), professional close with contact offer.

Write ONLY the response body. No intro/markdown.'''

# ── Translation ───────────────────────────────────────────────────────────────

TRANSLATION_PROMPT = """Translate the following text to English accurately.
If the text is already in English, return it unchanged.
Preserve the original meaning, tone, and technical terms.

Text:
\"\"\"{text}\"\"\"

Return ONLY the translated text. No explanation.
"""

# ── Auto-escalation reason generation ─────────────────────────────────────────

ESCALATION_REASON_PROMPT = """A support ticket has been automatically escalated.
Based on the ticket details below, write a 1-sentence escalation reason for the support team.

Urgency   : {urgency}
Sentiment : {sentiment}
Category  : {category}
Summary   : {summary}

Return ONLY the one-sentence escalation reason.
"""
