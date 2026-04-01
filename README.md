# 🎫 GenAI Support Ticket Triage System

> **AI-powered support ticket analysis** — multi-label classification, sentiment & urgency detection, RAG-based response generation, SLA prediction, multilingual support, and an analytics dashboard.

---

## 📸 Feature Overview

| Feature | Description |
|---|---|
| 🏷️ **Multi-label Classification** | Gemini LLM + keyword fallback |
| 😊 **Sentiment & Urgency Detection** | Scores from −1.0 to +1.0; High / Medium / Low |
| 🔍 **RAG Pipeline** | Sentence-Transformer embeddings → Pinecone vector search |
| 💬 **Suggested Response Generation** | Context-aware via Gemini with similar-ticket context |
| 📝 **Ticket Summarisation** | 1–2 line AI summary |
| ⏱️ **SLA Prediction** | Rule-based with urgency multipliers |
| 🌐 **Multilingual Support** | English, Hindi (Devanagari), Hinglish |
| 📊 **Analytics Dashboard** | Plotly charts in Streamlit |
| 🗳️ **Feedback Loop** | Thumbs up / down stored in SQLite |
| 🚨 **Auto Escalation** | High urgency, negative sentiment, critical category |

---

## 🏗️ Project Structure

```
genai-support-triage/
│
├── backend/
│   ├── main.py                  # FastAPI app entry point
│   ├── config.py                # Centralised settings (env vars)
│   ├── routes/
│   │   ├── tickets.py           # POST /api/tickets/process, GET /api/tickets/
│   │   ├── dashboard.py         # GET /api/dashboard/stats
│   │   └── feedback.py          # POST /api/feedback/
│   ├── services/
│   │   ├── classifier.py        # Multi-label classification
│   │   ├── sentiment.py         # Sentiment & urgency detection
│   │   ├── sla.py               # SLA prediction logic
│   │   └── escalation.py        # Auto-escalation engine
│   ├── models/
│   │   └── ticket.py            # Pydantic request / response schemas
│   └── utils/
│       ├── db.py                # SQLAlchemy ORM + CRUD helpers
│       └── language.py          # Language detection & translation
│
├── frontend/
│   └── app.py                   # Streamlit UI (3 pages)
│
├── embeddings/
│   └── embedding_service.py     # Sentence-Transformer singleton
│
├── rag/
│   └── rag_pipeline.py          # Pinecone index + query + context formatter
│
├── prompts/
│   └── prompt_templates.py      # All LLM prompt templates
│
├── database/
│   └── db.sqlite3               # Auto-created on first run
│
├── seed_data.py                 # One-time demo data seeder
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Prerequisites

| Tool | Version |
|---|---|
| Python | 3.10+ |
| pip | latest |
| Git | any |

---

## 🚀 Quick Start

### 1 — Clone & set up a virtual environment

```bash
git clone <your-repo-url>
cd genai-support-triage

python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⏳ First install downloads the `all-MiniLM-L6-v2` model (~90 MB). Subsequent runs use the cached version.

### 3 — Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and fill in your API keys:

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=us-east-1
PINECONE_INDEX_NAME=support-tickets
```

#### 🔑 Getting API Keys

**Google Gemini API Key**
1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Sign in with a Google account
3. Click **Create API Key**
4. Copy the key into `.env`

**Pinecone API Key**
1. Sign up at [pinecone.io](https://www.pinecone.io/) (free tier available)
2. Go to **API Keys** in the sidebar
3. Copy your key into `.env`
4. Note your **Environment** (e.g. `us-east-1`) and set `PINECONE_ENVIRONMENT`

> 💡 **The system works without API keys!** It falls back to keyword-based classification and heuristic sentiment detection. RAG / suggested responses also degrade gracefully.

### 4 — (Optional) Seed demo data

Pre-populate 15 realistic tickets so the dashboard and RAG feature have data immediately:

```bash
python seed_data.py
```

### 5 — Start the FastAPI backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Verify at: [http://localhost:8000/health](http://localhost:8000/health)

Interactive API docs: [http://localhost:8000/docs](http://localhost:8000/docs)

### 6 — Start the Streamlit frontend

Open a **new terminal** (keep the backend running):

```bash
cd genai-support-triage   # project root
streamlit run frontend/app.py
```

The UI opens automatically at [http://localhost:8501](http://localhost:8501)

---

## 🖥️ Using the Application

### 🎫 Submit Ticket Page
1. Type (or paste) a support ticket in the text area
2. Try one of the **sample tickets** from the expander for a quick demo
3. Click **🚀 Analyse Ticket**
4. View the full analysis: categories, urgency, sentiment, SLA, AI response, similar tickets
5. Submit 👍 / 👎 feedback at the bottom

### 📊 Dashboard Page
- KPI cards: total, open, escalated tickets and average SLA
- Category distribution bar chart
- Urgency and sentiment doughnut charts
- Recent tickets table

### 📋 All Tickets Page
- Browse all processed tickets with filters (category, urgency, sentiment)
- Expand any ticket for full details

---

## 🔌 API Reference

### Process a Ticket
```http
POST /api/tickets/process
Content-Type: application/json

{
  "text": "I was charged twice this month, please refund!"
}
```

**Response**
```json
{
  "ticket_id": "uuid",
  "categories": ["Billing", "Refund"],
  "primary_category": "Billing",
  "urgency": "High",
  "sentiment": "Negative",
  "sentiment_score": -0.82,
  "summary": "Customer reports a duplicate billing charge and requests a refund.",
  "suggested_response": "...",
  "sla_hours": 12,
  "sla_deadline": "2025-01-15T14:00:00",
  "is_escalated": true,
  "escalation_reason": "...",
  "similar_tickets": [...]
}
```

### Dashboard Stats
```http
GET /api/dashboard/stats
```

### Submit Feedback
```http
POST /api/feedback/
Content-Type: application/json

{
  "ticket_id": "uuid",
  "rating": 1,
  "comment": "Very accurate!"
}
```

### List Tickets
```http
GET /api/tickets/?limit=50&offset=0
```

---

## 🧩 Architecture

```
User (Streamlit UI)
        │
        │ HTTP POST /api/tickets/process
        ▼
FastAPI Backend
        │
        ├─ Language Detection (langdetect + heuristics)
        │         └─ Translation (Gemini, if needed)
        │
        ├─ Classification (Gemini → JSON → validated)
        │         └─ Keyword fallback
        │
        ├─ Sentiment & Urgency (Gemini → JSON → validated)
        │         └─ Keyword fallback
        │
        ├─ Summarisation (Gemini)
        │
        ├─ RAG Pipeline
        │   ├─ Encode ticket (all-MiniLM-L6-v2)
        │   ├─ Query Pinecone (top-3 cosine similarity)
        │   └─ Format context string
        │
        ├─ Response Generation (Gemini + RAG context)
        │
        ├─ SLA Prediction (rule-based)
        │
        ├─ Auto Escalation (rule engine + optional Gemini reason)
        │
        ├─ Persist → SQLite (via SQLAlchemy)
        └─ Index  → Pinecone (upsert embedding)
```

---

## ⚙️ SLA Rules

| Category | Base SLA |
|---|---|
| Password Reset | 12 hours |
| Billing / Account | 24 hours |
| Bug Report | 36 hours |
| Technical / Refund | 48 hours |
| Shipping / General / Other | 72 hours |
| Feature Request | 168 hours (1 week) |

**Urgency multipliers:** High → ×0.5 · Medium → ×1.0 · Low → ×1.5

---

## 🚨 Escalation Rules

A ticket is auto-escalated when **any** of these conditions are met:

1. `urgency == "High"`
2. `sentiment == "Negative"` AND `sentiment_score ≤ −0.5`
3. `primary_category` ∈ {Billing, Technical, Bug Report, Account} AND `urgency ≠ "Low"`

---

## 🌐 Multilingual Support

| Input Language | Detection Method | Action |
|---|---|---|
| English | Default | Processed directly |
| Hindi (Devanagari) | Unicode range check | Translated to English via Gemini |
| Hinglish (Latin script) | Keyword ratio heuristic | Translated to English via Gemini |

---

## 🛠️ Troubleshooting

**Backend won't start**
```bash
# Make sure you're in the project root with venv activated
uvicorn backend.main:app --reload
```

**`ModuleNotFoundError: No module named 'backend'`**
```bash
# Run from the project root directory
cd genai-support-triage
uvicorn backend.main:app --reload
```

**Embedding model download is slow**
The `all-MiniLM-L6-v2` model (~90 MB) downloads on first use and is then cached in `~/.cache/torch/sentence_transformers/`.

**Pinecone index creation takes time**
Serverless index creation typically takes 30–60 seconds on first run. Subsequent runs reuse the existing index.

**`GEMINI_API_KEY` quota errors**
The free tier has rate limits. Consider adding a short `time.sleep(1)` between requests in `seed_data.py` if you hit quota errors.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `fastapi` | REST API framework |
| `uvicorn` | ASGI server |
| `streamlit` | Frontend UI |
| `google-generativeai` | Gemini LLM |
| `sentence-transformers` | Dense text embeddings |
| `pinecone` | Vector database |
| `SQLAlchemy` | ORM for SQLite |
| `plotly` | Interactive charts |
| `langdetect` | Language identification |
| `python-dotenv` | Environment variable loading |
| `pydantic` | Data validation |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Commit your changes: `git commit -m 'feat: add my feature'`
4. Push to the branch: `git push origin feature/my-feature`
5. Open a Pull Request

---

## 📄 License

MIT License — see `LICENSE` for details.

---

*Built with ❤️ using FastAPI · Streamlit · Gemini · Pinecone · Sentence Transformers*
