"""
frontend/app.py
────────────────
Streamlit frontend for the GenAI Support Ticket Triage System.

Pages
─────
1. 🎫 Submit Ticket  — Analyse a new support ticket
2. 📊 Dashboard      — Analytics overview
3. 📋 All Tickets    — Browse historical tickets
"""

from __future__ import annotations

import os
import requests
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ── Configuration ─────────────────────────────────────────────────────────────

BACKEND_URL = os.getenv("FRONTEND_BACKEND_URL", "http://localhost:8000")

# ── Page Setup ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GenAI Support Triage",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%); }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .metric-card h2 { font-size: 2.5rem; margin: 0; }
    .metric-card p  { margin: 5px 0 0; opacity: 0.9; }

    /* Result cards */
    .result-card {
        background: #1e1e2e;
        border: 1px solid #3a3a5c;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        color: #cdd6f4;
    }
    .result-card .label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #89b4fa;
        margin-bottom: 4px;
    }
    .result-card .value { font-size: 1.1rem; font-weight: 600; }

    /* Badge */
    .badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 2px;
    }
    .badge-high     { background: #f38ba8; color: #1e1e2e; }
    .badge-medium   { background: #fab387; color: #1e1e2e; }
    .badge-low      { background: #a6e3a1; color: #1e1e2e; }
    .badge-negative { background: #f38ba8; color: #1e1e2e; }
    .badge-positive { background: #a6e3a1; color: #1e1e2e; }
    .badge-neutral  { background: #89dceb; color: #1e1e2e; }
    .badge-escalated{ background: #cba6f7; color: #1e1e2e; }
    .badge-cat      { background: #89b4fa; color: #1e1e2e; }

    /* Escalation banner */
    .escalation-banner {
        background: linear-gradient(90deg, #f38ba8, #fab387);
        border-radius: 8px;
        padding: 12px 16px;
        color: #1e1e2e;
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 16px;
    }

    /* Divider */
    hr { border-color: #3a3a5c; margin: 24px 0; }

    /* Suggested response box */
    .response-box {
        background: #181825;
        border-left: 4px solid #89b4fa;
        border-radius: 0 8px 8px 0;
        padding: 16px;
        color: #cdd6f4;
        line-height: 1.7;
        white-space: pre-wrap;
    }
</style>
""", unsafe_allow_html=True)


# ── API helpers ───────────────────────────────────────────────────────────────

def api_process_ticket(text: str) -> dict | None:
    try:
        res = requests.post(
            f"{BACKEND_URL}/api/tickets/process",
            json={"text": text},
            timeout=60,
        )
        res.raise_for_status()
        return res.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to the backend. Make sure `uvicorn backend.main:app` is running.")
    except requests.exceptions.HTTPError as e:
        st.error(f"❌ API error: {e.response.text}")
    except Exception as e:
        st.error(f"❌ Unexpected error: {e}")
    return None


def api_dashboard_stats() -> dict | None:
    try:
        res = requests.get(f"{BACKEND_URL}/api/dashboard/stats", timeout=10)
        res.raise_for_status()
        return res.json()
    except Exception:
        return None


def api_list_tickets(limit: int = 50) -> list | None:
    try:
        res = requests.get(f"{BACKEND_URL}/api/tickets/?limit={limit}", timeout=10)
        res.raise_for_status()
        return res.json()
    except Exception:
        return None


def api_submit_feedback(ticket_id: str, rating: int, comment: str = "") -> bool:
    try:
        res = requests.post(
            f"{BACKEND_URL}/api/feedback/",
            json={"ticket_id": ticket_id, "rating": rating, "comment": comment},
            timeout=10,
        )
        res.raise_for_status()
        return True
    except Exception:
        return False


# ── Utility renderers ─────────────────────────────────────────────────────────

def urgency_badge(urgency: str) -> str:
    cls = {"High": "badge-high", "Medium": "badge-medium", "Low": "badge-low"}.get(urgency, "badge-low")
    return f'<span class="badge {cls}">{urgency}</span>'

def sentiment_badge(sentiment: str) -> str:
    cls = {"Negative": "badge-negative", "Positive": "badge-positive", "Neutral": "badge-neutral"}.get(sentiment, "badge-neutral")
    return f'<span class="badge {cls}">{sentiment}</span>'

def category_badge(cat: str) -> str:
    return f'<span class="badge badge-cat">{cat}</span>'


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🎫 Support Triage")
    st.markdown("**AI-Powered Ticket Analysis**")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🎫 Submit Ticket", "📊 Dashboard", "📋 All Tickets"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Tech Stack**")
    st.markdown("🤖 Gemini 1.5 Flash\n\n🔍 Pinecone RAG\n\n🧠 MiniLM Embeddings\n\n💾 SQLite")
    st.markdown("---")

    # Backend health indicator
    try:
        h = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if h.status_code == 200:
            st.success("✅ Backend Online")
        else:
            st.error("❌ Backend Error")
    except Exception:
        st.error("❌ Backend Offline")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Submit Ticket
# ══════════════════════════════════════════════════════════════════════════════

if page == "🎫 Submit Ticket":
    st.title("🎫 Submit Support Ticket")
    st.markdown("Enter a support ticket below and our AI will analyse it instantly.")

    # ── Sample tickets for quick demo ─────────────────────────────────────────
    with st.expander("💡 Try a sample ticket"):
        samples = {
            "Billing Issue":      "I was charged twice for my subscription last month. I need a refund immediately. This is unacceptable!",
            "Technical Problem":  "The app keeps crashing whenever I try to export my data to CSV. This is blocking our entire team from working.",
            "Password Reset":     "Hi, I forgot my password and I'm unable to login to my account. Can you please help me reset it?",
            "Feature Request":    "It would be great if you could add dark mode support to the mobile app. Many users have been requesting this.",
            "Hinglish Ticket":    "Mera account band ho gaya hai aur mujhe urgent help chahiye. Payment bhi ho gayi lekin access nahi aa raha.",
        }
        selected = st.selectbox("Choose a sample:", list(samples.keys()))
        if st.button("Load Sample"):
            st.session_state["ticket_text"] = samples[selected]

    # ── Ticket input ──────────────────────────────────────────────────────────
    ticket_text = st.text_area(
        "Support Ticket Text",
        value=st.session_state.get("ticket_text", ""),
        height=160,
        placeholder="Describe the issue here … (supports English and Hindi/Hinglish)",
        key="ticket_input",
    )

    col1, col2 = st.columns([1, 5])
    with col1:
        analyse_btn = st.button("🚀 Analyse Ticket", type="primary", use_container_width=True)
    with col2:
        if st.button("🗑️ Clear", use_container_width=False):
            st.session_state["ticket_text"] = ""
            st.rerun()

    # ── Processing & results ──────────────────────────────────────────────────
    if analyse_btn:
        if not ticket_text.strip():
            st.warning("⚠️ Please enter some ticket text before analysing.")
        else:
            with st.spinner("🤖 AI is analysing your ticket …"):
                result = api_process_ticket(ticket_text)

            if result:
                st.session_state["last_result"] = result
                st.success("✅ Analysis complete!")

    # Display cached result
    result = st.session_state.get("last_result")
    if result:
        st.markdown("---")

        # ── Escalation banner ─────────────────────────────────────────────────
        if result["data"].get("is_escalated"):
            st.markdown(
                f'<div class="escalation-banner">🚨 AUTO-ESCALATED — '
                f'{result["data"].get("escalation_reason", "High priority detected")}</div>',
                unsafe_allow_html=True,
            )

        # ── Language info ─────────────────────────────────────────────────────
        if result["data"].get("language") not in ("en", None):
            st.info(f"🌐 Detected language: **{result["data"].get('language')}** — translated to English for analysis.")

        # ── Top-level metrics ─────────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f'<div class="metric-card"><h2>{result["data"]["urgency"]}</h2><p>Urgency</p></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="metric-card"><h2>{result["data"]["sentiment"]}</h2><p>Sentiment</p></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><h2>{result["data"]["sla_hours"]}h</h2><p>SLA Target</p></div>',
                unsafe_allow_html=True,
            )
        with c4:
            sla_dt = result["data"].get("sla_deadline", "")
            if sla_dt:
                try:
                    sla_dt = datetime.fromisoformat(sla_dt).strftime("%d %b %H:%M")
                except Exception:
                    pass
            st.markdown(
                f'<div class="metric-card"><h2 style="font-size:1.4rem">{sla_dt}</h2><p>SLA Deadline (UTC)</p></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Two-column detail layout ──────────────────────────────────────────
        left, right = st.columns([1, 1])

        with left:
            st.markdown("#### 🏷️ Classification")
            cats_html = " ".join(category_badge(c) for c in result["data"].get("categories", []))
            st.markdown(
                f'<div class="result-card">'
                f'<div class="label">Primary Category</div>'
                f'<div class="value">{result["data"]["primary_category"]} (conf: {result["data"]["confidence_score"]*100:.0f}%)</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="result-card">'
                f'<div class="label">All Categories</div>'
                f'<div class="value">{cats_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown("#### 🔍 Sentiment & Urgency")
            st.markdown(
                f'<div class="result-card">'
                f'<div class="label">Sentiment</div>'
                f'<div class="value">{sentiment_badge(result["data"]["sentiment"])} '
                f'(score: {result["data"]["sentiment_score"]:.2f}, conf: {result["data"]["sentiment_confidence"]*100:.0f}%)</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="result-card">'
                f'<div class="label">Urgency</div>'
                f'<div class="value">{urgency_badge(result["data"]["urgency"])}'
                f'<br><small style="color:#a6adc8">{result["data"].get("urgency_reason","")}</small>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        with right:
            st.markdown("#### 📝 AI Summary")
            st.markdown(
                f'<div class="result-card"><div class="value" style="line-height:1.7">'
                f'{result["data"]["summary"]}</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown("#### 💬 Suggested Response")
            st.markdown(
                f'<div class="response-box">{result["data"]["suggested_response"]}</div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Similar Tickets ───────────────────────────────────────────────────
        similar = result["data"].get("similar_tickets", [])
        if similar:
            st.markdown("#### 🔗 Similar Historical Tickets")
            for t in similar:
                score_pct = int(t["score"] * 100)
                st.markdown(
                    f'<div class="result-card">'
                    f'<div class="label">ID: {t["ticket_id"]} | '
                    f'Category: {t["category"]} | Match: {score_pct}%</div>'
                    f'<div class="value">{t["summary"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("ℹ️ No similar tickets found yet. More will appear as the system processes more tickets.")

        # ── Ticket ID & Feedback ──────────────────────────────────────────────
        st.markdown("---")
        st.markdown(f"**Ticket ID:** `{result["data"]['ticket_id']}`")

        st.markdown("#### 🗳️ Was this analysis helpful?")
        fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 5])
        with fb_col1:
            if st.button("👍 Helpful", key="thumb_up"):
                if api_submit_feedback(result["data"]["ticket_id"], 1):
                    st.success("Thanks for your feedback!")
        with fb_col2:
            if st.button("👎 Not Helpful", key="thumb_down"):
                comment = st.text_input("Tell us why (optional):", key="fb_comment")
                if api_submit_feedback(result["data"]["ticket_id"], -1, comment):
                    st.success("Thanks! We'll use this to improve.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Dashboard
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Dashboard":
    st.title("📊 Analytics Dashboard")

    stats = api_dashboard_stats()

    if not stats:
        st.warning("⚠️ Could not load dashboard data. Is the backend running?")
        st.stop()

    if stats["total_tickets"] == 0:
        st.info("📭 No tickets yet. Submit your first ticket on the **🎫 Submit Ticket** page!")
        st.stop()

    # ── Top KPI row ───────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("📩 Total Tickets",    stats["total_tickets"])
    with k2:
        st.metric("🟡 Open Tickets",     stats["open_tickets"])
    with k3:
        st.metric("🚨 Escalated",        stats["escalated_tickets"])
    with k4:
        st.metric("⏱️ Avg SLA (hrs)",    f"{stats['avg_sla_hours']:.1f}")

    st.markdown("---")

    # ── Charts ────────────────────────────────────────────────────────────────
    chart_col1, chart_col2, chart_col3 = st.columns(3)

    CATERPILLAR_COLORS = px.colors.qualitative.Pastel

    with chart_col1:
        st.markdown("#### 🏷️ Category Distribution")
        cat_df = pd.DataFrame(
            list(stats["category_dist"].items()),
            columns=["Category", "Count"],
        ).sort_values("Count", ascending=False)

        fig = px.bar(
            cat_df, x="Count", y="Category",
            orientation="h",
            color="Category",
            color_discrete_sequence=CATERPILLAR_COLORS,
            template="plotly_dark",
        )
        fig.update_layout(
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=10, b=0),
            height=300,
        )
        st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        st.markdown("#### ⚡ Urgency Levels")
        urg_df = pd.DataFrame(
            list(stats["urgency_dist"].items()),
            columns=["Urgency", "Count"],
        )
        colors = {"High": "#f38ba8", "Medium": "#fab387", "Low": "#a6e3a1"}
        fig2 = px.pie(
            urg_df, values="Count", names="Urgency",
            color="Urgency",
            color_discrete_map=colors,
            hole=0.4,
            template="plotly_dark",
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=10, b=0),
            height=300,
        )
        st.plotly_chart(fig2, use_container_width=True)

    with chart_col3:
        st.markdown("#### 😊 Sentiment Breakdown")
        sen_df = pd.DataFrame(
            list(stats["sentiment_dist"].items()),
            columns=["Sentiment", "Count"],
        )
        s_colors = {"Positive": "#a6e3a1", "Negative": "#f38ba8", "Neutral": "#89dceb"}
        fig3 = px.pie(
            sen_df, values="Count", names="Sentiment",
            color="Sentiment",
            color_discrete_map=s_colors,
            hole=0.4,
            template="plotly_dark",
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=10, b=0),
            height=300,
        )
        st.plotly_chart(fig3, use_container_width=True)

    # ── Recent tickets table ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("#### 🕒 Recent Tickets")

    recent = stats.get("recent_tickets", [])
    if recent:
        df = pd.DataFrame(recent)[
            ["ticket_id", "primary_category", "urgency", "sentiment",
             "is_escalated", "summary", "created_at"]
        ].rename(columns={
            "ticket_id":        "ID",
            "primary_category": "Category",
            "urgency":          "Urgency",
            "sentiment":        "Sentiment",
            "is_escalated":     "Escalated",
            "summary":          "Summary",
            "created_at":       "Created At",
        })
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("No recent tickets.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — All Tickets
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📋 All Tickets":
    st.title("📋 All Tickets")

    limit = st.slider("Show last N tickets", 10, 200, 50, step=10)

    tickets_data = api_list_tickets(limit=limit)

    if not tickets_data:
        st.info("📭 No tickets found. Submit your first ticket on the **🎫 Submit Ticket** page!")
        st.stop()

    # ── Filter bar ────────────────────────────────────────────────────────────
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        all_cats = sorted(set(t["primary_category"] for t in tickets_data))
        sel_cat  = st.multiselect("Category", all_cats, default=[])
    with fc2:
        sel_urg  = st.multiselect("Urgency",  ["High", "Medium", "Low"], default=[])
    with fc3:
        sel_sen  = st.multiselect("Sentiment", ["Positive", "Negative", "Neutral"], default=[])

    filtered = tickets_data
    if sel_cat:
        filtered = [t for t in filtered if t["primary_category"] in sel_cat]
    if sel_urg:
        filtered = [t for t in filtered if t["urgency"] in sel_urg]
    if sel_sen:
        filtered = [t for t in filtered if t["sentiment"] in sel_sen]

    st.markdown(f"**Showing {len(filtered)} ticket(s)**")

    if not filtered:
        st.warning("No tickets match your filters.")
        st.stop()

    # ── Ticket cards ──────────────────────────────────────────────────────────
    for ticket in filtered:
        with st.expander(
            f"🎫 {ticket['ticket_id'][:8]}… | "
            f"{ticket['primary_category']} | "
            f"{ticket['urgency']} | "
            f"{ticket['sentiment']}"
            + (" 🚨" if ticket["is_escalated"] else ""),
        ):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Category:** {ticket['primary_category']}")
                st.markdown(f"**Urgency:** {ticket['urgency']}")
                st.markdown(f"**Sentiment:** {ticket['sentiment']}")
            with c2:
                st.markdown(f"**Status:** {ticket['status']}")
                st.markdown(f"**Escalated:** {'Yes 🚨' if ticket['is_escalated'] else 'No'}")
                created = ticket.get("created_at", "")
                if created:
                    try:
                        created = datetime.fromisoformat(created).strftime("%d %b %Y %H:%M UTC")
                    except Exception:
                        pass
                st.markdown(f"**Created:** {created}")

            st.markdown(f"**Summary:** {ticket['summary']}")
            st.caption(f"Full ID: `{ticket['ticket_id']}`")
