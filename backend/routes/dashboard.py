"""
FastAPI router for dashboard endpoints.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.utils.db import get_db, get_dashboard_stats
from backend.models.ticket import DashboardStats

router = APIRouter()

@router.get("/stats")
async def dashboard_stats(db: Session = Depends(get_db)):
    """
    Return aggregated ticket statistics:
    - Total / open / escalated ticket counts
    - Category, urgency, sentiment distributions
    - Average SLA hours
    - Recent tickets
    """
    stats = get_dashboard_stats(db)
    return {"status": "success", "data": stats}

