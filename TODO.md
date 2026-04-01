# Task: Fix KeyError 'urgency' in frontend/app.py

## Plan Steps
- [x] 1. Analyzed files (app.py, tickets.py, services/*): Confirmed nested API response issue
- [x] 2. Edit frontend/app.py: Replace result["key"] → result["data"]["key"] for all API fields (~12 locations)
- [ ] 3. Test frontend: Submit sample ticket, verify metrics/badges render without KeyError
- [ ] 4. Verify backend: Ensure /api/tickets/process returns expected data
- [ ] 5. Complete task

## Follow-up
- Run `streamlit run frontend/app.py` to test
- Backend: `cd backend && uvicorn main:app --reload`

