# Prewise LeadFlow — AI Engineer Intern take-home

A FastAPI prototype for capturing inbound leads from multiple sources, qualifying and scoring them, storing the resulting context, and creating a human-reviewed next action.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Interactive API documentation is available at /docs.

## Two acquisition routes

- Website form: POST /api/leads/webform
- Partner JSON webhook: POST /api/leads/partner-webhook with an HMAC-SHA256 signature
- Event/partner CSV import: POST /api/leads/import-csv

## Qualification and routing

The 0–100 score is an explainable rules-based heuristic, not a trained predictive model. Its reasons are stored with each lead. High-fit, consented leads receive a personalised follow-up draft for human approval. Medium-fit leads are routed to a person; low-fit leads are reviewed for nurture or disqualification. Missing contact permission overrides the score and suppresses outreach. The app never automatically sends email.

SQLite stores lead records and activity history. Unique email keys prevent duplicate lead records. Partner webhooks reject requests unless a shared secret is configured and the HMAC signature verifies.

## Tests

```bash
python -m pytest -q
```

Latest local result: 6 passed. The results and test scope are in TEST_RESULTS.txt.

## Demo

A narrated visual walkthrough (2:15) is linked from the accompanying demo page. It is a visual explanation based on the prototype artefacts, not a live screen recording of a hosted deployment. The actual application can be run locally by following the steps above.

## Demo and security limits

Use synthetic records only. No mail provider is connected, and follow-up approval only records the human approval state; it does not send messages. Before production use, deploy on persistent storage, add authentication/role controls to lead visibility and approval actions, set a strong webhook secret, configure retention and consent policy, and test under real load. The included SQLite database is suitable for this take-home prototype, not a multi-instance production CRM.

The full verified email brief was two-source intake, qualification, storage, scoring, follow-up or human handoff, and a public repository plus deployment/demo link. The Microsoft Form's linked extended rubric was not accessible in the preparation session; review it before treating this as a complete response to any additional criteria.
