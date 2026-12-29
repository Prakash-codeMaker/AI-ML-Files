# Shramii Voice AI Agent — take-home project

A mock-data, bilingual Hindi/English workflow for confirming home-appliance repair visits. The project contains a three-agent workflow, safety-first decision logic, transparent FAQ/price-list retrieval, PostgreSQL and MongoDB adapters, a browser demo, sample test data and automated tests.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m app.demo
python -m app.live_demo --case success --visit-id demo_v01
```

Apply `sql/schema.sql` and `sql/demo_seed.sql` before configuring `DATABASE_URL` and `MONGODB_URI` for persistence runs. Copy `.env.example` to `.env` and add only credentials for services you control.

## Agents

- Calling agent captures confirm/cancel/reschedule, invalid input, no-answer and do-not-call requests.
- Detail agent extracts appliance, issue, nearby landmark and preferred time from Hindi/English text.
- Decision agent confirms only when required details are present, checks slot capacity, and hands uncertain or urgent cases to a human.

## Assignment coverage

The eight required scenarios are included in `tests/test_cases.py`. The mock schedule models 10 visits, three technicians and four waiting-list customers. `data/training_samples.jsonl` contains 10 bilingual examples. `docs/integration-design.md` explains APIs, webhooks, database responsibilities and failure handling.

## Important limitations

This is a synthetic take-home prototype. It does not call real customers. Speech is represented by supplied transcripts; no telephony or ASR provider is connected. LangGraph/LangChain execution requires the listed dependencies and, for model-backed extraction, a configured model key. PostgreSQL/MongoDB service connectivity and hosted LangSmith traces must be verified in an environment with those services and credentials. No cloud trace links are claimed.

The mock FAQ and price list are illustrative only, not Shramii's actual policies or rates. Ambiguous, urgent, unknown-policy and unsafe cases require human review.

## Demo

The browser walkthrough video is supplied separately with the assignment submission package as `Shramii_live_browser_demo.mp4`. The source archive intentionally excludes generated video, local caches and Python bytecode.

See `SUBMISSION_STATUS.md` and `docs/real-integration-checklist.md` before evaluating external integration status.
