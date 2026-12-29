# Voice AI Agent — Shramii take-home

A mock-data, bilingual Hindi/English workflow for confirming home-appliance repair visits. This prototype has three agents, conservative decision logic, FAQ / mock-price retrieval, PostgreSQL and MongoDB adapters, an interactive browser demo, test data and automated tests.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m app.demo
python -m app.live_demo --case success --visit-id demo_v01
python -m app.live_demo --case urgent --visit-id demo_v02
```

Open `demo/index.html` in a browser for the interactive scenario / schedule demo. The deterministic agent path runs without API credentials. If LangGraph is installed, `build_graph()` compiles the actual `StateGraph`; otherwise an offline fallback supports logic testing. The optional LangChain model path activates when `OPENAI_API_KEY` is present.

## Assignment deliverables

- [Standalone flow diagram](docs/flow-diagram.md)
- [Integration design page](docs/integration-design.md) — APIs, webhooks, database ownership, idempotency and failure handling
- [Eight test cases](tests/test_cases.py) and [recorded results](TEST_RESULTS.txt)
- [Ten Hindi/English JSONL examples](data/training_samples.jsonl)
- [Submission status and integration limitations](SUBMISSION_STATUS.md)

## Agent responsibilities

1. **Calling agent:** records confirm, cancel, reschedule, no-answer, invalid input and do-not-call outcomes.
2. **Detail agent:** extracts appliance, issue, nearby landmark and preferred time from Hindi / English text.
3. **Decision agent:** confirms only when required details are present, checks slot capacity, or creates a human handoff.

## Data and persistence

- PostgreSQL stores customers, visits, technicians, waiting-list entries, call responses, human handoffs and the schedule. A partial unique index prevents double booking.
- MongoDB stores transcripts, extracted JSON and agent decision / audit events.
- `app.pipeline.run_and_persist()` runs the graph and persists to configured stores.
- `data/faq.md` and `data/pricing.md` are fictional demo content. Never represent them as Shramii's actual policies or rates.

## Assignment coverage and local checks

All eight required cases are covered. The demo seed models 10 visits, three technicians and four waiting-list customers. `data/training_samples.jsonl` contains ten bilingual samples. Latest offline check: **22 automated tests passed**; the Chromium dashboard smoke test also passed.

## Real integrations not yet verified

This repo is explicit about integration boundaries:
- Network/DNS access to PyPI was unavailable in the preparation environment, so installed LangGraph / LangChain execution and provider-backed model invocation still need verification.
- PostgreSQL / MongoDB connections have not been run against live services; persistence adapters and mocked integration-contract tests are included.
- Hosted LangSmith traces are not included. They require an authorised `LANGCHAIN_API_KEY` and actual runs.
- No customer calls or speech-to-text calls are made. Speech is represented by supplied transcripts; telephony / ASR are not connected.

See `SUBMISSION_STATUS.md`, `TEST_RESULTS.txt` and `docs/real-integration-checklist.md` before evaluating the project.

## Demo video

The narrated Chromium browser walkthrough is supplied separately with the assignment package as `Shramii_live_browser_demo.mp4`. It is synthetic / local demo output, not a live telephony session, hosted trace or production deployment.
