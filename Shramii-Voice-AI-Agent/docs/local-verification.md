# Local verification record

Date: 29 December 2026

## Passed checks

- Python compilation: `python -m py_compile app/*.py tests/*.py`
- Automated tests: `python -m pytest -q` — **22 passed** using offline execution and mocked external adapters.
- Demo assets: 8 required scenarios, 10 bilingual JSONL examples, 12 offered/scheduled technician slots and four wait-list offers; no duplicate technician-slot keys.
- Complete confirmation: required appliance, problem, landmark and time details are collected before confirmation.
- Urgent case: burning smell triggers urgent human handoff and retains existing technician reservation.
- Do-not-call: customer suppression is recorded without cancelling the visit.
- Chromium smoke test: dashboard rendered, five tabs switched, eight scenarios rendered, urgent handoff and validation panel shown.
- Local browser walkthrough: 178.47 seconds, 1600×900 H.264 and AAC.

## Not verified in this environment

PyPI DNS/network access was unavailable; LangGraph, LangChain, langchain-openai, psycopg and pymongo could not be installed. Docker was unavailable. Therefore actual dependency-backed graph compilation, live model invocation, real PostgreSQL/MongoDB service operations and hosted LangSmith traces are **not claimed as verified**. No OpenAI or LangSmith API key was supplied. No real phone or speech-to-text calls were made.
