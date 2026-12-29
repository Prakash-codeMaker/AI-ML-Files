# Dependency-enabled verification checklist

The deterministic path and browser demo are locally verified. Complete these checks in an environment with package access and configured service credentials.

## Install and run

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python -m app.demo
python -m app.live_demo --case success --visit-id demo_v01
python -m app.live_demo --case urgent --visit-id demo_v02
```

## Database services

```bash
docker compose up -d postgres mongo
psql "$DATABASE_URL" -f sql/demo_seed.sql
```

The Compose file mounts the PostgreSQL schema for initialisation. Change development-only passwords before any shared or deployed environment.

## Real LangGraph and LangChain

Set `OPENAI_API_KEY` and optionally `OPENAI_MODEL` in a local `.env`. `configured_chat_model()` uses langchain-openai; DetailAgent uses structured Pydantic output. No model key is included in the repository.

## LangSmith traces

Set `LANGCHAIN_TRACING_V2=true`, `LANGCHAIN_API_KEY` and `LANGCHAIN_PROJECT`. Run one successful confirmation and one failed/urgent handoff. Add only the actual trace URLs after verifying they open in the authorised account. The local JSON test runs are not LangSmith traces.

## Final proof

- Capture the demo in the dependency-enabled environment.
- Include actual successful and failed/urgent LangSmith trace URLs.
- Confirm a clean clone installs and runs.
- Submit only after all evidence URLs are accessible.

Only call numbers whose owners have explicitly agreed. The supplied data is synthetic.
