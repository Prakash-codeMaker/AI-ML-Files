# Shramii submission status — 29 December 2026

## Public source

The project source is published in the existing public repository in the `Shramii-Voice-AI-Agent/` directory:

https://github.com/Prakash-codeMaker/AI-ML-Files/tree/main/Shramii-Voice-AI-Agent

This is a public project directory inside the existing `AI-ML-Files` repository, not a newly created standalone repository. The repository's pre-existing files were left untouched.

## Included and locally verified

- Bilingual mock-data appliance visit workflow and three agent roles.
- Conditional LangGraph `StateGraph` implementation plus deterministic offline fallback.
- LangChain structured-output adapter using `ChatPromptTemplate` and Pydantic.
- Transparent FAQ / mock price retrieval with safe handoff for unsupported questions.
- PostgreSQL schema, 10-visit / 3-technician / 4-waitlist demo seed, MongoDB persistence adapter and human-handoff query.
- End-to-end graph + persistence runner.
- Required-detail gating: appliance, problem, landmark and preferred time must be collected before final confirmation.
- Durable do-not-call preference without cancelling the repair visit.
- Urgent and other human-review cases create handoffs without silently freeing existing technician reservations.
- Ten Hindi/English JSONL examples and all eight specified test scenarios.
- Python compilation and automated tests: **22 passed**.
- Chromium dashboard smoke test: five tabs, eight scenario controls, urgent handoff and validation view passed.
- Browser walkthrough video is supplied separately with the assignment files.

## Precisely unverified — do not claim as completed

1. Package/DNS access was unavailable in the execution environment. Installed LangGraph / LangChain compilation and provider-backed model invocation were not verified here.
2. PostgreSQL and MongoDB live service writes / queries were not executed. Adapters and mocked persistence-contract tests passed; Docker was unavailable.
3. Hosted LangSmith success and failure trace URLs have not been created; an authorised `LANGCHAIN_API_KEY` was not available.
4. No real phone or speech-to-text calls were made. Speech is represented by supplied transcripts; telephony / ASR are not connected.

## Demo disclosure

The browser walkthrough captures the actual local HTML demo dashboard with synthetic scenario outputs and generated narration. It is not a live telephony session, a hosted LangSmith trace or a production deployment. Narration is synthetic text-to-speech, not the applicant's own voice.

## Before sending to Shramii

- [ ] In a network-enabled environment, install requirements and execute the actual LangGraph path.
- [ ] Start PostgreSQL and MongoDB; apply `sql/schema.sql` and `sql/demo_seed.sql`; verify live persistence.
- [ ] Configure an authorised LangSmith key and create one successful and one failed / urgent trace.
- [ ] Confirm the browser walkthrough file is accessible to the reviewer or attach it separately.
- [ ] Send the public source URL, demo file, flow diagram, JSONL examples and actual LangSmith trace URLs.
