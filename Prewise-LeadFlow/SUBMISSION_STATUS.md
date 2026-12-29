# Prewise LeadFlow submission status — 29 December 2026

## Included
- FastAPI + Pydantic lead intake application.
- Website form, signed partner webhook and CSV source paths.
- SQLite persistence, unique-email duplicate detection, score reasons and activity history.
- Consent/opt-out suppression.
- High-fit follow-up drafts gated by human approval.
- Medium-fit human qualification handoff and low-fit manual nurture/disqualification review.
- Interactive dashboard, API documentation, Dockerfile, architecture notes, demo run sheet and six automated tests.
- Test suite passed locally: 6 passed (2 deprecation warnings).

## Verification boundaries
- The Microsoft Form linked in the invitation could not be retrieved because the dynamic page required a browser automation service whose wallet was out of credit. This repository follows the requirements explicitly stated in the email, not any additional fields hidden in the form.
- The supplied 2:15 MP4 is a narrated visual walkthrough generated from the prototype artefacts. It is not a live screen capture of a hosted deployment or an applicant-recorded introduction.
- No email provider is connected; no external outreach is sent.
- SQLite is intended for this single-instance take-home prototype. Production deployment needs durable shared database storage, authentication, and permission controls.
