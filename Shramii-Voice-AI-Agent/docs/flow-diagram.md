# Voice AI agent flow diagram

This diagram shows the take-home prototype's control flow and the intended production integration boundary.

```mermaid
flowchart TD
  A[Booking platform: 10 tomorrow visits] --> B[Calling agent]
  B --> C{Call outcome}
  C -->|No answer| N[Record no-answer; do not confirm]
  C -->|Invalid DTMF| I[Reprompt once / handoff if unclear]
  C -->|Press 2| X[Record cancellation]
  C -->|Press 1 or 3| D[Detail agent]
  D --> E[Hindi / English text or transcript]
  E --> F[Extract appliance, issue, landmark, preferred slot]
  F --> G[FAQ + mock-price retrieval]
  G --> H[Decision agent]
  H -->|Details missing / vague| U[Human review]
  H -->|Burning smell / safety concern| R[Urgent human handoff]
  H -->|Unknown price or FAQ| U
  H -->|Do not call again| Q[Persist contact suppression]
  H -->|Complete and slot available| S[Confirm visit + reserve slot]
  H -->|Requested slot full| W[Check waiting list / offer alternate]
  S --> P[(PostgreSQL schedule)]
  X --> P
  W --> P
  N --> M[(MongoDB call log)]
  I --> M
  D --> M
  U --> M
  R --> M
  Q --> M
  S --> M
  M --> L[LangSmith tracing in connected deployment]
  U --> H
  R --> H
```

## State and safety rules

- No-answer and invalid input are recorded; neither becomes a confirmed visit.
- A press-1 confirmation is provisional until appliance problem, landmark and a usable time are captured.
- Unclear timing, unknown policy/pricing and safety concerns go to a human.
- A do-not-call preference suppresses future contact without silently cancelling the repair visit.
- PostgreSQL uses a unique active technician-slot constraint to prevent double booking; MongoDB stores the transcript, extracted fields and decision/audit record.
- The LangSmith node depicts the intended connected integration. Hosted LangSmith success/failure traces were not generated for this offline submission environment; see `SUBMISSION_STATUS.md`.
