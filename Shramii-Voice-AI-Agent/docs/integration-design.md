# Integration design — existing repair-booking platform

## Architecture

```mermaid
flowchart LR
  A[Booking platform] -->|visit.created / visit.updated webhook| B[Webhook/API gateway]
  B --> C[Consent + DNC guard]
  C --> D[Call queue]
  D --> E[Telephony adapter: Twilio / Exotel]
  E --> F[Calling agent: DTMF + transcript]
  F --> G[LangGraph state]
  G --> H[Detail agent: Hindi / English]
  H --> I[FAQ retrieval / price list]
  I --> J[Decision agent]
  J -->|clear + safe| K[PostgreSQL schedule]
  J -->|urgent / unclear| L[Human handoff queue]
  J --> M[MongoDB transcript + trace events]
  K -->|visit.confirmed / visit.cancelled| A
  L -->|case.assigned| N[Coordinator dashboard]
  M --> O[LangSmith traces]
```

## API contract

| Method / endpoint | Purpose | Idempotency / validation |
|---|---|---|
| POST /v1/visits/{visit_id}/confirmation-calls | Queue a confirmation call | Idempotency-Key; next-day visit; customer not opted out |
| POST /v1/telephony/events | Receive call status, DTMF and speech callbacks | Verify provider signature; de-duplicate event ID |
| POST /v1/visits/{visit_id}/details | Submit appliance, problem, landmark and time | Structured schema; coordinator verifies full address |
| POST /v1/visits/{visit_id}/handoff | Create human review case | Category, reason, priority and audit event required |
| GET /v1/schedule?date=YYYY-MM-DD | Read technician schedule | Authenticated, paginated |
| POST /v1/waitlist/{entry_id}/offer | Offer a freed slot | Transaction + unique active-slot index; offer is not confirmed booking |

## Webhooks out

`visit.confirmed`, `visit.cancelled`, `visit.reschedule_requested`, `visit.waitlist_offer_created`, `visit.human_handoff_created`, `customer.do_not_call`. Each event has an ID, timestamp, visit ID, schema version and signature; consumers de-duplicate by event ID.

## Data ownership

- PostgreSQL: customers, consent / do-not-call flag, visits, technician availability, waiting list, call-event index, handoffs and final schedule.
- MongoDB: transcripts, language variants, extracted JSON, decision records and provider callback snapshots.
- LangSmith: execution traces; pseudonymise IDs and avoid unnecessary phone numbers or exact addresses in traces.

## Failure handling

1. No answer / busy: record event, apply bounded retry policy; never label confirmed.
2. Invalid DTMF / uncertain speech: one reprompt, then human queue.
3. Language recognition uncertainty: preserve raw transcript and escalate.
4. Burning smell / smoke / sparks: urgent human handoff; no diagnosis or repair instructions.
5. Unknown price / warranty / policy: answer only from approved FAQ; otherwise human handoff.
6. Double booking: transaction plus partial unique index; refresh availability on conflict.
7. Telephony / database outage: exponential retry, idempotency key, dead-letter queue and alert.
8. Do-not-call: persist suppression before future call attempts; opt-out overrides pending retry.

## Security and operations

Verify provider signatures, authenticate APIs, encrypt traffic and secrets, use coordinator RBAC, audit transitions, define transcript retention/deletion and keep human coordinators responsible for exceptions.
