# Lead qualification workflow

```mermaid
flowchart LR
  W[Website form] --> V[Validate + consent gate]
  P[Partner webhook] --> V
  C[Event / partner CSV] --> V
  V --> D[Deduplicate by email]
  D --> S[Transparent fit / intent score]
  S --> DB[(SQLite CRM store)]
  DB --> R{Disposition}
  R -->|High score + consent| F[Draft follow-up]
  F --> H[Human approval]
  H --> M[Manual send outside prototype]
  R -->|Medium| Q[Human qualification]
  R -->|Low| N[Nurture review / disqualify]
  V -->|No consent| X[Do not contact]
```

## Two lead sources

1. POST /api/leads/webform: public-site enquiry route.
2. POST /api/leads/partner-webhook: JSON accepted only after HMAC-SHA256 verification.
3. POST /api/leads/import-csv: event and partner referrals. CSV columns must include name,email,company.

## Explainable score (0–100)

| Signal | Points |
|---|---:|
| Name, email and company present | 15 |
| Role present | 10 |
| Interest + problem both specific | 20 (one only: 10) |
| Urgent / within 30 days / within 90 days | 20 / 15 / 8 |
| Budget confirmed / planned | 15 / 8 |
| Decision maker or champion | 10 |
| Evaluation now / this month / this quarter | 10 / 5 |

Bands: high ≥70, medium 45–69, low <45. No-contact consent overrides every score. This is a deterministic heuristic, not a predictive model; calibrate against actual outcomes before business use.

## Disposition

- High + consent: create a personalised follow-up draft; a person reviews and sends outside the prototype. No email provider is connected.
- Medium + consent: route to a person to clarify fit, urgency and buying authority.
- Low + consent: manual fit review or consented educational nurture.
- No consent: suppress outbound contact.

## Reliability and controls

- Unique email prevents duplicate contact records; repeat source submissions become activity events.
- Partner webhooks use constant-time HMAC comparison and are disabled until a secret is configured.
- Source, score reasons and key transitions are persisted.
- Approval records human approval state; it does not send email.
- Secrets are environment variables; demo data is synthetic.
