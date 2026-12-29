# 2–3 minute demo run sheet

1. Start the app: `uvicorn app.main:app --reload`; open the dashboard.
2. Submit the prefilled website form and show the score, band, consent state and disposition.
3. Use “Run partner-source demo” to import a second record from CSV. In /docs, show the signed partner webhook and HMAC requirement.
4. Open /api/leads and show the structured fields plus score reasons.
5. Show the generated follow-up draft. Explain that approval is a human gate and does not send email.
6. Close on duplicate detection, consent suppression, activity events and the tests.

Use synthetic data only. Never expose .env or the webhook secret. The supplied video is a narrated visual walkthrough, not a live hosted screen recording.
