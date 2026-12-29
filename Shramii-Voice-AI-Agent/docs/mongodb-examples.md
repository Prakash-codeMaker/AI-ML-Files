# MongoDB example document and human-handoff query

Collection: `repair_agent.call_logs`. `app.pipeline.run_and_persist` writes one document per call containing transcript, extracted JSON, decision and audit events.

Example (synthetic):
```json
{
  "schema_version": 1,
  "call_id": "demo-call-urgent-001",
  "visit_id": "demo-v06",
  "transcript": "The refrigerator has a burning smell near City Mall",
  "language": "en",
  "extracted": {"appliance": "refrigerator", "problem": "possible_burning_or_smoke", "landmark": "City Mall"},
  "decision": {
    "name": "urgent_human",
    "reason": "Possible burning smell/smoke/sparks; urgent human handling.",
    "human_required": true,
    "priority": "urgent"
  },
  "audit": [
    {"agent": "calling", "event": "call_response_captured"},
    {"agent": "detail", "event": "details_extracted"},
    {"agent": "decision", "decision": "urgent_human"}
  ]
}
```

Query all human-review cases:
```javascript
db.call_logs.find(
  { "decision.human_required": true },
  { _id: 0, call_id: 1, visit_id: 1, transcript: 1, decision: 1 }
).sort({ "decision.priority": -1, created_at: 1 });
```

Python equivalent: `find_human_handoffs_mongo(MONGODB_URI, limit=20)`.
