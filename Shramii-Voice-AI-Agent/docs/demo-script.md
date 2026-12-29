# Three-minute demo run sheet

1. Open `demo/index.html` in a browser (or use the provided narrated browser capture).
2. Show the three agents and conditional workflow.
3. Open the scenario tab and select all eight test cases:
   - invalid key
   - no answer
   - contradictory confirmation
   - vague time
   - full requested slot
   - burning smell
   - unknown repair price
   - do-not-call
4. Highlight the urgent human handoff and explain that the existing appointment slot is retained for human review.
5. Show the technician schedule and the unique-slot rule.
6. Show the FAQ / mock price retrieval and clarify that prices are synthetic take-home examples.
7. End with the integration boundary: local tests passed; live LangGraph, service databases and hosted LangSmith traces still need dependency-enabled verification.

Do not represent synthetic data, offline tests or local JSON logs as production calls or hosted LangSmith traces.
