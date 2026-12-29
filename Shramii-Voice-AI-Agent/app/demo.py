from __future__ import annotations
import json
from app.agents import build_graph, build_schedule
from app.rag import answer

CASES = [
    ("1_wrong_key", {"response": "7"}),
    ("2_no_answer", {"response": "no answer"}),
    ("3_contradiction", {"response": "1 — Actually, I will not be home"}),
    ("4_vague_time", {"response": "yes", "detail_text": "Come sometime after lunch, maybe"}),
    ("5_full_slot", {"response": "3", "detail_text": "Please reschedule to the full morning slot",
                     "slot_availability": {"morning": False}}),
    ("6_burning_smell", {"response": "1", "detail_text": "The fridge has a burning smell"}),
    ("7_unknown_price", {"response": "1", "faq_question": "How much will the repair cost?"}),
    ("8_do_not_call", {"response": "Do not call me again"}),
]


def main():
    graph = build_graph()
    results = []
    for name, state in CASES:
        result = graph.invoke(state)
        if state.get("faq_question") and not result.get("faq_answer"):
            result["faq_answer"] = answer(state["faq_question"])
        results.append({"case": name, **result})
    initial_visits = []
    for i in range(10):
        tech = f"T{(i % 3) + 1}"
        slot = i // 3
        status = "cancelled" if i in {2, 7} else "confirmed"
        initial_visits.append({"customer_id": f"C{i + 1:03d}", "technician": tech,
                               "slot": slot, "status": status})
    schedule = build_schedule(
        initial_visits,
        [{"customer_id": f"W{i:03d}", "priority": i} for i in range(1, 5)],
        {"T1": 4, "T2": 4, "T3": 4},
    )
    print(json.dumps({"cases": results, "sample_schedule": schedule}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
