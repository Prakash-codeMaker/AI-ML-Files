"""Run one representative scenario through the graph and configured stores."""
from __future__ import annotations
import argparse
import json
from app.pipeline import run_and_persist

SCENARIOS = {
    "success": {"response": "1", "detail_text": "My refrigerator has water leakage, near City Mall, morning slot"},
    "urgent": {"response": "1", "detail_text": "My refrigerator has a burning smell near City Mall"},
    "no_answer": {"response": "no answer"},
    "opt_out": {"response": "Do not call me again"},
    "unknown_price": {"response": "1", "detail_text": "My refrigerator is not cooling, near City Mall, morning",
                      "faq_question": "How much will the repair cost?"},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(SCENARIOS), default="success")
    parser.add_argument("--visit-id", default="demo_v01")
    parser.add_argument("--customer-id", default="demo_c01")
    args = parser.parse_args()
    state = {**SCENARIOS[args.case], "visit_id": args.visit_id, "customer_id": args.customer_id}
    result = run_and_persist(state)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
