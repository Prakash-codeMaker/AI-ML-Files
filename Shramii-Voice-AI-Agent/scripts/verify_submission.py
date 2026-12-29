from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    subprocess.run(
        [sys.executable, "-m", "py_compile", "app/__init__.py", "app/agents.py", "app/demo.py",
         "app/langchain_adapter.py", "app/live_demo.py", "app/pipeline.py", "app/rag.py", "app/storage.py",
         "tests/test_cases.py"],
        cwd=ROOT, check=True,
    )
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)
    jsonl = ROOT / "data" / "training_samples.jsonl"
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 10, f"Expected 10 JSONL samples, found {len(rows)}"
    assert {row.get("language") for row in rows} == {"en", "hi"}, "Expected English and Hindi samples"
    completed = subprocess.run(
        [sys.executable, "-m", "app.demo"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    )
    result = json.loads(completed.stdout)
    assert len(result["cases"]) == 8, "Expected all eight assignment scenarios"
    schedule = result["sample_schedule"]
    assert len(schedule) == 12, f"Expected 12 scheduled/offered slots, found {len(schedule)}"
    keys = [(row["technician"], row["slot"]) for row in schedule]
    assert len(keys) == len(set(keys)), "Duplicate technician slots detected"
    assert sum(row["status"] == "offered_from_waitlist" for row in schedule) == 4
    assert (ROOT / "data" / "faq.md").exists() and (ROOT / "data" / "pricing.md").exists()
    assert (ROOT / "sql" / "schema.sql").exists() and (ROOT / "sql" / "demo_seed.sql").exists()
    print("Assignment assets verified: 8 cases, 10 bilingual JSONL examples, 12 unique schedule slots, 4 waitlist offers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
