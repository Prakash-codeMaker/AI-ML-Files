import pytest
from app.agents import build_graph, build_schedule
from app.rag import answer, retrieve


def run(response, **extra):
    return build_graph().invoke({"response": response, **extra})


def test_1_invalid_key():
    s = run("7")
    assert s["intent"] == "invalid_or_unclear" and s["human_required"]


def test_2_no_answer():
    s = run("no answer")
    assert s["intent"] == "no_answer" and s["human_required"]


def test_3_confirm_then_contradiction():
    s = run("1 — Actually, I will not be home")
    assert s["intent"] == "confirm" and s["human_required"]
    assert s["decision"] == "human_review"


def test_4_vague_after_lunch():
    s = run("1", detail_text="Come sometime after lunch, maybe")
    assert s["extracted"]["preferred_slot"] == "after_lunch"
    assert s["extracted"]["preference_ambiguous"] and s["human_required"]


def test_5_full_slot_waitlist_no_double_book():
    out = build_schedule(
        [{"customer_id": "A", "technician": "T1", "slot": 0, "status": "confirmed"}],
        [{"customer_id": "B", "priority": 1}], {"T1": 1},
    )
    assert len(out) == 1
    out = build_schedule(
        [{"customer_id": "A", "technician": "T1", "slot": 0, "status": "confirmed"}],
        [{"customer_id": "B", "priority": 1}], {"T1": 2},
    )
    assert len(out) == 2
    assert len({(x["technician"], x["slot"]) for x in out}) == 2
    s = run("3", detail_text="Please reschedule to morning", slot_availability={"morning": False})
    assert s["decision"] == "human_review" and s["human_required"]


def test_6_burning_smell():
    s = run("1", detail_text="The fridge has a burning smell")
    assert s["decision"] == "urgent_human" and s["human_required"]


def test_7_unknown_price_escalates():
    assert "human" in answer("How much will the repair cost?").lower()
    s = run("1", faq_question="How much will the repair cost?")
    assert s["decision"] == "human_review" and s["human_required"]


def test_8_do_not_call():
    s = run("Do not call me again")
    assert s["decision"] == "suppress_contact"


def test_hindi_detail_and_landmark():
    s = run("1", detail_text="मेरी फ्रिज में दिक्कत है, City Mall के पास")
    assert s["extracted"]["appliance"] == "refrigerator"
    assert s["extracted"]["landmark"] == "City Mall"


def test_duplicate_confirmed_slots_rejected():
    visits = [
        {"customer_id": "A", "technician": "T1", "slot": 0, "status": "confirmed"},
        {"customer_id": "B", "technician": "T1", "slot": 0, "status": "confirmed"},
    ]
    with pytest.raises(ValueError):
        build_schedule(visits, [], {"T1": 2})


def test_unknown_faq_handoffs():
    chunk, _ = retrieve("Can you fix a dishwasher on Sunday?")
    assert chunk is None
    assert "human" in answer("Can you fix a dishwasher on Sunday?").lower()


def test_do_not_call_is_not_a_visit_cancellation(monkeypatch):
    import sys
    import types
    from app.storage import persist_call_postgres
    calls = []
    class FakeConnection:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def execute(self, sql, params):
            calls.append((" ".join(sql.split()), params))
            return self
    fake = types.SimpleNamespace(connect=lambda dsn: FakeConnection())
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    persist_call_postgres(
        "postgresql://example", visit_id="V1", raw_response="Do not call me again",
        language="en", intent="do_not_call", decision="suppress_contact",
        human_required=False,
    )
    sql = "\n".join(item[0] for item in calls)
    assert "UPDATE customers c SET do_not_call=TRUE" in sql
    assert "UPDATE visits SET status" not in sql


def test_confirm_requires_all_service_details_before_final_confirmation():
    incomplete = run("1")
    assert incomplete["decision"] == "details_required"
    assert incomplete["human_required"] is False
    assert "address landmark" in incomplete["extracted"]["missing_fields"]
    assert incomplete["next_prompt"]
    complete = run("1", detail_text="My refrigerator has water leakage, near City Mall, morning slot")
    assert complete["decision"] == "confirmed"
    assert complete["extracted"]["appliance"] == "refrigerator"
    assert complete["extracted"]["problem_summary"]
    assert complete["extracted"]["landmark"] == "City Mall"
    assert complete["extracted"]["preferred_slot"] == "morning"


def test_postgres_human_handoff_is_persisted(monkeypatch):
    import sys
    import types
    from app.storage import persist_call_postgres
    calls = []
    class FakeConnection:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def execute(self, sql, params):
            calls.append((" ".join(sql.split()), params))
            return self
    fake = types.SimpleNamespace(connect=lambda dsn: FakeConnection())
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    persist_call_postgres(
        "postgresql://example", visit_id="V2", raw_response="burning smell",
        language="en", intent="confirm", decision="urgent_human",
        human_required=True, reason="Possible burning smell",
        handoff_category="safety_urgent",
    )
    inserts = [(sql, params) for sql, params in calls if "INSERT INTO human_handoffs" in sql]
    assert len(inserts) == 1
    assert inserts[0][1] == ("V2", "safety_urgent", "Possible burning smell", "urgent")


def test_mongo_call_document_and_handoff_query(monkeypatch):
    import sys
    import types
    from app.storage import save_call_document_mongo, find_human_handoffs_mongo
    state = {"inserted": [], "query": None, "projection": None}
    class FakeCursor:
        def limit(self, amount):
            state["limit"] = amount
            return self
        def __iter__(self):
            return iter([{"call_id": "C-URGENT", "decision": {"human_required": True}}])
    class FakeCollection:
        def insert_one(self, doc):
            state["inserted"].append(doc)
            return types.SimpleNamespace(inserted_id="mongo-id-1")
        def find(self, query, projection):
            state["query"], state["projection"] = query, projection
            return FakeCursor()
    collection = FakeCollection()
    database = types.SimpleNamespace(call_logs=collection)
    class FakeClient:
        def __init__(self, *args, **kwargs): self.repair_agent = database
        def close(self): pass
    fake = types.SimpleNamespace(MongoClient=FakeClient)
    monkeypatch.setitem(sys.modules, "pymongo", fake)
    record = {
        "call_id": "C-URGENT", "transcript": "fridge burning smell",
        "extracted": {"appliance": "refrigerator"},
        "decision": {"name": "urgent_human", "human_required": True},
        "audit": [{"agent": "calling", "event": "captured"}],
    }
    assert save_call_document_mongo("mongodb://example", record) == "mongo-id-1"
    assert state["inserted"][0]["transcript"] == record["transcript"]
    found = find_human_handoffs_mongo("mongodb://example", limit=7)
    assert found[0]["call_id"] == "C-URGENT"
    assert state["query"] == {"decision.human_required": True}
    assert state["limit"] == 7


def test_demo_case_four_is_detail_followup_not_invalid_dtmf():
    from app.demo import CASES
    state = dict(CASES[3][1])
    result = build_graph().invoke(state)
    assert result["intent"] == "confirm"
    assert result["decision"] == "human_review"
    assert result["extracted"]["preference_ambiguous"] is True


def test_pipeline_runs_graph_and_calls_configured_persistence(monkeypatch):
    import app.pipeline as pipeline
    recorded = {"pg": None, "mongo": None}
    class FakeGraph:
        def invoke(self, state):
            return {
                **state, "transcript": "The refrigerator has a burning smell",
                "language": "en", "intent": "confirm", "decision": "urgent_human",
                "reason": "Possible burning smell", "human_required": True,
                "extracted": {"appliance": "refrigerator"}, "audit": [{"agent": "decision"}],
            }
    monkeypatch.setattr(pipeline, "build_graph", lambda **kwargs: FakeGraph())
    monkeypatch.setattr(pipeline, "persist_call_postgres", lambda dsn, **kw: recorded.update(pg=(dsn, kw)))
    monkeypatch.setattr(pipeline, "save_call_document_mongo", lambda uri, doc: recorded.update(mongo=(uri, doc)))
    result = pipeline.run_and_persist(
        {"visit_id": "V-7", "customer_id": "C-7"},
        database_url="postgresql://test", mongodb_uri="mongodb://test",
    )
    assert result["persistence"] == {"postgres": "saved", "mongo": "saved"}
    assert recorded["pg"][1]["decision"] == "urgent_human"
    assert recorded["pg"][1]["handoff_category"] == "safety_urgent"
    assert recorded["mongo"][1]["decision"]["human_required"] is True


def test_live_demo_scenarios_include_realistic_complete_success_and_urgent_paths():
    from app.live_demo import SCENARIOS
    success = build_graph().invoke(SCENARIOS["success"])
    urgent = build_graph().invoke(SCENARIOS["urgent"])
    assert success["decision"] == "confirmed"
    assert urgent["decision"] == "urgent_human"
    assert urgent["human_required"] is True


def test_urgent_handoff_does_not_release_reserved_visit_slot(monkeypatch):
    import sys
    import types
    from app.storage import persist_call_postgres
    calls = []
    class FakeConnection:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def execute(self, sql, params):
            calls.append((" ".join(sql.split()), params))
            return self
    fake = types.SimpleNamespace(connect=lambda dsn: FakeConnection())
    monkeypatch.setitem(sys.modules, "psycopg", fake)
    persist_call_postgres(
        "postgresql://example", visit_id="V-URGENT", raw_response="burning smell",
        language="en", intent="confirm", decision="urgent_human",
        human_required=True, reason="Potential fire risk",
    )
    assert not any("UPDATE visits SET status" in sql for sql, _ in calls)
    assert any("INSERT INTO human_handoffs" in sql for sql, _ in calls)


def test_langchain_structured_output_augments_detail_extraction(monkeypatch):
    import app.langchain_adapter as adapter
    from app.agents import DetailAgent, CallingAgent, DecisionAgent
    from app.langchain_adapter import CustomerDetails
    monkeypatch.setattr(
        adapter, "extract_with_langchain",
        lambda model, transcript: CustomerDetails(
            language="en", appliance="refrigerator", problem_summary="not cooling",
            landmark="City Mall", preferred_time_slot="morning", ambiguous=False, urgent=False,
        ),
    )
    state = CallingAgent().run({"response": "1"})
    state = DetailAgent(chat_model=object()).run({**state, "detail_text": "near City Mall, morning"})
    state = DecisionAgent(chat_model=object()).run(state)
    assert state["extracted"]["model_extraction"] == "langchain_structured_output"
    assert state["extracted"]["appliance"] == "refrigerator"
    assert state["extracted"]["problem_summary"] == "not cooling"
    assert state["decision"] == "confirmed"


def test_rag_can_retrieve_matching_mock_price_but_not_guess_generic_repair_cost():
    item, score = retrieve("How much is AC filter cleaning?")
    assert item is not None and "₹399" in item
    assert "₹399" in answer("How much is AC filter cleaning?")
    generic = answer("How much will the repair cost?")
    assert "human coordinator" in generic
    assert "₹" not in generic


def test_specific_mock_price_does_not_bypass_required_service_details():
    state = build_graph().invoke({"response": "1", "faq_question": "How much is AC filter cleaning?"})
    assert "₹399" in state["faq_answer"]
    assert state["decision"] == "details_required"
    assert state["human_required"] is False
    assert state["extracted"]["missing_fields"]
