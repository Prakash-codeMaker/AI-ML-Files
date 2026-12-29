"""Optional persistence adapters. No network connections happen at import time."""
from __future__ import annotations
from typing import Any


def save_audit_mongo(uri: str, event: dict[str, Any]):
    from pymongo import MongoClient
    client = MongoClient(uri, serverSelectionTimeoutMS=2500)
    try:
        return client.repair_agent.call_logs.insert_one(event).inserted_id
    finally:
        client.close()


def save_call_document_mongo(uri: str, record: dict[str, Any]):
    from pymongo import MongoClient
    required = {"call_id", "transcript", "extracted", "decision", "audit"}
    missing = sorted(required - set(record))
    if missing:
        raise ValueError("Mongo call document missing: " + ", ".join(missing))
    client = MongoClient(uri, serverSelectionTimeoutMS=2500)
    try:
        return client.repair_agent.call_logs.insert_one(record).inserted_id
    finally:
        client.close()


def find_human_handoffs_mongo(uri: str, limit: int = 20):
    from pymongo import MongoClient
    client = MongoClient(uri, serverSelectionTimeoutMS=2500)
    try:
        cursor = client.repair_agent.call_logs.find(
            {"decision.human_required": True},
            {"_id": 0, "call_id": 1, "transcript": 1, "decision": 1},
        ).limit(limit)
        return list(cursor)
    finally:
        client.close()


def persist_call_postgres(dsn: str, *, visit_id: str, raw_response: str,
                          language: str, intent: str, decision: str,
                          human_required: bool, reason: str = "",
                          handoff_category: str = "needs_human_review"):
    import psycopg
    with psycopg.connect(dsn) as conn:
        conn.execute(
            """INSERT INTO call_responses
               (visit_id, raw_response, language, intent, decision, human_required)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (visit_id, raw_response, language, intent, decision, human_required),
        )
        if human_required:
            priority = "urgent" if decision == "urgent_human" else "normal"
            conn.execute(
                """INSERT INTO human_handoffs (visit_id, category, reason, priority)
                   VALUES (%s, %s, %s, %s)""",
                (visit_id, handoff_category, reason or decision, priority),
            )
        if decision == "suppress_contact":
            conn.execute(
                """UPDATE customers c SET do_not_call=TRUE
                   FROM visits v WHERE v.id=%s AND c.id=v.customer_id""",
                (visit_id,),
            )
        status = {
            "confirmed": "confirmed",
            "release_slot": "cancelled",
            "reschedule_pending_capacity": "reschedule_pending",
        }.get(decision)
        if status:
            conn.execute("UPDATE visits SET status=%s WHERE id=%s", (status, visit_id))


def allocate_waitlist_postgres(dsn: str, *, service_date: str, technician_id: str,
                               slot_start: str, slot_end: str, waiting_customer_id: str):
    import psycopg
    with psycopg.connect(dsn) as conn:
        with conn.transaction():
            row = conn.execute(
                """SELECT id FROM waiting_list
                   WHERE customer_id=%s AND service_date=%s AND status='waiting'
                   FOR UPDATE""",
                (waiting_customer_id, service_date),
            ).fetchone()
            if not row:
                raise ValueError("Customer is not waiting for this service date")
            conn.execute(
                """INSERT INTO visits
                   (id, customer_id, service_date, slot_start, slot_end,
                    technician_id, status)
                   VALUES (gen_random_uuid()::text, %s, %s, %s, %s, %s, 'offered_from_waitlist')""",
                (waiting_customer_id, service_date, slot_start, slot_end, technician_id),
            )
            conn.execute("UPDATE waiting_list SET status='offered' WHERE id=%s", (row[0],))


def fetch_schedule_postgres(dsn: str, service_date: str):
    import psycopg
    with psycopg.connect(dsn) as conn:
        return conn.execute(
            """SELECT t.name, v.slot_start, c.name, v.status
               FROM visits v JOIN technicians t ON t.id=v.technician_id
               JOIN customers c ON c.id=v.customer_id
               WHERE v.service_date=%s AND v.status IN
                 ('booked','confirmed','reschedule_pending','offered_from_waitlist','human_review')
               ORDER BY t.name,v.slot_start""",
            (service_date,),
        ).fetchall()
