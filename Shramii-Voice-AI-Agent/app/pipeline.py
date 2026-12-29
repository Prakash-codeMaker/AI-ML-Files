"""End-to-end workflow runner with optional PostgreSQL and MongoDB persistence."""
from __future__ import annotations
from datetime import datetime, timezone
import os
from uuid import uuid4
from typing import Any
from app.agents import build_graph
from app.storage import persist_call_postgres, save_call_document_mongo


def run_and_persist(state: dict[str, Any], *, database_url: str | None = None,
                    mongodb_uri: str | None = None, chat_model=None) -> dict[str, Any]:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    result = build_graph(chat_model=chat_model).invoke(dict(state))
    dsn = database_url or os.getenv("DATABASE_URL")
    mongo = mongodb_uri or os.getenv("MONGODB_URI")
    visit_id = result.get("visit_id")
    result["persistence"] = {"postgres": "skipped", "mongo": "skipped"}
    if (dsn or mongo) and not visit_id:
        raise ValueError("visit_id is required when database persistence is enabled")
    if dsn:
        persist_call_postgres(
            dsn, visit_id=visit_id,
            raw_response=result.get("transcript", "[no answer]"),
            language=result.get("language", "en"), intent=result.get("intent", "unknown"),
            decision=result.get("decision", "human_review"),
            human_required=bool(result.get("human_required")),
            reason=result.get("reason", ""),
            handoff_category=("safety_urgent" if result.get("decision") == "urgent_human"
                              else "needs_human_review"),
        )
        result["persistence"]["postgres"] = "saved"
    if mongo:
        decision = {
            "name": result.get("decision", "human_review"),
            "reason": result.get("reason", ""),
            "human_required": bool(result.get("human_required")),
            "priority": "urgent" if result.get("decision") == "urgent_human" else "normal",
        }
        document = {
            "schema_version": 1, "call_id": result.get("call_id") or str(uuid4()),
            "visit_id": visit_id, "customer_id": result.get("customer_id"),
            "transcript": result.get("transcript", "[no answer]"),
            "language": result.get("language", "en"),
            "extracted": result.get("extracted", {}), "decision": decision,
            "audit": result.get("audit", []),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        save_call_document_mongo(mongo, document)
        result["persistence"]["mongo"] = "saved"
    return result
