from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = Path(os.getenv("DATABASE_PATH", ROOT / "data.sqlite3"))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Prewise LeadFlow", version="1.0.0",
              description="Human-governed lead capture, qualification and follow-up workflow")


class LeadInput(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: str
    company: str = Field(min_length=1, max_length=160)
    role: str = Field(default="", max_length=120)
    industry: str = Field(default="", max_length=120)
    company_size: str = Field(default="", max_length=60)
    interest: str = Field(default="", max_length=500)
    problem: str = Field(default="", max_length=1200)
    urgency: str = Field(default="unknown", max_length=30)
    budget_status: str = Field(default="unknown", max_length=30)
    decision_role: str = Field(default="unknown", max_length=40)
    timeframe: str = Field(default="unknown", max_length=40)
    consent_to_contact: bool = False
    source: str = Field(default="website", max_length=40)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        value = value.strip().lower()
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", value):
            raise ValueError("A valid email address is required")
        return value

    @field_validator("urgency")
    @classmethod
    def urgency_allowed(cls, value: str) -> str:
        if value not in {"urgent", "within_30_days", "within_90_days", "exploring", "unknown"}:
            raise ValueError("Unsupported urgency value")
        return value

    @field_validator("budget_status")
    @classmethod
    def budget_allowed(cls, value: str) -> str:
        if value not in {"confirmed", "planned", "not_set", "unknown"}:
            raise ValueError("Unsupported budget value")
        return value


class LeadDecision(BaseModel):
    score: int
    band: str
    disposition: str
    reasons: list[str]
    next_action: str
    followup_subject: str | None = None
    followup_body: str | None = None


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db


def init_db() -> None:
    with connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS leads (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          email TEXT NOT NULL UNIQUE,
          company TEXT NOT NULL,
          role TEXT,
          industry TEXT,
          company_size TEXT,
          interest TEXT,
          problem TEXT,
          urgency TEXT,
          budget_status TEXT,
          decision_role TEXT,
          timeframe TEXT,
          consent_to_contact INTEGER NOT NULL,
          source TEXT NOT NULL,
          score INTEGER NOT NULL,
          score_band TEXT NOT NULL,
          disposition TEXT NOT NULL,
          reasons_json TEXT NOT NULL,
          next_action TEXT NOT NULL,
          followup_subject TEXT,
          followup_body TEXT,
          followup_approved INTEGER NOT NULL DEFAULT 0,
          status TEXT NOT NULL DEFAULT 'new',
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS activity (
          id TEXT PRIMARY KEY,
          lead_id TEXT NOT NULL REFERENCES leads(id),
          event_type TEXT NOT NULL,
          detail_json TEXT NOT NULL,
          created_at TEXT NOT NULL
        )""")


@app.on_event("startup")
def startup():
    init_db()


def qualify(lead: LeadInput) -> LeadDecision:
    score = 0
    reasons: list[str] = []
    # Transparent rules: no black-box score and no claim that this is a predictive model.
    if lead.name and lead.email and lead.company:
        score += 15
        reasons.append("Core identity and company details supplied (+15)")
    if lead.role.strip():
        score += 10
        reasons.append("Role supplied for persona matching (+10)")
    if lead.problem.strip() and lead.interest.strip():
        score += 20
        reasons.append("Specific problem and stated interest (+20)")
    elif lead.interest.strip() or lead.problem.strip():
        score += 10
        reasons.append("Partial need information supplied (+10)")
    if lead.urgency == "urgent":
        score += 20
        reasons.append("Urgent need (+20)")
    elif lead.urgency == "within_30_days":
        score += 15
        reasons.append("Need within 30 days (+15)")
    elif lead.urgency == "within_90_days":
        score += 8
        reasons.append("Need within 90 days (+8)")
    if lead.budget_status == "confirmed":
        score += 15
        reasons.append("Budget confirmed (+15)")
    elif lead.budget_status == "planned":
        score += 8
        reasons.append("Budget being planned (+8)")
    if lead.decision_role in {"decision_maker", "champion"}:
        score += 10
        reasons.append("Decision-maker or internal champion (+10)")
    if lead.timeframe in {"now", "this_month"}:
        score += 10
        reasons.append("Near-term evaluation window (+10)")
    elif lead.timeframe == "this_quarter":
        score += 5
        reasons.append("Evaluation planned this quarter (+5)")

    score = min(100, score)
    band = "high" if score >= 70 else "medium" if score >= 45 else "low"
    if not lead.consent_to_contact:
        disposition = "do_not_contact"
        next_action = "Store record; do not send outreach until lawful contact basis/consent is established."
        reasons.append("No contact consent provided; outreach blocked")
    elif score >= 70:
        disposition = "draft_for_approval"
        next_action = "Create a personalised follow-up draft for human review; do not auto-send."
    elif score >= 45:
        disposition = "human_qualification"
        next_action = "Assign to a person to clarify fit, urgency and purchasing authority."
    else:
        disposition = "nurture_or_disqualify"
        next_action = "Do not send sales outreach automatically; review fit or place in a consented educational nurture path."

    subject = body = None
    if disposition == "draft_for_approval":
        subject = f"Next steps on {lead.interest or 'your enquiry'}"
        body = (
            f"Hi {lead.name},\n\nThank you for reaching out on {lead.interest or 'your enquiry'}. "
            f"I noted your context: {lead.problem or 'you are exploring options'}. "
            "A member of our team can help confirm fit and the most useful next step. "
            "Would a short discovery conversation be useful?\n\nBest regards,\nPrewise Team"
        ).replace("\u00a0", " ")
    return LeadDecision(score=score, band=band, disposition=disposition,
                        reasons=reasons, next_action=next_action,
                        followup_subject=subject, followup_body=body)


def add_activity(db: sqlite3.Connection, lead_id: str, event: str,
                 detail: dict[str, Any]) -> None:
    db.execute("INSERT INTO activity VALUES (?,?,?,?,?)",
               (str(uuid.uuid4()), lead_id, event, json.dumps(detail), utcnow()))


def save_lead(lead: LeadInput) -> tuple[dict[str, Any], bool]:
    decision = qualify(lead)
    now = utcnow()
    lead_id = str(uuid.uuid4())
    with connect() as db:
        existing = db.execute("SELECT * FROM leads WHERE email=?", (lead.email,)).fetchone()
        if existing:
            add_activity(db, existing["id"], "duplicate_seen", {"source": lead.source})
            return dict(existing), True
        db.execute("""INSERT INTO leads (
          id,name,email,company,role,industry,company_size,interest,problem,urgency,
          budget_status,decision_role,timeframe,consent_to_contact,source,score,score_band,
          disposition,reasons_json,next_action,followup_subject,followup_body,status,created_at,updated_at
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (lead_id,lead.name,lead.email,lead.company,lead.role,lead.industry,lead.company_size,
         lead.interest,lead.problem,lead.urgency,lead.budget_status,lead.decision_role,lead.timeframe,
         int(lead.consent_to_contact),lead.source,decision.score,decision.band,decision.disposition,
         json.dumps(decision.reasons),decision.next_action,decision.followup_subject,decision.followup_body,
         "new",now,now))
        add_activity(db, lead_id, "lead_created", {"source": lead.source, "score": decision.score,
                                                    "disposition": decision.disposition})
        row = db.execute("SELECT * FROM leads WHERE id=?", (lead_id,)).fetchone()
        return dict(row), False


def safe_lead(row: sqlite3.Row | dict) -> dict[str, Any]:
    result = dict(row)
    result["reasons"] = json.loads(result.pop("reasons_json", "[]"))
    result["consent_to_contact"] = bool(result["consent_to_contact"])
    result["followup_approved"] = bool(result["followup_approved"])
    return result


@app.get("/health")
def health():
    return {"ok": True, "service": "prewise-leadflow", "time": utcnow()}


@app.get("/api/metrics")
def metrics():
    with connect() as db:
        rows = db.execute("SELECT score_band, disposition, COUNT(*) n FROM leads GROUP BY score_band,disposition").fetchall()
        total = db.execute("SELECT COUNT(*) FROM leads").fetchone()[0]
        pending = db.execute("SELECT COUNT(*) FROM leads WHERE disposition='draft_for_approval' AND followup_approved=0").fetchone()[0]
    return {"total": total, "pending_human_approval": pending,
            "breakdown": [dict(r) for r in rows]}


@app.get("/api/leads")
def list_leads():
    with connect() as db:
        rows = db.execute("SELECT * FROM leads ORDER BY score DESC, created_at DESC").fetchall()
    return [safe_lead(row) for row in rows]


@app.post("/api/leads/webform")
def website_form(lead: LeadInput):
    lead.source = "website_form"
    row, duplicate = save_lead(lead)
    return {"duplicate": duplicate, "lead": safe_lead(row)}


@app.post("/api/leads/partner-webhook")
async def partner_webhook(request: Request, x_webhook_signature: str | None = Header(default=None)):
    raw = await request.body()
    secret = os.getenv("PARTNER_WEBHOOK_SECRET", "")
    if not secret:
        raise HTTPException(503, "Partner webhook disabled until PARTNER_WEBHOOK_SECRET is configured")
    expected = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    if not x_webhook_signature or not hmac.compare_digest(x_webhook_signature, expected):
        raise HTTPException(401, "Invalid webhook signature")
    try:
        data = json.loads(raw)
        lead = LeadInput(**data)
    except Exception as exc:
        raise HTTPException(422, f"Invalid lead payload: {exc}") from exc
    lead.source = "partner_webhook"
    row, duplicate = save_lead(lead)
    return {"duplicate": duplicate, "lead": safe_lead(row)}


@app.post("/api/leads/import-csv")
async def import_csv(request: Request):
    raw = (await request.body()).decode("utf-8-sig")
    try:
        reader = csv.DictReader(io.StringIO(raw))
        required = {"name", "email", "company"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise HTTPException(422, "CSV must include name,email,company columns")
        created, duplicates, errors = [], 0, []
        for line_number, item in enumerate(reader, start=2):
            try:
                item["consent_to_contact"] = str(item.get("consent_to_contact", "")).lower() in {"true", "1", "yes"}
                item["source"] = "csv_import"
                lead = LeadInput(**item)
                row, duplicate = save_lead(lead)
                duplicates += int(duplicate)
                if not duplicate:
                    created.append(row["id"])
            except Exception as exc:
                errors.append({"line": line_number, "error": str(exc)})
        return {"created": len(created), "created_ids": created, "duplicates": duplicates, "errors": errors}
    except UnicodeDecodeError as exc:
        raise HTTPException(400, "CSV must be UTF-8 encoded") from exc


@app.post("/api/leads/{lead_id}/approve-followup")
def approve_followup(lead_id: str):
    with connect() as db:
        row = db.execute("SELECT * FROM leads WHERE id=?", (lead_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Lead not found")
        if not row["consent_to_contact"] or row["disposition"] != "draft_for_approval":
            raise HTTPException(409, "Lead is not eligible for follow-up approval")
        db.execute("UPDATE leads SET followup_approved=1,status='approved_for_manual_send',updated_at=? WHERE id=?",
                   (utcnow(), lead_id))
        add_activity(db, lead_id, "followup_approved", {"mode": "manual_send_only"})
    return {"ok": True, "message": "Draft approved for a human to send; this endpoint does not send email."}


@app.post("/api/leads/{lead_id}/handoff")
def handoff(lead_id: str):
    with connect() as db:
        row = db.execute("SELECT * FROM leads WHERE id=?", (lead_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Lead not found")
        db.execute("UPDATE leads SET status='assigned_for_human_review',updated_at=? WHERE id=?",
                   (utcnow(), lead_id))
        add_activity(db, lead_id, "human_handoff", {"reason": "Manual sales qualification requested"})
    return {"ok": True, "message": "Lead assigned for human review."}


@app.get("/api/leads/{lead_id}/activity")
def activity(lead_id: str):
    with connect() as db:
        rows = db.execute("SELECT event_type,detail_json,created_at FROM activity WHERE lead_id=? ORDER BY created_at",
                          (lead_id,)).fetchall()
    return [{"event_type": r[0], "detail": json.loads(r[1]), "created_at": r[2]} for r in rows]


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return HTMLResponse((ROOT / "static" / "index.html").read_text(encoding="utf-8"))
