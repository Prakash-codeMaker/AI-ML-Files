import hashlib
import hmac
import json
import os

from fastapi.testclient import TestClient

from app.main import app, DB_PATH


def setup_module():
    os.environ["PARTNER_WEBHOOK_SECRET"] = "test-secret"
    if DB_PATH.exists():
        DB_PATH.unlink()


def test_website_capture_score_and_draft():
    with TestClient(app) as client:
        response = client.post("/api/leads/webform", json={
            "name": "Aarav Mehta", "email": "aarav@example.org", "company": "Northstar Systems",
            "role": "Head of Operations", "interest": "AI workflow automation",
            "problem": "We need to reduce manual lead routing.", "urgency": "within_30_days",
            "budget_status": "confirmed", "decision_role": "decision_maker", "timeframe": "this_month",
            "consent_to_contact": True,
        })
        assert response.status_code == 200
        lead = response.json()["lead"]
        assert lead["source"] == "website_form"
        assert lead["score"] >= 70
        assert lead["disposition"] == "draft_for_approval"
        assert lead["followup_approved"] is False


def test_duplicate_email_does_not_create_second_record():
    with TestClient(app) as client:
        payload = {"name": "Aarav Mehta", "email": "aarav@example.org", "company": "Northstar Systems"}
        response = client.post("/api/leads/webform", json=payload)
        assert response.status_code == 200
        assert response.json()["duplicate"] is True
        assert len(client.get("/api/leads").json()) == 1


def test_opt_out_suppresses_contact():
    with TestClient(app) as client:
        response = client.post("/api/leads/webform", json={
            "name": "Nina Shah", "email": "nina@example.org", "company": "N Labs",
        })
        assert response.status_code == 200
        assert response.json()["lead"]["disposition"] == "do_not_contact"


def test_partner_webhook_signature_required():
    with TestClient(app) as client:
        payload = {"name": "Meera Rao", "email": "meera@example.net", "company": "Acme Labs",
                   "consent_to_contact": True}
        raw = json.dumps(payload).encode()
        signature = "sha256=" + hmac.new(b"test-secret", raw, hashlib.sha256).hexdigest()
        response = client.post("/api/leads/partner-webhook", content=raw, headers={
            "Content-Type": "application/json", "X-Webhook-Signature": signature,
        })
        assert response.status_code == 200
        assert response.json()["lead"]["source"] == "partner_webhook"
        bad = client.post("/api/leads/partner-webhook", content=raw, headers={
            "Content-Type": "application/json", "X-Webhook-Signature": "sha256=bad",
        })
        assert bad.status_code == 401


def test_csv_import_route():
    with TestClient(app) as client:
        csv_body = "name,email,company,consent_to_contact\nDev Patel,dev@example.io,DevCo,true\n"
        response = client.post("/api/leads/import-csv", content=csv_body, headers={
            "Content-Type": "text/csv",
        })
        assert response.status_code == 200
        assert response.json()["created"] == 1


def test_approval_is_a_human_gate_not_send():
    with TestClient(app) as client:
        leads = client.get("/api/leads").json()
        eligible = next(item for item in leads if item["disposition"] == "draft_for_approval")
        response = client.post(f"/api/leads/{eligible['id']}/approve-followup")
        assert response.status_code == 200
        assert "does not send email" in response.json()["message"]
