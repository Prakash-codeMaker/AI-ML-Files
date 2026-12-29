from __future__ import annotations

import re
from typing import Any, TypedDict

try:
    from langgraph.graph import StateGraph, END
except ImportError:  # deterministic offline mode remains testable without packages
    StateGraph = None
    END = "__end__"


class WorkflowState(TypedDict, total=False):
    customer_id: str
    visit_id: str
    customer_name: str
    response: str
    call_choice: str
    detail_text: str
    transcript: str
    language: str
    call_status: str
    intent: str
    response_message: str
    next_prompt: str
    extracted: dict[str, Any]
    decision: str
    reason: str
    human_required: bool
    faq_question: str
    faq_answer: str
    slot_availability: dict[str, bool]
    schedule: list[dict[str, Any]]
    waiting_list: list[dict[str, Any]]
    technician_slots: list[dict[str, Any]]
    audit: list[dict[str, Any]]


def _copy_state(state: WorkflowState) -> WorkflowState:
    copied = dict(state)
    copied["audit"] = list(state.get("audit", []))
    return copied


DNC_PATTERNS = (
    "do not call", "don't call", "dont call", "stop calling", "no more calls",
    "call mat karna", "dobara phone mat", "फोन मत करना", "दोबारा फोन मत करना",
    "मुझे कॉल मत करना", "फिर फोन मत करना",
)
URGENT_TERMS = (
    "burning smell", "smell of burning", "smoke", "sparks", "जलने की गंध",
    "जलने की बदबू", "धुआं", "चिंगारी",
)
APPLIANCE_TERMS = {
    "refrigerator": ("refrigerator", "fridge", "फ्रिज", "रेफ्रिजरेटर"),
    "air_conditioner": ("air conditioner", " ac ", "एसी", "एयर कंडीशनर"),
    "washing_machine": ("washing machine", "वॉशिंग मशीन", "वाशिंग मशीन"),
    "microwave": ("microwave", "माइक्रोवेव"),
    "television": ("television", " tv ", "टीवी"),
}


def _has_any(text: str, values: tuple[str, ...] | list[str]) -> bool:
    low = f" {text.lower()} "
    return any(value in low for value in values)


def _extract_dtmf(text: str) -> str | None:
    m = re.match(r"^\s*([1-3])(?:\s|[.,;:—–-]|$)", text)
    return m.group(1) if m else None


class CallingAgent:
    def run(self, s: WorkflowState) -> WorkflowState:
        s = _copy_state(s)
        raw = (s.get("response") or "").strip()
        choice = str(s.get("call_choice") or _extract_dtmf(raw) or "").strip()
        s["transcript"] = raw or "[no answer]"
        s["language"] = "hi" if re.search(r"[\u0900-\u097F]", raw) else "en"

        if not raw or raw.lower() in {"no answer", "no_answer", "timeout", "busy"}:
            intent, status = "no_answer", "no_answer"
        elif _has_any(raw, DNC_PATTERNS):
            intent, status = "do_not_call", "completed"
        elif choice == "1" or raw.lower() in {"confirm", "yes", "haan", "han", "हा", "हाँ", "हां", "पक्का"}:
            intent, status = "confirm", "completed"
        elif choice == "2" or raw.lower() in {"cancel", "रद्द", "रद्द करें", "नहीं आना"}:
            intent, status = "cancel", "completed"
        elif choice == "3" or raw.lower() in {"reschedule", "बदलना", "समय बदलो"}:
            intent, status = "reschedule", "completed"
        else:
            intent, status = "invalid_or_unclear", "completed"

        s["intent"], s["call_status"] = intent, status
        messages = {
            "confirm": ("Thank you. Please tell us the appliance problem, a nearby landmark and your preferred time slot.", "धन्यवाद। कृपया उपकरण की समस्या, नज़दीकी लैंडमार्क और पसंदीदा समय बताएं।"),
            "cancel": ("Your cancellation request has been recorded. Thank you.", "आपका रद्द करने का अनुरोध दर्ज कर लिया गया है। धन्यवाद।"),
            "reschedule": ("Please tell us your preferred time slot. We will check availability before confirming.", "कृपया अपना पसंदीदा समय बताएं। पुष्टि से पहले उपलब्धता जाँची जाएगी।"),
            "no_answer": ("No answer was received. The visit is not confirmed; a coordinator may follow up.", "जवाब नहीं मिला। आपकी विज़िट की पुष्टि नहीं हुई है; समन्वयक संपर्क कर सकते हैं।"),
            "do_not_call": ("Your no-further-calls request has been recorded.", "आपका दोबारा कॉल न करने का अनुरोध दर्ज कर लिया गया है।"),
            "invalid_or_unclear": ("Sorry, we did not recognise that choice. Please press 1 to confirm, 2 to cancel or 3 to reschedule.", "क्षमा करें, विकल्प समझ नहीं आया। पुष्टि के लिए 1, रद्द करने के लिए 2 या समय बदलने के लिए 3 दबाएँ।"),
        }
        english, hindi = messages[intent]
        s["response_message"] = hindi if s["language"] == "hi" else english
        s["next_prompt"] = "DTMF: 1=confirm, 2=cancel, 3=reschedule" if intent == "invalid_or_unclear" else ""
        s.setdefault("audit", []).append({
            "agent": "calling", "event": "call_response_captured",
            "intent": intent, "call_status": status, "raw": raw,
            "dtmf": choice or None, "agent_reply": s["response_message"],
        })
        return s


class DetailAgent:
    def __init__(self, chat_model=None):
        self.chat_model = chat_model

    def run(self, s: WorkflowState) -> WorkflowState:
        s = _copy_state(s)
        text = (s.get("detail_text") or s.get("transcript") or "").strip()
        lower = text.lower()

        appliance = None
        for canonical, terms in APPLIANCE_TERMS.items():
            if _has_any(lower, terms):
                appliance = canonical
                break

        landmark = None
        patterns = (
            r"(?:near|landmark|opposite|beside|पास|नज़दीक|नजदीक|के सामने|के पास)\s+([^,.!?;]+)",
            r"(?:लैंडमार्क)\s*[:：-]?\s*([^,.!?;]+)",
            r"([^,.!?;]+?)\s+के\s+पास",
        )
        for pattern in patterns:
            m = re.search(pattern, text, re.I)
            if m:
                landmark = m.group(1).strip()
                break

        slot = None
        if any(x in lower for x in ("after lunch", "post lunch", "दोपहर के बाद", "दोपहर बाद")):
            slot = "after_lunch"
        elif any(x in lower for x in ("morning", "सुबह", "प्रातः")):
            slot = "morning"
        elif any(x in lower for x in ("afternoon", "दोपहर")):
            slot = "afternoon"
        elif any(x in lower for x in ("evening", "शाम")):
            slot = "evening"

        vague = any(x in lower for x in (
            "maybe", "sometime", "some time", "whenever", "not sure", "around then",
            "शायद", "कभी भी", "पता नहीं", "लगभग उसी समय",
        ))
        problem = None
        if _has_any(lower, URGENT_TERMS):
            problem = "possible_burning_or_smoke"
        elif appliance:
            problem = "customer_reported_issue"

        if any(x in lower for x in ("how much", "price", "cost", "repair charge", "कितना", "कीमत", "खर्च")):
            s["faq_question"] = text
        problem_summary = None
        if problem == "possible_burning_or_smoke":
            problem_summary = "Customer reports possible burning smell, smoke or sparks."
        else:
            match = re.search(
                r"(?:problem is|issue is|problem:|issue:|has|is leaking|not cooling|not working|में समस्या|में दिक्कत|से पानी|काम नहीं कर रहा|काम नहीं कर रही)\s+([^,.!?;]+)",
                text, re.I,
            )
            if match:
                problem_summary = match.group(1).strip()

        extracted = {
            "appliance": appliance, "problem": problem,
            "problem_summary": problem_summary, "landmark": landmark,
            "preferred_slot": slot, "preference_ambiguous": vague,
            "language": s.get("language", "en"), "raw_text": text,
        }

        if self.chat_model is not None:
            try:
                from app.langchain_adapter import extract_with_langchain
                model_details = extract_with_langchain(self.chat_model, text).model_dump()
                for key in ("appliance", "problem_summary", "landmark", "preferred_time_slot"):
                    value = model_details.get(key)
                    if value:
                        extracted[{"preferred_time_slot": "preferred_slot"}.get(key, key)] = value
                extracted["preference_ambiguous"] = bool(
                    extracted["preference_ambiguous"] or model_details.get("ambiguous")
                )
                extracted["model_extraction"] = "langchain_structured_output"
                if model_details.get("urgent"):
                    problem = "possible_burning_or_smoke"
                    extracted["problem"] = problem
                extracted["model_needs_human"] = bool(model_details.get("needs_human"))
                if model_details.get("needs_human"):
                    s["human_required"] = True
                    s["reason"] = model_details.get("human_reason") or "LangChain extraction requested human review."
            except Exception as exc:
                extracted["model_extraction"] = "fallback_after_error"
                extracted["model_error"] = type(exc).__name__
                s.setdefault("audit", []).append({
                    "agent": "detail", "event": "langchain_fallback",
                    "error_type": type(exc).__name__,
                })

        missing = [
            label for key, label in (("appliance", "appliance"), ("problem_summary", "problem"),
                                     ("landmark", "address landmark"), ("preferred_slot", "preferred time slot"))
            if not extracted.get(key)
        ]
        extracted["missing_fields"] = missing
        s["extracted"] = extracted
        if vague:
            s["human_required"] = True
            s["reason"] = "Preferred time is ambiguous; human confirmation required."
        s.setdefault("audit", []).append({"agent": "detail", "extracted": s["extracted"]})
        return s


class DecisionAgent:
    def __init__(self, chat_model=None):
        self.chat_model = chat_model

    def run(self, s: WorkflowState) -> WorkflowState:
        s = _copy_state(s)
        intent = s.get("intent")
        detail = s.get("extracted", {})
        text = (s.get("transcript", "") + " " + s.get("detail_text", "")).lower()

        if intent == "do_not_call":
            s["decision"], s["reason"] = "suppress_contact", "Customer explicitly requested no further calls."
        elif intent == "no_answer":
            s["decision"], s["reason"] = "retry_or_human", "No answer; do not assume confirmation."
            s["human_required"] = True
        elif detail.get("problem") == "possible_burning_or_smoke":
            s["decision"], s["reason"] = "urgent_human", "Possible burning smell/smoke/sparks; urgent human handling."
            s["human_required"] = True
        elif intent == "invalid_or_unclear":
            s["decision"], s["reason"] = "human_review", "Invalid key or unclear response."
            s["human_required"] = True
        elif intent == "confirm" and any(x in text for x in (
            "actually", "not be home", "won't be home", "will not be home", "घर पर नहीं",
        )):
            s["decision"], s["reason"] = "human_review", "Customer contradicted initial confirmation."
            s["human_required"] = True
        elif s.get("faq_question"):
            from app.rag import answer
            faq_answer = answer(s["faq_question"], chat_model=self.chat_model)
            s["faq_answer"] = faq_answer
            if "human" in faq_answer.lower() or "coordinator" in faq_answer.lower():
                s["decision"], s["reason"] = "human_review", "The approved FAQ has no reliable answer; human response required."
                s["human_required"] = True
            elif intent == "cancel":
                s["decision"], s["reason"] = "release_slot", "Customer cancelled; slot can be offered to the waiting list."
            elif intent == "reschedule":
                s["decision"], s["reason"] = "reschedule_pending_capacity", "Requested slot must be capacity-checked before confirmation."
            elif intent == "confirm" and detail.get("missing_fields"):
                s["decision"], s["reason"] = (
                    "details_required",
                    "FAQ answered from approved mock content, but required service details are incomplete: "
                    + ", ".join(detail["missing_fields"]) + "."
                )
                s["next_prompt"] = "Please share the appliance, its problem, a nearby address landmark and your preferred time slot."
                s["human_required"] = False
            else:
                s["decision"], s["reason"] = "confirmed", "Customer confirmed the visit; FAQ answered from approved mock content."
        elif detail.get("preference_ambiguous"):
            s["decision"], s["reason"] = "human_review", "Preferred time is ambiguous and needs confirmation."
            s["human_required"] = True
        elif detail.get("model_needs_human"):
            s["decision"], s["reason"] = (
                "human_review", s.get("reason") or "LangChain extraction requested human review."
            )
            s["human_required"] = True
        elif intent == "cancel":
            s["decision"], s["reason"] = "release_slot", "Customer cancelled; slot can be offered to the waiting list."
        elif intent == "reschedule":
            requested = detail.get("preferred_slot")
            if not requested:
                s["decision"], s["reason"] = "human_review", "Reschedule requested without a clear slot."
                s["human_required"] = True
            elif s.get("slot_availability", {}).get(requested) is False:
                s["decision"], s["reason"] = "human_review", f"Requested {requested} slot is full; coordinator must offer an available alternative."
                s["human_required"] = True
            else:
                s["decision"], s["reason"] = "reschedule_pending_capacity", "Requested slot must be capacity-checked before confirmation."
        elif intent == "confirm" and detail.get("missing_fields"):
            missing = detail["missing_fields"]
            s["decision"], s["reason"] = (
                "details_required",
                "Customer confirmed the visit, but required service details are incomplete: " + ", ".join(missing) + "."
            )
            s["next_prompt"] = "Please share the appliance, its problem, a nearby address landmark and your preferred time slot."
            s["human_required"] = False
        elif intent == "confirm":
            s["decision"], s["reason"] = "confirmed", "Customer confirmed the visit and supplied the required service details."
        else:
            s["decision"], s["reason"] = "human_review", "Insufficient structured information."
            s["human_required"] = True

        s.setdefault("audit", []).append({
            "agent": "decision", "decision": s["decision"],
            "reason": s["reason"], "human_required": bool(s.get("human_required")),
        })
        return s


def build_schedule(visits: list[dict], waiting: list[dict], capacity: dict[str, int]) -> list[dict]:
    occupied: set[tuple[str, int]] = set()
    out: list[dict] = []
    for visit in visits:
        if visit.get("status") != "confirmed":
            continue
        key = (visit["technician"], int(visit["slot"]))
        if key in occupied:
            raise ValueError(f"Duplicate confirmed technician slot: {key}")
        occupied.add(key)
        out.append(dict(visit))

    open_slots = [
        (tech, slot)
        for tech, count in capacity.items()
        for slot in range(int(count))
        if (tech, slot) not in occupied
    ]
    for customer in sorted(waiting, key=lambda x: (x.get("priority", 100), x.get("created_at", ""))):
        if not open_slots:
            break
        tech, slot = open_slots.pop(0)
        out.append({
            "customer_id": customer["customer_id"],
            "technician": tech,
            "slot": slot,
            "status": "offered_from_waitlist",
            "reason": "Freed capacity; offer pending customer acceptance.",
        })
        occupied.add((tech, slot))

    assert len({(v["technician"], v["slot"]) for v in out}) == len(out)
    return out


def build_graph(chat_model=None):
    if chat_model is None:
        from app.langchain_adapter import configured_chat_model
        chat_model = configured_chat_model()
    calling, detail, decision = CallingAgent(), DetailAgent(chat_model), DecisionAgent(chat_model)
    if StateGraph is None:
        class OfflineGraph:
            def invoke(self, state):
                s = dict(state)
                s = calling.run(s)
                if s.get("intent") in {"confirm", "reschedule"}:
                    s = detail.run(s)
                return decision.run(s)
        return OfflineGraph()

    graph = StateGraph(WorkflowState)
    graph.add_node("calling", calling.run)
    graph.add_node("detail", detail.run)
    graph.add_node("decision", decision.run)
    graph.set_entry_point("calling")
    graph.add_conditional_edges(
        "calling",
        lambda s: "detail" if s.get("intent") in {"confirm", "reschedule"} else "decision",
        {"detail": "detail", "decision": "decision"},
    )
    graph.add_edge("detail", "decision")
    graph.add_edge("decision", END)
    return graph.compile()
