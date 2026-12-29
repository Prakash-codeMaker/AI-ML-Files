"""Tiny, transparent retrieval over the supplied mock FAQ and price list."""
from __future__ import annotations
from pathlib import Path
import re

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FAQ = DATA_DIR / "faq.md"
PRICE_LIST = DATA_DIR / "pricing.md"


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9_]+|[\u0900-\u097F]+", text.lower()) if len(t) > 1}


def retrieve(question: str) -> tuple[str | None, float]:
    if not FAQ.exists():
        return None, 0.0
    chunks = []
    for source in (FAQ, PRICE_LIST):
        if source.exists():
            chunks.extend(
                line.strip("- \t")
                for line in source.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#")
            )
    q = _tokens(question)
    if not q:
        return None, 0.0
    ranked = []
    for chunk in chunks:
        c = _tokens(chunk)
        score = len(q & c) / max(1, len(q))
        if score:
            ranked.append((score, chunk))
    if not ranked:
        return None, 0.0
    score, chunk = max(ranked, key=lambda item: item[0])
    return (chunk, score) if score >= 0.18 else (None, score)


def answer(question: str, chat_model=None) -> str:
    q = question.lower()
    price_query = any(x in q for x in ("price", "cost", "charge", "कितना", "कीमत", "खर्च", "rate", "fee"))
    if any(x in q for x in ("burning smell", "smoke", "sparks", "जलने की गंध", "धुआं", "चिंगारी")):
        return "This may be urgent. I will alert a human coordinator now. Please do not open the appliance; a human will guide the next step."
    chunk, score = retrieve(question)
    if price_query and (chunk is None or "₹" not in chunk):
        return "The approved mock price list does not contain a matching item for this general repair-price question. I will pass this question to a human coordinator rather than guess."
    if chunk is None:
        return "I do not have that information in the approved FAQ. I will pass it to a human coordinator."
    if chat_model is not None:
        from langchain_core.prompts import ChatPromptTemplate
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Answer the customer using only the approved FAQ context.
Do not invent prices, warranties, availability or policies. If the context does
not answer the question, say so and request a human coordinator. Keep the answer
brief, polite and in the customer's language when possible."""),
            ("human", "Question: {question}\n\nApproved FAQ context: {context}"),
        ])
        response = (prompt | chat_model).invoke({"question": question, "context": chunk})
        content = getattr(response, "content", response)
        if isinstance(content, str) and content.strip():
            return content.strip()
    return chunk
