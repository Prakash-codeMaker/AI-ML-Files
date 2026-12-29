"""Optional LangChain structured-output adapter."""
from __future__ import annotations
from typing import Literal
import os
from pydantic import BaseModel


class CustomerDetails(BaseModel):
    language: Literal["hi", "en", "unknown"] = "unknown"
    appliance: str | None = None
    problem_summary: str | None = None
    landmark: str | None = None
    preferred_time_slot: Literal["morning", "afternoon", "after_lunch", "evening"] | None = None
    ambiguous: bool = False
    urgent: bool = False
    do_not_call: bool = False
    needs_human: bool = False
    human_reason: str | None = None


def extract_with_langchain(chat_model, transcript: str) -> CustomerDetails:
    from langchain_core.prompts import ChatPromptTemplate
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Extract visit details from a customer transcript in Hindi or English.
Return only the requested structured fields. Never invent an address, price, or time.
Mark burning smell, smoke or sparks urgent=true and needs_human=true. Mark an unclear
or vague time preference ambiguous=true and needs_human=true. Respect do-not-call.
Do not provide repair instructions or diagnose equipment."""),
        ("human", "Transcript: {transcript}"),
    ])
    chain = prompt | chat_model.with_structured_output(CustomerDetails)
    return chain.invoke({"transcript": transcript})


def configured_chat_model():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "OPENAI_API_KEY is set but langchain-openai is not installed. "
            "Install requirements.txt to enable model-backed extraction."
        ) from exc
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    return ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key)
