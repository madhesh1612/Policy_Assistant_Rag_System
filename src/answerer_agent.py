"""Agent 1 - Answerer: answers ONLY from the retrieved chunks and supports revision."""
import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .citation_manager import Claim, render_answer, source_pages
from .llm_client import AgentParseError, BaseLLMClient, extract_json

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the ANSWERER agent of a policy question-answering system.
Rules you must follow:
1. Use ONLY the supplied document chunks. Never use outside knowledge. Never invent policy rules.
2. Every claim must cite the page number(s) shown in the chunk header it came from.
3. For each EXPLICIT claim, copy a SHORT verbatim quote (max ~200 characters, from a single chunk) as evidence.
4. Mark a claim "INTERPRETATION" only if it is a reasonable reading rather than literal policy text; say so in the statement.
5. If the chunks do not contain the answer (or the evidence is insufficient or conflicting), set "can_answer" to false and leave "claims" empty. Do NOT guess.
6. If you receive Checker feedback, fix every issue: remove or correct unsupported claims, fix citations.
Reply with ONE JSON object and nothing else, in exactly this shape:
{"can_answer": true|false,
 "claims": [{"statement": "...", "pages": [2], "evidence_quote": "...", "type": "EXPLICIT"|"INTERPRETATION"}],
 "missing_information": "what the document does not say (or empty)",
 "evidence_assessment": "short, honest note on how directly the chunks address the question; this is NOT a guarantee of correctness"}"""


def format_chunks(chunks: Sequence) -> str:
    return "\n\n".join(f"[Chunk {c.rank} | chunk_id={c.chunk_id} | Page {c.page_number}]\n{c.text}" for c in chunks)


@dataclass
class AnswererResponse:
    can_answer: bool
    claims: List[Claim] = field(default_factory=list)
    missing_information: str = ""
    evidence_assessment: str = ""
    question: str = ""

    @property
    def is_abstention(self) -> bool:
        return not self.can_answer or not self.claims

    def abstention_text(self) -> str:
        return (f"The provided policy document does not contain sufficient information to answer: "
                f"\"{self.question}\". I cannot provide a verified answer based on the available document.")

    def display_text(self) -> str:
        return self.abstention_text() if self.is_abstention else render_answer(self.claims)

    def pages(self) -> List[int]:
        return source_pages(self.claims)

    def to_dict(self) -> Dict:
        return {"can_answer": self.can_answer, "claims": [c.to_dict() for c in self.claims],
                "missing_information": self.missing_information,
                "evidence_assessment": self.evidence_assessment}


def parse_answer(raw: str, question: str) -> AnswererResponse:
    data = extract_json(raw)
    claims: List[Claim] = []
    for item in data.get("claims") or []:
        if not isinstance(item, dict) or not str(item.get("statement", "")).strip():
            raise AgentParseError("A claim is missing its statement.")
        try:
            pages = [int(p) for p in (item.get("pages") or [])]
        except (TypeError, ValueError) as exc:
            raise AgentParseError("Claim pages must be integers.") from exc
        kind = "INTERPRETATION" if str(item.get("type", "")).upper() == "INTERPRETATION" else "EXPLICIT"
        claims.append(Claim(str(item["statement"]).strip(), pages, str(item.get("evidence_quote", "")), kind))
    can_answer = bool(data.get("can_answer")) and bool(claims)
    return AnswererResponse(can_answer, claims if can_answer else [],
                            str(data.get("missing_information", "")),
                            str(data.get("evidence_assessment", "")), question)


class AnswererAgent:
    def __init__(self, llm: BaseLLMClient):
        self.llm = llm

    def build_prompt(self, question: str, chunks: Sequence, feedback: Optional[str] = None,
                     previous: Optional[AnswererResponse] = None) -> str:
        prompt = f"QUESTION:\n{question}\n\nDOCUMENT CHUNKS:\n{format_chunks(chunks)}\n"
        if feedback:
            prompt += ("\nYOUR PREVIOUS ANSWER:\n" + json.dumps(previous.to_dict() if previous else {}, indent=1) +
                       f"\n\nCHECKER FEEDBACK (revise your answer to resolve every point):\n{feedback}\n")
        return prompt

    def answer(self, question: str, chunks: Sequence, feedback: Optional[str] = None,
               previous: Optional[AnswererResponse] = None) -> AnswererResponse:
        prompt = self.build_prompt(question, chunks, feedback, previous)
        last_error: Optional[Exception] = None
        for _ in range(2):  # one retry if the reply is not valid JSON
            raw = self.llm.generate(prompt, system=SYSTEM_PROMPT)
            try:
                return parse_answer(raw, question)
            except AgentParseError as exc:
                last_error = exc
                logger.warning("Answerer reply unparseable: %s", exc)
        raise AgentParseError(f"Answerer reply could not be parsed ({last_error}).")
