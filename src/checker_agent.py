"""Agent 2 - Checker: verifies EVERY claim against the same three chunks. Fails closed."""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .answerer_agent import AnswererResponse, format_chunks
from .citation_manager import claim_issues
from .llm_client import AgentParseError, BaseLLMClient, extract_json

logger = logging.getLogger(__name__)
STATUSES = ("SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED")

SYSTEM_PROMPT = """You are the CHECKER agent. You independently verify an answer against the SAME document chunks the answerer saw.
Never use outside knowledge. Never approve a claim just because it sounds reasonable.
For EACH numbered claim decide:
- status: SUPPORTED (explicitly stated in the chunks), PARTIALLY_SUPPORTED (some part is stated, some part is not, or meaning is stretched), or UNSUPPORTED.
- Do numbers, dates, limits and conditions match the chunk text exactly? Is anything added that the document does not say? Is the policy meaning changed?
- citation_correct: does the cited page match the page header of the chunk containing the evidence?
Also decide whether the answer actually addresses the question.
If the answer is an ABSTENTION (no claims), decide "abstention_justified": true only if the chunks really lack the answer; false if the chunks do contain it.
Recommend "APPROVE" only if every claim is SUPPORTED with correct citations (or an abstention is justified). Otherwise "REVISE" with specific, actionable "revision_instructions".
Reply with ONE JSON object and nothing else:
{"statements": [{"claim_index": 1, "statement": "...", "status": "SUPPORTED|PARTIALLY_SUPPORTED|UNSUPPORTED",
   "evidence": "quote or explanation from the chunks", "supporting_pages": [2], "citation_correct": true, "issue": "empty if none"}],
 "answers_question": true,
 "abstention_justified": null,
 "overall_status": "SUPPORTED|PARTIALLY_SUPPORTED|UNSUPPORTED",
 "unsupported_statements": ["..."],
 "revision_instructions": "...",
 "recommendation": "APPROVE|REVISE"}"""


@dataclass
class StatementCheck:
    claim_index: int
    statement: str
    status: str
    evidence: str = ""
    supporting_pages: List[int] = field(default_factory=list)
    citation_correct: bool = True
    issue: str = ""


@dataclass
class CheckerReport:
    overall_status: str
    statements: List[StatementCheck]
    unsupported_statements: List[str]
    revision_instructions: str
    recommendation: str                      # APPROVE or REVISE (after code-level guards)
    answers_question: bool = True
    abstention_justified: Optional[bool] = None
    guard_notes: List[str] = field(default_factory=list)

    @property
    def approved(self) -> bool:
        return self.recommendation == "APPROVE"

    def feedback_text(self) -> str:
        parts = []
        if self.revision_instructions:
            parts.append(self.revision_instructions)
        parts += [f"Unsupported: {s}" for s in self.unsupported_statements]
        parts += [f"Citation/evidence check: {n}" for n in self.guard_notes]
        if not self.answers_question:
            parts.append("The answer does not address the user's question.")
        return "\n".join(parts) or "Revise the answer so every claim is fully supported by the chunks."

    def to_dict(self) -> Dict:
        return {"overall_status": self.overall_status, "recommendation": self.recommendation,
                "answers_question": self.answers_question, "abstention_justified": self.abstention_justified,
                "statements": [s.__dict__ for s in self.statements],
                "unsupported_statements": self.unsupported_statements,
                "revision_instructions": self.revision_instructions, "guard_notes": self.guard_notes}


def _status(value) -> str:
    value = str(value or "").upper().strip()
    return value if value in STATUSES else "UNSUPPORTED"   # unknown -> not supported


def parse_report(raw: str) -> CheckerReport:
    data = extract_json(raw)
    statements: List[StatementCheck] = []
    for item in data.get("statements") or []:
        if not isinstance(item, dict):
            raise AgentParseError("Malformed statement entry from Checker.")
        try:
            idx = int(item.get("claim_index"))
            pages = [int(p) for p in (item.get("supporting_pages") or [])]
        except (TypeError, ValueError) as exc:
            raise AgentParseError("Checker returned a non-numeric index or page.") from exc
        statements.append(StatementCheck(idx, str(item.get("statement", "")), _status(item.get("status")),
                                         str(item.get("evidence", "")), pages,
                                         bool(item.get("citation_correct", False)), str(item.get("issue", ""))))
    rec = str(data.get("recommendation", "")).upper().strip()
    just = data.get("abstention_justified")
    return CheckerReport(_status(data.get("overall_status")), statements,
                         [str(s) for s in (data.get("unsupported_statements") or [])],
                         str(data.get("revision_instructions", "")),
                         rec if rec in ("APPROVE", "REVISE") else "REVISE",
                         bool(data.get("answers_question", False)),
                         just if isinstance(just, bool) else None)


def apply_guards(report: CheckerReport, response: AnswererResponse, chunks: Sequence) -> CheckerReport:
    """Code-level safety net: the LLM's APPROVE is overridden whenever the facts disagree."""
    notes: List[str] = []
    if response.is_abstention:
        if report.abstention_justified is not True:
            notes.append("Abstention was not confirmed as justified by the retrieved chunks.")
    else:
        by_index = {s.claim_index: s for s in report.statements}
        for i, claim in enumerate(response.claims, start=1):
            stmt = by_index.get(i)
            if stmt is None:
                notes.append(f"Claim {i} was not verified by the Checker.")
            elif stmt.status != "SUPPORTED":
                notes.append(f"Claim {i} is {stmt.status}.")
            elif not stmt.citation_correct:
                notes.append(f"Claim {i} has an incorrect citation per the Checker.")
            for issue in claim_issues(claim, chunks):
                notes.append(f"Claim {i}: {issue}")
        if not report.answers_question:
            notes.append("Answer does not address the question.")
    if notes:
        report.guard_notes = notes
        if report.recommendation == "APPROVE":
            logger.info("Checker APPROVE overridden by guards: %s", notes)
        report.recommendation = "REVISE"
        if report.overall_status == "SUPPORTED":
            report.overall_status = "PARTIALLY_SUPPORTED"
    return report


class CheckerAgent:
    def __init__(self, llm: BaseLLMClient):
        self.llm = llm

    def build_prompt(self, question: str, response: AnswererResponse, chunks: Sequence) -> str:
        if response.is_abstention:
            answer = ("ABSTENTION: the answerer says the document does not contain the answer. "
                      f"missing_information: {response.missing_information}")
        else:
            answer = "\n".join(f"Claim {i}: {c.statement} | cited pages: {c.pages} | type: {c.kind} | "
                               f"evidence_quote: \"{c.evidence_quote}\""
                               for i, c in enumerate(response.claims, start=1))
        return (f"USER QUESTION:\n{question}\n\nANSWERER RESPONSE:\n{answer}\n\n"
                f"DOCUMENT CHUNKS (the only allowed evidence):\n{format_chunks(chunks)}\n")

    def verify(self, question: str, response: AnswererResponse, chunks: Sequence) -> CheckerReport:
        prompt = self.build_prompt(question, response, chunks)
        last_error: Optional[Exception] = None
        for _ in range(2):
            raw = self.llm.generate(prompt, system=SYSTEM_PROMPT)
            try:
                return apply_guards(parse_report(raw), response, chunks)
            except AgentParseError as exc:
                last_error = exc
                logger.warning("Checker reply unparseable: %s", exc)
        raise AgentParseError(f"Checker reply could not be parsed ({last_error}).")
