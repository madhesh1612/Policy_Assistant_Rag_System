"""Answerer <-> Checker conversation with a HARD cap of 2 revision rounds."""
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .answerer_agent import AnswererAgent, AnswererResponse
from .checker_agent import CheckerAgent, CheckerReport
from .citation_manager import render_answer, source_pages
from .llm_client import AgentParseError

logger = logging.getLogger(__name__)
MAX_REVISIONS = 2
VERIFIED, ABSTAINED, UNVERIFIED = "VERIFIED", "ABSTAINED", "UNVERIFIED"


@dataclass
class Turn:
    label: str            # e.g. "[ANSWERER - REVISION 1]"
    role: str             # USER | ANSWERER | CHECKER | SYSTEM
    content: str
    payload: Dict = field(default_factory=dict)


@dataclass
class OrchestrationResult:
    question: str
    chunks: List
    turns: List[Turn]
    status: str                       # VERIFIED | ABSTAINED | UNVERIFIED
    final_text: str
    source_pages: List[int]
    revision_rounds: int
    final_response: Optional[AnswererResponse] = None
    final_report: Optional[CheckerReport] = None
    error: str = ""
    evidence: List[Dict] = field(default_factory=list)   # supporting quotes for the final answer


def _checker_summary(report: CheckerReport) -> str:
    lines = [f"Overall: {report.overall_status} | Recommendation: {report.recommendation}"]
    for s in report.statements:
        lines.append(f"  Claim {s.claim_index}: {s.status} (pages {s.supporting_pages}) {s.issue}".rstrip())
    if report.abstention_justified is not None:
        lines.append(f"  Abstention justified: {report.abstention_justified}")
    if report.guard_notes:
        lines += [f"  Guard: {n}" for n in report.guard_notes]
    if not report.approved:
        lines.append(f"Feedback to Answerer: {report.feedback_text()}")
    return "\n".join(lines)


def _verified_subset_text(response: AnswererResponse, report: CheckerReport) -> str:
    ok = {s.claim_index for s in report.statements if s.status == "SUPPORTED" and s.citation_correct}
    kept = [c for i, c in enumerate(response.claims, start=1) if i in ok]
    return render_answer(kept) if kept else ""


def abstain_result(question: str, chunks: Sequence, reason: str) -> OrchestrationResult:
    """Used when retrieval gives nothing usable: no LLM call, no guessing."""
    text = (f"The provided policy document does not contain sufficient information to answer: "
            f"\"{question}\". I cannot provide a verified answer based on the available document. ({reason})")
    return OrchestrationResult(question, list(chunks), [Turn("[USER]", "USER", question),
                               Turn("[SYSTEM]", "SYSTEM", reason)], ABSTAINED, text, [], 0)


def run_revision_loop(question: str, chunks: Sequence, answerer: AnswererAgent, checker: CheckerAgent,
                      max_revisions: int = MAX_REVISIONS) -> OrchestrationResult:
    max_revisions = min(max_revisions, MAX_REVISIONS)          # never exceed the hard cap
    turns = [Turn("[USER]", "USER", question)]
    response: Optional[AnswererResponse] = None
    report: Optional[CheckerReport] = None
    revisions = 0
    try:
        response = answerer.answer(question, chunks)
        turns.append(Turn("[ANSWERER]", "ANSWERER", response.display_text(), response.to_dict()))
        report = checker.verify(question, response, chunks)
        turns.append(Turn("[CHECKER]", "CHECKER", _checker_summary(report), report.to_dict()))
        while not report.approved and revisions < max_revisions:       # bounded: at most 2 iterations
            revisions += 1
            response = answerer.answer(question, chunks, feedback=report.feedback_text(), previous=response)
            turns.append(Turn(f"[ANSWERER - REVISION {revisions}]", "ANSWERER",
                              response.display_text(), response.to_dict()))
            report = checker.verify(question, response, chunks)
            label = "[CHECKER - FINAL VERIFICATION]" if revisions == max_revisions else f"[CHECKER - VERIFICATION {revisions}]"
            turns.append(Turn(label, "CHECKER", _checker_summary(report), report.to_dict()))
    except AgentParseError as exc:
        turns.append(Turn("[SYSTEM]", "SYSTEM", f"Agent reply could not be parsed: {exc}"))
        return OrchestrationResult(question, list(chunks), turns, UNVERIFIED,
                                   "The answer could not be verified because an agent returned an unreadable response. "
                                   "No verified answer is available.", [], revisions, response, report, error=str(exc))

    if report.approved and response.is_abstention:
        return OrchestrationResult(question, list(chunks), turns, ABSTAINED, response.abstention_text(),
                                   [], revisions, response, report)
    if report.approved:
        evidence = [{"statement": c.statement, "quote": c.evidence_quote, "pages": c.pages} for c in response.claims]
        return OrchestrationResult(question, list(chunks), turns, VERIFIED, render_answer(response.claims),
                                   source_pages(response.claims), revisions, response, report, evidence=evidence)

    # Not approved after the final revision: never present as verified.
    partial = _verified_subset_text(response, report)
    text = (f"I could not fully verify an answer after {revisions} revision round(s), so no verified answer is "
            "provided. Unsupported or unconfirmed claims have been withheld.")
    if partial:
        text += "\n\nStatements the Checker individually confirmed (the overall answer is NOT verified):\n" + partial
    return OrchestrationResult(question, list(chunks), turns, UNVERIFIED, text, [], revisions, response, report)
