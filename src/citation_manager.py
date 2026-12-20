"""Citations are built from retrieved-chunk metadata and validated in code, not trusted from the LLM."""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set


@dataclass
class Claim:
    statement: str
    pages: List[int] = field(default_factory=list)
    evidence_quote: str = ""
    kind: str = "EXPLICIT"          # EXPLICIT policy statement or INTERPRETATION

    def to_dict(self) -> Dict:
        return {"statement": self.statement, "pages": self.pages,
                "evidence_quote": self.evidence_quote, "type": self.kind}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def format_citation(pages: Sequence[int]) -> str:
    unique = sorted(set(int(p) for p in pages))
    if not unique:
        return ""
    if len(unique) == 1:
        return f"[Source: Page {unique[0]}]"
    return f"[Sources: Pages {', '.join(str(p) for p in unique)}]"


def allowed_pages(chunks: Sequence) -> Set[int]:
    return {c.page_number for c in chunks}


def claim_issues(claim: Claim, chunks: Sequence) -> List[str]:
    """Deterministic citation checks: page must be retrieved, quote must appear on that page."""
    issues: List[str] = []
    if not claim.pages:
        return ["No page citation given."]
    valid = allowed_pages(chunks)
    bad = [p for p in claim.pages if p not in valid]
    if bad:
        issues.append(f"Cites page(s) {sorted(set(bad))} which are not among the retrieved pages {sorted(valid)}.")
        return issues
    if claim.kind == "EXPLICIT":
        quote = normalize(claim.evidence_quote)
        if not quote:
            issues.append("No verbatim evidence quote supplied for an explicit claim.")
        else:
            page_text = normalize(" ".join(c.text for c in chunks if c.page_number in claim.pages))
            if quote not in page_text:
                issues.append("Evidence quote was not found verbatim on the cited page(s).")
    return issues


def source_pages(claims: Sequence[Claim]) -> List[int]:
    return sorted({p for c in claims for p in c.pages})


def render_answer(claims: Sequence[Claim]) -> str:
    """One line per claim with its OWN citation, so different claims keep different pages."""
    return "\n".join(f"- {c.statement} {format_citation(c.pages)}".rstrip() for c in claims)
