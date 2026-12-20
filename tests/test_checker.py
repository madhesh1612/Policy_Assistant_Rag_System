import pytest

from src.answerer_agent import parse_answer
from src.checker_agent import CheckerAgent
from src.llm_client import AgentParseError
from tests.conftest import ScriptedLLM
from tests.helpers import BAD_NUMBER, GOOD, answer_json, checker_json, claim


def verify(chunks, answer, checker_reply):
    resp = parse_answer(answer, "q")
    return CheckerAgent(ScriptedLLM([checker_reply])).verify("q", resp, chunks)


def test_approves_fully_supported_answer(chunks):
    rep = verify(chunks, answer_json([GOOD]), checker_json(["SUPPORTED"]))
    assert rep.approved and not rep.guard_notes


def test_checker_revise_is_respected(chunks):
    rep = verify(chunks, answer_json([BAD_NUMBER]), checker_json(["UNSUPPORTED"], "REVISE", "UNSUPPORTED",
                 instructions="20 not 25", unsupported=["25 days"]))
    assert not rep.approved and "20 not 25" in rep.feedback_text()


def test_lenient_llm_approval_is_overridden_for_unsupported_claim(chunks):
    rep = verify(chunks, answer_json([GOOD]), checker_json(["PARTIALLY_SUPPORTED"], "APPROVE"))
    assert not rep.approved and rep.guard_notes


def test_incorrect_citation_blocks_approval_even_if_llm_approves(chunks):
    wrong_page = claim("Carry forward max is 5 days.", [3], "maximum of 5 days")       # text is on page 2, not 3
    rep = verify(chunks, answer_json([wrong_page]), checker_json(["SUPPORTED"], "APPROVE"))
    assert not rep.approved and any("quote" in n.lower() for n in rep.guard_notes)


def test_invented_page_number_blocks_approval(chunks):
    rep = verify(chunks, answer_json([claim("x", [7], "y")]), checker_json(["SUPPORTED"], "APPROVE"))
    assert not rep.approved and any("not among the retrieved pages" in n for n in rep.guard_notes)


def test_missing_statement_verification_blocks_approval(chunks):
    rep = verify(chunks, answer_json([GOOD]), checker_json([], "APPROVE"))
    assert not rep.approved and any("not verified" in n for n in rep.guard_notes)


def test_answer_not_addressing_question_blocks_approval(chunks):
    assert not verify(chunks, answer_json([GOOD]), checker_json(["SUPPORTED"], answers=False)).approved


def test_abstention_requires_justification(chunks):
    abst = answer_json([], can_answer=False)
    assert verify(chunks, abst, checker_json([], "APPROVE", abstention=True)).approved
    assert not verify(chunks, abst, checker_json([], "APPROVE", abstention=False)).approved
    assert not verify(chunks, abst, checker_json([], "APPROVE", abstention=None)).approved


def test_checker_prompt_contains_the_same_chunks(chunks):
    llm = ScriptedLLM([checker_json(["SUPPORTED"])])
    CheckerAgent(llm).verify("q", parse_answer(answer_json([GOOD]), "q"), chunks)
    for c in chunks:
        assert c.chunk_id in llm.prompts[0] and c.text in llm.prompts[0]


def test_unparseable_checker_reply_raises(chunks):
    with pytest.raises(AgentParseError):
        CheckerAgent(ScriptedLLM(["nope", "still nope"])).verify("q", parse_answer(answer_json([GOOD]), "q"), chunks)
