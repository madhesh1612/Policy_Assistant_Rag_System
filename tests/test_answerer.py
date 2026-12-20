import pytest

from src.answerer_agent import AnswererAgent, parse_answer
from src.citation_manager import Claim, claim_issues, format_citation, render_answer
from src.llm_client import AgentParseError, extract_json
from tests.conftest import ScriptedLLM
from tests.helpers import GOOD, answer_json


def test_extract_json_handles_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(AgentParseError):
        extract_json("no json here")


def test_parse_answer_and_render_with_citations():
    r = parse_answer(answer_json([GOOD]), "How many annual leave days?")
    assert r.can_answer and not r.is_abstention
    assert r.display_text().endswith("[Source: Page 1]")
    assert r.pages() == [1]


def test_abstention_message():
    r = parse_answer(answer_json([], can_answer=False, missing="no salary info"), "What is the salary increment percentage?")
    assert r.is_abstention
    assert "does not contain" in r.display_text() and "cannot provide a verified answer" in r.display_text()


def test_claim_without_statement_is_parse_error():
    with pytest.raises(AgentParseError):
        parse_answer('{"can_answer": true, "claims": [{"pages": [1]}]}', "q")


def test_citation_format_and_per_claim_pages():
    assert format_citation([2]) == "[Source: Page 2]"
    assert format_citation([3, 2, 2]) == "[Sources: Pages 2, 3]"
    text = render_answer([Claim("A", [1]), Claim("B", [2, 3])])
    assert "A [Source: Page 1]" in text and "B [Sources: Pages 2, 3]" in text


def test_invented_page_and_missing_quote_are_flagged(chunks):
    assert claim_issues(Claim("x", [9], "anything"), chunks)                       # page 9 never retrieved
    assert claim_issues(Claim("x", [1], ""), chunks)                               # no quote
    assert claim_issues(Claim("x", [1], "paid annual leave of 25 days"), chunks)   # quote not in page text
    assert not claim_issues(Claim("x", [1], "20 days of paid annual leave"), chunks)
    assert not claim_issues(Claim("x", [1], "", kind="INTERPRETATION"), chunks)


def test_answerer_retries_once_on_bad_json_then_fails(chunks):
    llm = ScriptedLLM(["garbage", answer_json([GOOD])])
    assert AnswererAgent(llm).answer("q", chunks).can_answer and llm.calls == 2
    with pytest.raises(AgentParseError):
        AnswererAgent(ScriptedLLM(["bad", "worse"])).answer("q", chunks)


def test_feedback_is_included_in_revision_prompt(chunks):
    llm = ScriptedLLM([answer_json([GOOD])])
    prev = parse_answer(answer_json([GOOD]), "q")
    AnswererAgent(llm).answer("q", chunks, feedback="Fix the number", previous=prev)
    assert "Fix the number" in llm.prompts[0] and "Page 2" in llm.prompts[0]
