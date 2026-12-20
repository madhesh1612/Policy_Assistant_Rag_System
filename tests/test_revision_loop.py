from src.agent_orchestrator import ABSTAINED, UNVERIFIED, VERIFIED, run_revision_loop
from src.answerer_agent import AnswererAgent
from src.checker_agent import CheckerAgent
from tests.conftest import ScriptedLLM
from tests.helpers import BAD_NUMBER, GOOD, answer_json, checker_json


def run(chunks, answerer_replies, checker_replies, q="How many annual leave days?"):
    a, c = ScriptedLLM(answerer_replies), ScriptedLLM(checker_replies)
    return run_revision_loop(q, chunks, AnswererAgent(a), CheckerAgent(c)), a, c


def labels(res):
    return [t.label for t in res.turns]


def test_approved_first_time_no_revision(chunks):
    res, a, c = run(chunks, [answer_json([GOOD])], [checker_json(["SUPPORTED"])])
    assert res.status == VERIFIED and res.revision_rounds == 0
    assert labels(res) == ["[USER]", "[ANSWERER]", "[CHECKER]"]
    assert "[Source: Page 1]" in res.final_text and res.source_pages == [1]


def test_one_revision_then_approved(chunks):
    res, a, c = run(chunks, [answer_json([BAD_NUMBER]), answer_json([GOOD])],
                    [checker_json(["UNSUPPORTED"], "REVISE", "UNSUPPORTED", instructions="Use 20 days."),
                     checker_json(["SUPPORTED"])])
    assert res.status == VERIFIED and res.revision_rounds == 1
    assert labels(res) == ["[USER]", "[ANSWERER]", "[CHECKER]", "[ANSWERER - REVISION 1]", "[CHECKER - VERIFICATION 1]"]
    assert "Use 20 days." in a.prompts[1]            # feedback really reached the Answerer
    assert "25" not in res.final_text


def test_max_two_revisions_then_unverified(chunks):
    revise = checker_json(["UNSUPPORTED"], "REVISE", "UNSUPPORTED", instructions="Wrong.")
    res, a, c = run(chunks, [answer_json([BAD_NUMBER])] * 5, [revise] * 5)
    assert res.revision_rounds == 2 and res.status == UNVERIFIED
    assert a.calls == 3 and c.calls == 3             # initial + exactly 2 revisions; never more
    assert labels(res)[-2:] == ["[ANSWERER - REVISION 2]", "[CHECKER - FINAL VERIFICATION]"]
    assert "25" not in res.final_text and "no verified answer" in res.final_text
    assert res.source_pages == []


def test_hard_cap_cannot_be_raised(chunks):
    revise = checker_json(["UNSUPPORTED"], "REVISE", "UNSUPPORTED")
    a, c = ScriptedLLM([answer_json([BAD_NUMBER])] * 10), ScriptedLLM([revise] * 10)
    res = run_revision_loop("q", chunks, AnswererAgent(a), CheckerAgent(c), max_revisions=99)
    assert res.revision_rounds == 2 and a.calls == 3


def test_unverified_result_keeps_only_individually_supported_claims(chunks):
    two = answer_json([GOOD, BAD_NUMBER])
    rev = checker_json(["SUPPORTED", "UNSUPPORTED"], "REVISE", "PARTIALLY_SUPPORTED", instructions="Drop claim 2.")
    res, _, _ = run(chunks, [two] * 3, [rev] * 3)
    assert res.status == UNVERIFIED and "20 days" in res.final_text and "25 days" not in res.final_text
    assert "NOT verified" in res.final_text


def test_abstention_for_unanswerable_question(chunks):
    res, _, _ = run(chunks, [answer_json([], can_answer=False, missing="no salary data")],
                    [checker_json([], "APPROVE", abstention=True)], q="What is the annual salary increment percentage?")
    assert res.status == ABSTAINED and res.revision_rounds == 0
    assert "does not contain" in res.final_text and "%" not in res.final_text


def test_wrongful_abstention_is_sent_back_for_revision(chunks):
    res, _, _ = run(chunks, [answer_json([], can_answer=False), answer_json([GOOD])],
                    [checker_json([], "REVISE", "UNSUPPORTED", abstention=False, instructions="Answer is on page 1."),
                     checker_json(["SUPPORTED"])])
    assert res.status == VERIFIED and res.revision_rounds == 1


def test_unparseable_agent_reply_ends_safely(chunks):
    res, _, _ = run(chunks, ["junk", "junk"], [])
    assert res.status == UNVERIFIED and res.error and "no verified answer" in res.final_text.lower()


def test_end_to_end_pipeline_with_scripted_llm(tmp_path):
    from src.rag_pipeline import PolicyPipeline
    from src.vector_store import VectorStore
    from tests.conftest import SAMPLE_PDF, FakeEmbedder
    quote = {"statement": "Unused annual leave can be carried forward, up to a maximum of 5 days.", "pages": [2],
             "evidence_quote": "carried forward to the next leave year, subject to a maximum of 5 days", "type": "EXPLICIT"}
    llm = ScriptedLLM([answer_json([quote]), checker_json(["SUPPORTED"])])
    db = str(tmp_path / "db")
    pipe = PolicyPipeline(FakeEmbedder(), VectorStore(db), lambda: llm, db)
    pipe.ingest(SAMPLE_PDF.read_bytes(), "leave_policy.pdf")
    res = pipe.ask("Can unused annual leave be carried forward?")
    assert len(res.chunks) == 3 and res.status == VERIFIED and res.source_pages == [2]
