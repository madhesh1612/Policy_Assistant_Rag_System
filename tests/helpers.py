import json


def answer_json(claims=None, can_answer=True, missing=""):
    return json.dumps({"can_answer": can_answer, "claims": claims or [], "missing_information": missing,
                       "evidence_assessment": "test"})


def claim(statement, pages, quote, kind="EXPLICIT"):
    return {"statement": statement, "pages": pages, "evidence_quote": quote, "type": kind}


def checker_json(statuses, rec="APPROVE", overall="SUPPORTED", abstention=None, answers=True, citation_ok=True,
                 instructions="", unsupported=None):
    return json.dumps({
        "statements": [{"claim_index": i + 1, "statement": f"c{i+1}", "status": s, "evidence": "e",
                        "supporting_pages": [1], "citation_correct": citation_ok, "issue": ""}
                       for i, s in enumerate(statuses)],
        "answers_question": answers, "abstention_justified": abstention, "overall_status": overall,
        "unsupported_statements": unsupported or [], "revision_instructions": instructions, "recommendation": rec})


GOOD = claim("Employees get 20 days of paid annual leave per leave year.", [1],
             "entitled to 20 days of paid annual leave")
BAD_NUMBER = claim("Employees get 25 days of paid annual leave.", [1], "entitled to 25 days of paid annual leave")
