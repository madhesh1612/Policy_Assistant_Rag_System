import hashlib
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm_client import BaseLLMClient  # noqa: E402
from src.retriever import RetrievedChunk  # noqa: E402

SAMPLE_PDF = Path(__file__).resolve().parents[1] / "data" / "leave_policy.pdf"


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder so tests run offline (NOT the production model)."""
    model_name = "fake-bow-embedder"
    DIM = 256

    def embed_texts(self, texts):
        out = []
        for t in texts:
            v = [0.0] * self.DIM
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out

    def embed_query(self, q):
        return self.embed_texts([q])[0]


class ScriptedLLM(BaseLLMClient):
    """Returns pre-written replies in order; records prompts. Never touches the network."""
    def __init__(self, replies):
        self.replies, self.prompts, self.calls = list(replies), [], 0

    def generate(self, prompt, system=None):
        self.prompts.append(prompt)
        self.calls += 1
        return self.replies.pop(0)


@pytest.fixture
def chunks():
    return [
        RetrievedChunk(1, "doc_p1_c0", 1, "Every eligible full-time employee is entitled to 20 days of paid annual leave in each leave year.", 0.2),
        RetrievedChunk(2, "doc_p2_c3", 2, "Unused annual leave may be carried forward to the next leave year, subject to a maximum of 5 days.", 0.3),
        RetrievedChunk(3, "doc_p3_c5", 3, "The company observes 12 public holidays per year.", 0.5),
    ]
