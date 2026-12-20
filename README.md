# 🛡️ PolicyGuard AI – Two-Agent Policy Question Answering & Verification

## 1. Overview
PolicyGuard AI answers questions **only** from an uploaded HR / Leave Policy PDF. An **Answerer** agent drafts a cited
answer from the top-3 retrieved chunks; an independent **Checker** agent verifies every claim against the *same* chunks.
Unsupported answers go back for revision (**maximum 2 rounds**). If the document lacks the answer, the system abstains.

## 2. Problem statement
LLMs can sound confident while inventing policy details (a wrong leave-day count is a real HR risk). The goal is a RAG
system where every statement is traceable to a PDF page and independently checked.

## 3. Objectives
Factual accuracy first; page-level citations; clear abstention; a bounded, observable agent conversation; a simple,
explainable code base.

## 4. Features
PDF validation and page-aware extraction · character chunking with metadata · local embeddings · persistent ChromaDB ·
exactly-top-3 retrieval · Answerer + Checker agents · deterministic citation/quote guards · revision loop (cap 2) ·
Streamlit UI (KPIs, chat, agent conversation panel, evidence panel, copy button) · automated tests with mocked LLMs.

## 5. Technology stack
Python 3.10+ · ChromaDB (persistent, cosine) · `sentence-transformers/all-MiniLM-L6-v2` (local) · Google Gemini API
(free tier, `google-genai`) · PyMuPDF · Streamlit · python-dotenv · pandas · pytest.

## 6. Architecture
```
PDF → document_processor (PyMuPDF, per page) → chunking (500 chars / 100 overlap, per page)
    → embedding_manager (all-MiniLM-L6-v2) → vector_store (ChromaDB, metadata: doc, page, chunk)
Question → embed → retriever (top 3, one document only)
    → [ROUND 0] Answerer → Checker ─ APPROVE → final verified answer
                              └ REVISE → Answerer (rev 1) → Checker → … → Answerer (rev 2) → Checker (final) → stop
```
| Module | Responsibility |
|---|---|
| `document_processor.py` | validate PDF, extract text per page, warnings (empty pages, 3–5 page range) |
| `chunking.py` | page-aware overlapping chunks + metadata |
| `embedding_manager.py` | loads all-MiniLM-L6-v2 locally, embeds chunks and questions |
| `vector_store.py` | persistent Chroma collection, upsert (no duplicates), per-document query |
| `retriever.py` | top-3 retrieval, exposes real cosine distance |
| `llm_client.py` | Gemini wrapper (env key, retry on rate limit, key redaction) + JSON extraction |
| `answerer_agent.py` / `checker_agent.py` | Agents 1 and 2 |
| `citation_manager.py` | citation formatting + deterministic page/quote validation |
| `agent_orchestrator.py` | the revision loop and conversation log |
| `rag_pipeline.py` | ingestion + ask orchestration, active-document persistence |

## 7. Chunking
Unit = **characters** (not tokens), size **500**, overlap **100**, breaking at spaces where possible. Chunks are built
**per page**, so a chunk never mixes pages and its `page_number` is always right. Metadata: `document_id`,
`document_name`, `page_number`, `chunk_id`, `chunk_index`. Overlap protects sentences that straddle a boundary.

## 8. Embeddings (simple terms)
An embedding turns text into a list of numbers so that texts with similar *meaning* get nearby vectors. The same local
model embeds chunks and questions, so “carry over leave” can match “carried forward” without sharing exact words.
No embedding API is used.

## 9. ChromaDB & retrieval
Persistent collection `policy_documents` in `chroma_db/` (cosine space). Chunk IDs are deterministic
(`<docid>_p<page>_c<index>`) and written with `upsert`, so re-ingesting the same PDF never duplicates rows. Queries are
filtered by `document_id`, so documents are never mixed. The retriever returns **exactly 3** chunks (fewer only if the
document has fewer). The UI shows each chunk’s ID, page, text, and the **actual** cosine distance/similarity
(similarity = 1 − distance); nothing is invented.

## 10. The two agents
**Answerer** receives question + 3 chunks (+ Checker feedback on revisions) and returns structured JSON: `claims`
(statement, pages, verbatim evidence quote, EXPLICIT/INTERPRETATION), `can_answer`, `missing_information`,
`evidence_assessment` (an honest note, explicitly *not* a guarantee). **Checker** receives the question, the answer’s claims
and the *same* chunks, and judges every claim `SUPPORTED / PARTIALLY_SUPPORTED / UNSUPPORTED`, checks citations,
numbers/conditions, whether the question is answered, and whether an abstention is justified; it returns
`APPROVE` or `REVISE` with specific instructions.

## 11. Communication & revision loop
The orchestrator passes the Checker’s feedback text straight into the Answerer’s next prompt. Flow: initial answer →
verification → (if REVISE) revision 1 → verification 1 → (if REVISE) revision 2 → final verification → **stop**.
The loop is a bounded `while` with a hard-coded cap of 2 (callers cannot raise it). Labels shown in the UI:
`[USER] [ANSWERER] [CHECKER] [ANSWERER - REVISION 1] [CHECKER - VERIFICATION 1] [ANSWERER - REVISION 2] [CHECKER - FINAL VERIFICATION]`
— only stages that happened. After 2 failed revisions the result is marked **UNVERIFIED**, never “verified”; only claims
the Checker individually confirmed are shown, under a clear “NOT verified” notice.

## 12. Citations
Citations are rendered **by code** per claim (`[Source: Page 2]` / `[Sources: Pages 2, 3]`) from page numbers that must
belong to the retrieved chunks. Guards in code (not just the LLM) force REVISE when: a cited page was not retrieved, a
claim has no quote, or the quote does not appear verbatim on the cited page.

## 13. Hallucination prevention
1. Prompts forbid outside knowledge; temperature 0. 2. Answerer must give a verbatim quote per explicit claim.
3. Independent Checker verifies each claim. 4. **Fail-closed guards**: the Checker’s “APPROVE” is overridden if any claim
is not SUPPORTED, is missing from its report, or has a bad citation; unparseable agent output ends as UNVERIFIED.
5. Abstention (`can_answer=false`) is itself checked — the Checker rejects it if the chunks *do* contain the answer.
6. Similarity score is never treated as proof of an answer; sufficiency is decided by the agents.

## 14. Install & run
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your free key from https://aistudio.google.com/ in GEMINI_API_KEY
streamlit run app.py
```
First run downloads the ~90 MB embedding model once. Upload `data/leave_policy.pdf` (or your own), click **Process document**, ask a
question. Optional: set `GEMINI_MODEL` if the default `gemini-2.5-flash` is not on the free tier for your account.

## 15. Example questions
1. How many annual leave days are provided to employees? 2. Can unused annual leave be carried forward?
3. What is the annual salary increment percentage? (the sample policy does not say → expected abstention).
See `docs/example_conversation.md` for a revision-round walkthrough (scripted, clearly labelled).

## 16. Policy document source — ACTION REQUIRED
`data/leave_policy.pdf` is a **synthetic 4-page sample** for a fictional company (generated by
`data/generate_sample_policy.py`). It is **not an official or real-world document**, and no source URL exists for it.
The internship brief asks for a legitimate *public* 3–5 page leave policy, so before submitting, download one yourself and fill in:

| Field | Value |
|---|---|
| Original title | _TODO_ |
| Publishing organization | _TODO_ |
| Source URL | _TODO (copy the real URL)_ |
| Access date | _TODO_ |
| Page count | _TODO_ |

Do not fill these in unless you opened the document and verified them. If the real PDF is outside 3–5 pages, the app shows a warning.

## 17. Test results
`python -m pytest -q` → **40 passed** (run in the build environment, offline). Tests use a deterministic fake embedder and
scripted LLM replies, so they validate chunking, page preservation, top-3 retrieval, document isolation, duplicate
ingestion, citation guards, Checker overrides, the revision loop (including the hard cap of 2), abstention, invalid/missing
documents and one end-to-end pipeline run. **Not yet run here:** the real all-MiniLM-L6-v2 model and live Gemini calls
(no network access in the build environment). Run the three demo questions yourself and record real outputs.

## 18. Known limitations
Text-only PDFs (no OCR; tables/multi-column layouts may extract poorly) · only 3 chunks, so answers needing more context
may abstain · the Checker is an LLM (guards reduce but cannot eliminate errors) · verbatim-quote guard can reject a correct
answer if the model paraphrases the quote (costs a revision round) · free-tier rate limits (each question uses ≥2 LLM calls).

## 19. Future enhancements
OCR for scanned PDFs · hybrid (BM25 + vector) retrieval and reranking · configurable top-k · multi-document comparison ·
evaluation set with accuracy metrics · streaming responses.
