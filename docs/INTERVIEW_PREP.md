# Interview prep – PolicyGuard AI

**What is RAG?** Retrieval-Augmented Generation: fetch relevant passages from your own documents first, then make the LLM answer *from those passages*. It grounds answers in real data and allows citations.

**Why chunking?** Whole documents are too big/noisy for precise search and prompts. Small chunks (500 chars, 100 overlap) give focused matches; overlap avoids losing sentences at boundaries; per-page chunking keeps page numbers exact.

**What are embeddings?** Numeric vectors capturing meaning. Similar meaning → nearby vectors. We use all-MiniLM-L6-v2 (384 dimensions) locally.

**What is ChromaDB?** An open-source vector database. It stores chunk text, vectors and metadata, persists to disk, and finds nearest vectors (cosine distance) with metadata filters.

**Semantic search / retrieval?** Embed the question, find the chunks whose vectors are closest — matches meaning, not just keywords. Retrieval = that lookup step before generation.

**Why three chunks?** The task specifies top-3: enough context for most policy questions, small enough to keep prompts focused and to let the Checker re-read exactly the same evidence. Trade-off: multi-section questions may need more.

**Role of Agent 1?** Draft the answer only from the chunks, with per-claim page citations and verbatim evidence quotes; abstain if evidence is missing; revise on feedback.

**Role of Agent 2?** Independently audit every claim (SUPPORTED / PARTIALLY / UNSUPPORTED), check citations and numbers, confirm abstentions are justified, then APPROVE or REVISE with actionable instructions.

**How do they communicate?** Through the orchestrator: the Checker’s structured feedback is inserted into the Answerer’s next prompt together with its previous answer; every turn is logged and shown in the UI.

**Revision loop?** Answer → check → (REVISE) revise → check → (REVISE) revise → final check → stop. Hard cap of 2 revisions; initial answer doesn’t count. If still not approved, mark UNVERIFIED and withhold unsupported claims.

**Preventing hallucination?** Evidence-only prompts, temperature 0, verbatim quotes, independent Checker, code-level guards that override a lenient “APPROVE” (bad page, missing quote, unsupported/missing claim), checked abstention, fail-closed on parse errors.

**Unanswerable questions?** Answerer sets `can_answer=false`; Checker confirms the chunks truly lack the answer; the app states the document doesn’t contain it and invents nothing. A high similarity score alone never counts as proof.

**Limitations?** No OCR, LLM-based checker can still err, top-3 context limit, free-tier rate limits, quote guard can be strict, English-focused model.

## Code walkthrough order (for a demo)
`document_processor` → `chunking` → `embedding_manager` → `vector_store` → `retriever` → `answerer_agent` → `checker_agent` (+ `apply_guards`) → `citation_manager` → `agent_orchestrator` (the loop) → `rag_pipeline` → `app.py` → `tests/test_revision_loop.py`.
