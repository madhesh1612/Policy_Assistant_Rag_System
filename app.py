"""PolicyGuard AI - Intelligent Policy Assistant (Streamlit UI)."""
import html
import json
import logging

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from src.agent_orchestrator import ABSTAINED, UNVERIFIED, VERIFIED
from src.document_processor import DocumentError
from src.embedding_manager import MODEL_NAME, EmbeddingError, EmbeddingManager
from src.llm_client import GeminiClient, LLMError
from src.rag_pipeline import PipelineError, PolicyPipeline
from src.vector_store import VectorStore, VectorStoreError

load_dotenv(override=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
st.set_page_config(page_title="PolicyGuard AI", page_icon="🛡️", layout="wide")

EXAMPLES = ["How many annual leave days are provided to employees?",
            "Can unused annual leave be carried forward?",
            "What is the annual salary increment percentage?"]
STYLE = {  # role -> (background, border)
    "USER": ("#F3F4F6", "#6B7280"), "ANSWERER": ("#E3F2FD", "#1E88E5"), "CHECKER": ("#FFF3E0", "#FB8C00"),
    "SYSTEM": ("#F3F4F6", "#6B7280"), "APPROVED": ("#E8F5E9", "#43A047"), "UNSUPPORTED": ("#FFEBEE", "#E53935")}


@st.cache_resource(show_spinner="Loading embedding model (first run downloads ~90 MB)...")
def get_embedder() -> EmbeddingManager:
    mgr = EmbeddingManager()
    mgr._load()
    return mgr


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore("chroma_db")


def init_state():
    if "pipeline" not in st.session_state:
        try:
            st.session_state.pipeline = PolicyPipeline(EmbeddingManager(), get_store(), GeminiClient)
        except VectorStoreError as exc:
            st.error(str(exc)); st.stop()
    # The Gemini client is created on the first question and kept on the pipeline.
    # Drop it each run so a changed GEMINI_API_KEY is picked up without a restart.
    st.session_state.pipeline._agents = None
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("ingestion", None)
    st.session_state.setdefault("last_upload", None)


def box(role: str, title: str, body: str, style_key: str = None):
    bg, border = STYLE[style_key or role]
    st.markdown(f"<div style='background:{bg};border-left:6px solid {border};padding:10px 14px;margin:6px 0;"
                f"border-radius:6px;color:#111'><b>{html.escape(title)}</b><br>"
                f"<span style='white-space:pre-wrap'>{html.escape(body)}</span></div>", unsafe_allow_html=True)


def copy_button(text: str, key: str):
    components.html(f"""<button id="b{key}" style="padding:6px 12px;border-radius:6px;border:1px solid #888;cursor:pointer">
      📋 Copy answer</button><script>
      document.getElementById("b{key}").onclick = async () => {{
        try {{ await navigator.clipboard.writeText({json.dumps(text)}); document.getElementById("b{key}").innerText="✅ Copied"; }}
        catch (e) {{ document.getElementById("b{key}").innerText="Copy blocked by browser"; }} }};</script>""", height=45)


def stats():
    h = st.session_state.history
    return {"asked": len(h), "verified": sum(r.status == VERIFIED for r in h),
            "revised": sum(r.status == VERIFIED and r.revision_rounds > 0 for r in h),
            "unanswered": sum(r.status in (ABSTAINED, UNVERIFIED) for r in h)}


def sidebar(pipe: PolicyPipeline):
    with st.sidebar:
        st.markdown("## 🛡️ PolicyGuard AI")
        st.caption("Intelligent Policy Assistant")
        up = st.file_uploader("Upload Policy Document (PDF)", type=None, key="uploader")
        reprocess = st.checkbox("Reprocess even if already indexed")
        if up is not None and st.button("Process document", use_container_width=True):
            try:
                with st.spinner("Extracting, chunking and embedding..."):
                    pipe.embedder = get_embedder()
                    pipe.retriever.embedder = pipe.embedder
                    st.session_state.ingestion = pipe.ingest(up.getvalue(), up.name, reprocess)
                    st.session_state.history = []
            except (DocumentError, PipelineError, EmbeddingError, VectorStoreError) as exc:
                st.error(str(exc))
        cur = pipe.current
        st.divider()
        st.markdown("**Current document**")
        if cur:
            st.write(cur.document_name)
            st.write(f"Pages: **{cur.total_pages}** | Chunks: **{cur.total_chunks}**")
        else:
            st.info("No document loaded.")
        st.write(f"Embedding model: `{MODEL_NAME}`")
        st.write(f"ChromaDB: {'✅ ready' if get_store() else '❌'} — {get_store().total_chunks()} chunks stored")
        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.history = []; st.rerun()
        if st.button("Reset document", use_container_width=True):
            pipe.reset_document(); st.session_state.history = []; st.session_state.ingestion = None; st.rerun()


def render_result(res, idx: int):
    st.markdown(f"**Final answer** — status: `{res.status}` | revision rounds: **{res.revision_rounds}**")
    if res.status == VERIFIED:
        box("APPROVED", "✅ VERIFIED ANSWER", res.final_text, "APPROVED")
    elif res.status == ABSTAINED:
        box("SYSTEM", "ℹ️ NOT IN DOCUMENT (verified abstention)" if res.final_report else "ℹ️ NOT IN DOCUMENT", res.final_text)
    else:
        box("UNSUPPORTED", "⚠️ NOT VERIFIED", res.final_text, "UNSUPPORTED")
    if res.source_pages:
        st.caption("Source pages: " + ", ".join(map(str, res.source_pages)))
    copy_button(res.final_text, f"{idx}")
    if res.evidence:
        with st.expander("Supporting evidence"):
            for e in res.evidence:
                st.markdown(f"- “{e['quote']}” (page {', '.join(map(str, e['pages']))})")
    with st.expander("View Agent Communication"):
        for t in res.turns:
            key = t.role
            if t.role == "CHECKER" and t.payload.get("recommendation") == "APPROVE":
                key = "APPROVED"
            elif t.role == "CHECKER" and t.payload.get("recommendation") == "REVISE":
                box("CHECKER", t.label, t.content, "CHECKER")
                continue
            box(t.role, t.label, t.content, key)
    with st.expander("Retrieved Evidence (top 3 chunks)"):
        if res.chunks:
            st.dataframe(pd.DataFrame([{"Rank": c.rank, "Chunk ID": c.chunk_id, "Page": c.page_number,
                                        "Cosine distance": round(c.distance, 4),
                                        "Cosine similarity": round(c.similarity, 4)} for c in res.chunks]),
                         hide_index=True, use_container_width=True)
            for c in res.chunks:
                st.markdown(f"**{c.chunk_id}** — Page {c.page_number}")
                st.text(c.text)
        else:
            st.write("No chunks retrieved.")


def main():
    init_state()
    pipe: PolicyPipeline = st.session_state.pipeline
    sidebar(pipe)
    st.title("🛡️ PolicyGuard AI – Intelligent Policy Assistant")
    st.caption("Two-agent RAG: an Answerer drafts, a Checker verifies every claim against the retrieved pages.")

    ing, s = st.session_state.ingestion, stats()
    cols = st.columns(5)
    for col, (label, val) in zip(cols, [("Chunks", pipe.current.total_chunks if pipe.current else 0),
                                        ("Questions asked", s["asked"]), ("Verified answers", s["verified"]),
                                        ("Revised answers", s["revised"]), ("Unanswered", s["unanswered"])]):
        col.metric(label, val)
    if pipe.current:
        st.success(f"Current policy: **{pipe.current.document_name}** ({pipe.current.total_pages} pages)")
    if ing:
        with st.expander("Ingestion summary", expanded=True):
            st.write(f"Pages processed: **{ing.total_pages}** | Characters extracted: **{ing.total_characters}** | "
                     f"Chunks: **{ing.total_chunks}** | Embeddings generated now: **{ing.total_embeddings_generated}**")
            st.write(f"ChromaDB: {ing.status}")
            for w in ing.warnings:
                st.warning(w)

    for i, res in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.write(res.question)
        with st.chat_message("assistant"):
            render_result(res, i)

    st.markdown("**Example questions**")
    ex_cols = st.columns(len(EXAMPLES))
    for col, q in zip(ex_cols, EXAMPLES):
        if col.button(q, key=f"ex_{q}"):
            st.session_state.pending = q
    with st.form("ask_form", clear_on_submit=True):
        typed = st.text_input("Ask a question about the policy document")
        submitted = st.form_submit_button("Ask")
    question = st.session_state.pop("pending", None) or (typed if submitted else None)
    if submitted and not typed.strip() and not question:
        st.warning("Please enter a question.")
    if question:
        try:
            with st.spinner("Retrieving evidence and running Answerer + Checker..."):
                pipe.embedder = get_embedder()
                pipe.retriever.embedder = pipe.embedder
                st.session_state.history.append(pipe.ask(question))
            st.rerun()
        except (PipelineError, EmbeddingError, VectorStoreError, LLMError) as exc:
            st.error(str(exc))


main()
