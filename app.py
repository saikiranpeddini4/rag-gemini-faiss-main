
"""Streamlit front-end for the Gemini + FAISS hybrid RAG system.

Run:
    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import streamlit as st

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.store import VectorStore


# ============================================================================
# Page configuration
# ============================================================================

st.set_page_config(
    page_title="Gemini RAG",
    page_icon="📚",
    layout="wide",
)

BASE = Settings.from_env()


# ============================================================================
# Cached resources
# ============================================================================

@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    """Load the persistent FAISS and SQLite vector store."""
    return VectorStore(Path(index_dir), dim)


@st.cache_resource(show_spinner=False)
def get_client(
    api_key: str,
    embed_model: str,
    gen_model: str,
    dim: int,
) -> GeminiClient:
    """Reuse the Gemini client across Streamlit reruns."""
    settings = replace(
        BASE,
        api_key=api_key,
        embed_model=embed_model,
        gen_model=gen_model,
        embed_dim=dim,
    )
    return GeminiClient(settings)


# ============================================================================
# Source rendering
# ============================================================================

def render_sources(sources: list[dict]) -> None:
    """Display retrieved document chunks and retrieval information."""

    with st.expander(f"📎 Sources ({len(sources)})"):
        for source in sources:
            page = (
                f" · page {source['page']}"
                if source.get("page")
                else ""
            )

            dense_rank = source.get("dense_rank") or "–"
            bm25_rank = source.get("bm25_rank") or "–"

            ranks = f"dense #{dense_rank} · BM25 #{bm25_rank}"

            st.markdown(
                f"**[{source['n']}] {source['source']}**{page}"
            )

            st.caption(
                f"Score: {source['score']} · {ranks}"
            )

            text = source.get("text", "")
            st.caption(
                text[:700] + ("…" if len(text) > 700 else "")
            )

            st.divider()


# ============================================================================
# Session state
# ============================================================================

ss = st.session_state

ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])


# ============================================================================
# Initialize vector store
# ============================================================================

try:
    store = get_store(
        str(BASE.index_dir),
        BASE.embed_dim,
    )

except ValueError as error:
    st.error(str(error))
    st.stop()


# ============================================================================
# Sidebar
# ============================================================================

with st.sidebar:

    st.title("📚 Gemini RAG")

    # ------------------------------------------------------------------------
    # Gemini API configuration
    # ------------------------------------------------------------------------

    st.subheader("🔑 Gemini API")

    api_key = st.text_input(
        "Gemini API key",
        type="password",
        placeholder=(
            "Loaded from .env"
            if BASE.api_key
            else "Enter your API key"
        ),
        help="Get an API key from https://aistudio.google.com/apikey",
    ) or BASE.api_key

    gen_model = st.text_input(
        "Generation model",
        BASE.gen_model,
    )

    client = (
        get_client(
            api_key,
            BASE.embed_model,
            gen_model,
            BASE.embed_dim,
        )
        if api_key
        else None
    )

    if not client:
        st.warning(
            "Enter a Gemini API key to ingest documents and chat."
        )

    # ------------------------------------------------------------------------
    # Chunking configuration
    # ------------------------------------------------------------------------

    st.subheader("✂️ Chunking")

    with st.expander("Chunking settings", expanded=True):

        strategies = [
            "semantic",
            "fixed",
            "recursive",
            "token",
            "markdown",
        ]

        default_strategy = (
            BASE.chunking_strategy
            if BASE.chunking_strategy in strategies
            else "semantic"
        )

        chunking_strategy = st.selectbox(
            "Chunking strategy",
            strategies,
            index=strategies.index(default_strategy),
            help=(
                "Choose how documents are divided "
                "before embedding."
            ),
        )

        # Initialize settings from configuration.
        pct = float(BASE.breakpoint_percentile)
        min_c = BASE.min_chunk_chars
        max_c = BASE.max_chunk_chars
        sentence_overlap = BASE.overlap_sentences

        chunk_size = BASE.chunk_size
        chunk_overlap = BASE.chunk_overlap

        if chunking_strategy == "semantic":

            st.caption(
                "Semantic chunking uses embedding similarity "
                "to detect topic changes."
            )

            pct = st.slider(
                "Breakpoint percentile",
                50,
                99,
                int(BASE.breakpoint_percentile),
                help=(
                    "Higher values generally produce "
                    "fewer breakpoints."
                ),
            )

            min_c, max_c = st.slider(
                "Chunk size range (characters)",
                100,
                4000,
                (
                    BASE.min_chunk_chars,
                    BASE.max_chunk_chars,
                ),
                step=50,
            )

            sentence_overlap = st.slider(
                "Sentence overlap",
                0,
                3,
                BASE.overlap_sentences,
            )

        else:

            st.caption(
                "Character-based or token-based chunking "
                "with configurable overlap."
            )

            chunk_size = st.slider(
                "Chunk size",
                100,
                4000,
                BASE.chunk_size,
                step=50,
            )

            max_overlap = min(500, chunk_size - 1)

            chunk_overlap = st.slider(
                "Chunk overlap",
                0,
                max_overlap,
                min(BASE.chunk_overlap, max_overlap),
                step=5,
            )

        st.caption(
            f"Selected strategy: **{chunking_strategy.capitalize()}**"
        )

    # ------------------------------------------------------------------------
    # Document ingestion
    # ------------------------------------------------------------------------

    st.subheader("📥 Ingest documents")

    files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or Markdown files",
        type=[
            extension.lstrip(".")
            for extension in sorted(SUPPORTED_EXTENSIONS)
        ],
        accept_multiple_files=True,
        key=f"uploader_{ss.uploader_key}",
    )

    force = st.checkbox(
        "Force re-ingest unchanged files",
        value=False,
    )

    if st.button(
        "Ingest documents",
        type="primary",
        disabled=not (files and client),
        use_container_width=True,
    ):

        cfg = replace(
            BASE,
            api_key=api_key,
            chunking_strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            breakpoint_percentile=float(pct),
            min_chunk_chars=min_c,
            max_chunk_chars=max_c,
            overlap_sentences=sentence_overlap,
        )

        ingestor = IngestionPipeline(
            store,
            client,
            cfg,
        )

        BASE.uploads_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        progress_bar = st.progress(0.0)
        log = []

        for file in files:

            destination = (
                BASE.uploads_dir / Path(file.name).name
            )

            destination.write_bytes(
                file.getbuffer()
            )

            try:

                result = ingestor.ingest_path(
                    destination,
                    force=force,
                    progress=lambda stage, fraction, name=file.name: (
                        progress_bar.progress(
                            min(max(fraction, 0.0), 1.0),
                            text=f"{name}: {stage}",
                        )
                    ),
                )

                if result.status == "ingested":
                    message = (
                        f"✅ {result.name}: "
                        f"{result.status} "
                        f"({result.n_chunks} chunks)"
                    )

                elif result.status == "skipped":
                    message = (
                        f"⏭️ {result.name}: "
                        "unchanged, skipped"
                    )

                else:
                    message = (
                        f"⚠️ {result.name}: "
                        "no extractable text"
                    )

                log.append(message)

            except Exception as error:

                log.append(
                    f"❌ {file.name}: {error}"
                )

        ss.ingest_log = log

        st.rerun()

    # Display ingestion results.
    if ss.ingest_log:

        st.subheader("Ingestion results")

        for message in ss.ingest_log:
            st.write(message)

    # ------------------------------------------------------------------------
    # Indexed document management
    # ------------------------------------------------------------------------

    st.subheader("📂 Indexed documents")

    stats = store.stats()

    st.caption(
        f"{stats['documents']} documents · "
        f"{stats['chunks']} chunks · "
        f"Embedding dimension: {stats['dim']}"
    )

    for document in store.list_documents():

        col1, col2 = st.columns([5, 1])

        col1.markdown(
            f"**{document['name']}**  \n"
            f"<small>{document['n_chunks']} chunks</small>",
            unsafe_allow_html=True,
        )

        if col2.button(
            "🗑️",
            key=f"delete_{document['doc_id']}",
            help="Delete this document from the index",
        ):

            store.delete_document(document["name"])

            uploaded_file = (
                BASE.uploads_dir / document["name"]
            )

            uploaded_file.unlink(missing_ok=True)

            st.rerun()

    if st.button(
        "↻ Reload index from disk",
        use_container_width=True,
    ):

        store.reload()
        st.rerun()

    # ------------------------------------------------------------------------
    # Retrieval configuration
    # ------------------------------------------------------------------------

    st.subheader("🔎 Retrieval")

    top_k = st.slider(
        "Top-K chunks",
        1,
        15,
        BASE.top_k,
    )

    alpha = st.slider(
        "Dense ↔ BM25 weight",
        0.0,
        1.0,
        BASE.alpha,
        0.05,
        help=(
            "1.0 = dense retrieval only. "
            "0.0 = keyword retrieval only."
        ),
    )

    fusion = st.selectbox(
        "Fusion method",
        ["rrf", "weighted"],
        help="RRF = Reciprocal Rank Fusion.",
    )

    rewrite = st.checkbox(
        "Rewrite follow-up questions (+1 LLM call)",
        value=True,
    )

    # ------------------------------------------------------------------------
    # Chat management
    # ------------------------------------------------------------------------

    if st.button(
        "Clear chat",
        use_container_width=True,
    ):

        ss.messages = []
        st.rerun()


# ============================================================================
# Main chat interface
# ============================================================================

st.header("Chat with your documents")

st.caption(
    "Hybrid retrieval · Gemini embeddings · FAISS · BM25 · "
    f"{BASE.chunking_strategy.capitalize()} default chunking · "
    "persistent index"
)

has_docs = stats["chunks"] > 0

if not has_docs:

    st.info(
        "No documents indexed yet. Upload files in the sidebar. "
        "You can start with data/sample/rag_overview.md."
    )


# ============================================================================
# Display previous messages
# ============================================================================

for message in ss.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            render_sources(message["sources"])


# ============================================================================
# Question answering
# ============================================================================

question = st.chat_input(
    "Ask a question about your documents...",
    disabled=not (client and has_docs),
)

if question:

    history = [
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in ss.messages
    ]

    ss.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:

            cfg = replace(
                BASE,
                api_key=api_key,
                gen_model=gen_model,
            )

            rag = RAGPipeline(
                store,
                client,
                cfg,
            )

            with st.spinner("Retrieving relevant documents..."):

                search_question = (
                    rag.condense_question(question, history)
                    if rewrite
                    else question
                )

                hits = rag.retrieve(
                    search_question,
                    top_k=top_k,
                    alpha=alpha,
                    fusion=fusion,
                )

            if search_question != question:

                st.caption(
                    f"🔎 Searched for: *{search_question}*"
                )

            answer = st.write_stream(
                rag.stream_answer(
                    question,
                    hits,
                    history,
                )
            )

            sources = [
                hit.to_dict(index)
                for index, hit in enumerate(hits, 1)
            ]

            if sources:
                render_sources(sources)

            ss.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )

        except Exception as error:

            st.error(
                f"Request failed: {error}"
            )

            st.caption(
                "Check your Gemini API key, model configuration, "
                "network connection, and API rate limits."
            )
