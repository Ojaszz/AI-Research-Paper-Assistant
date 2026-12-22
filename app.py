"""AI Research Paper Assistant — Streamlit application.

A complete RAG-powered research assistant for uploading, summarizing,
analyzing, and chatting with academic research papers.
"""

import os
import textwrap
from typing import List, Optional

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dotenv import load_dotenv

from modules.pdf_processor import extract_pdf_text, validate_pdf, get_file_size_mb
from modules.text_chunker import chunk_documents, chunk_text
from modules.embedding_engine import EmbeddingEngine
from modules.vector_store import VectorStore
from modules.rag_pipeline import RAGPipeline
from modules.summarizer import Summarizer
from modules.paper_analyzer import analyze_paper, compare_papers, extract_keywords
from modules.export_manager import (
    export_summary,
    export_comparison,
    export_chat,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# LLM Provider interface (configurable — local or API-backed)
# ---------------------------------------------------------------------------
class LLMProvider:
    """Base class for LLM providers."""

    def generate(self, prompt: str) -> Optional[str]:
        raise NotImplementedError


class NoOpLLM(LLMProvider):
    """No LLM configured — honest fallback that never fabricates answers."""

    def generate(self, prompt: str) -> Optional[str]:
        return None


class HuggingFaceAPI(LLMProvider):
    """Hugging Face Inference API provider (free tier)."""

    def __init__(self, api_token: str, model: str = "HuggingFaceH4/zephyr-7b-beta"):
        self.api_token = api_token
        self.model = model

    def generate(self, prompt: str) -> Optional[str]:
        try:
            import requests  # imported lazily so the app imports cleanly
        except Exception:
            return None
        url = f"https://api-inference.huggingface.co/models/{self.model}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        payload = {
            "inputs": prompt,
            "parameters": {"max_new_tokens": 512, "temperature": 0.3},
        }
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
        except Exception:
            return None
        if resp.status_code != 200:
            st.error(f"Hugging Face API error (status {resp.status_code}): {resp.text[:300]}")
            return None
        try:
            data = resp.json()
        except Exception:
            st.error("Hugging Face API returned an invalid response.")
            return None
        if isinstance(data, list) and len(data) > 0:
            return data[0].get("generated_text", "")
        if isinstance(data, dict):
            return data.get("generated_text", "")
        return None


class LocalTransformersLLM(LLMProvider):
    """Local transformers model — runs offline after the first download."""

    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None

    @property
    def model(self):
        if self._model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        return self._model

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            _ = self.model  # triggers load
        return self._tokenizer

    def generate(self, prompt: str) -> Optional[str]:
        try:
            import torch
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=1024, temperature=0.7, do_sample=True
                )
            text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            if text.strip():
                return text
        except Exception as exc:
            st.error(f"Local model generation failed: {exc}")
            return None
        st.warning("Local model returned an empty response.")
        return None


def build_llm_provider(provider_name: str) -> LLMProvider:
    """Build the configured LLM provider based on the selection."""
    if provider_name == "None (no LLM)":
        return NoOpLLM()
    if provider_name == "Hugging Face Inference API":
        token = os.getenv("HUGGINGFACE_API_TOKEN", "")
        if not token:
            st.warning(
                "HUGGINGFACE_API_TOKEN not set in .env. Falling back to "
                "retrieval-only mode (no synthesized answers)."
            )
            return NoOpLLM()
        return HuggingFaceAPI(token)
    if provider_name == "Local Transformers (flan-t5-small)":
        return LocalTransformersLLM()
    return NoOpLLM()


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "documents": [],
        "chunks": [],
        "vector_store": None,
        "embedding_engine": None,
        "rag_pipeline": None,
        "summarizer": None,
        "llm_provider": None,
        "chat_history": [],
        "llm_provider_name": "None (no LLM)",
        "analysis_cache": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

# ---------------------------------------------------------------------------
# Theming (dark / light)
# ---------------------------------------------------------------------------
def inject_css(dark_mode: bool) -> None:
    bg = "#0f172a" if dark_mode else "#f8fafc"
    surface = "#1e293b" if dark_mode else "#ffffff"
    text = "#f1f5f9" if dark_mode else "#0f172a"
    muted = "#94a3b8" if dark_mode else "#64748b"
    border = "#334155" if dark_mode else "#e2e8f0"
    accent = "#38bdf8"
    accent_hover = "#0ea5e9"
    card_bg = "#1e293b" if dark_mode else "#ffffff"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        [data-testid="stSidebar"] {{
            background-color: {surface};
            border-right: 1px solid {border};
        }}
        .metric-card {{
            background: {card_bg};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 16px;
            box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);
        }}
        .metric-value {{
            font-size: 28px;
            font-weight: 700;
            color: {accent};
        }}
        .metric-label {{
            font-size: 13px;
            color: {muted};
            margin-top: 4px;
        }}
        .page-title {{
            font-size: 32px;
            font-weight: 800;
            margin: 0 0 8px 0;
            letter-spacing: -0.5px;
        }}
        .page-subtitle {{
            font-size: 16px;
            color: {muted};
            margin: 0 0 24px 0;
        }}
        .source-card {{
            background: {surface};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 12px;
            margin: 8px 0;
            font-size: 13px;
        }}
        .source-title {{
            font-weight: 700;
            color: {accent};
            margin-bottom: 4px;
        }}
        .stButton>button {{
            border-radius: 8px;
            font-weight: 600;
        }}
        .suggestion-chip {{
            background: {surface};
            border: 1px solid {border};
            border-radius: 20px;
            padding: 6px 14px;
            font-size: 13px;
            margin: 4px 6px 4px 0;
            display: inline-block;
            cursor: pointer;
            color: {text};
        }}
        .suggestion-chip:hover {{
            border-color: {accent};
        }}
        .empty-state {{
            color: {muted};
            text-align: center;
            padding: 40px 20px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            '<div style="font-size:20px;font-weight:800;margin-bottom:8px;">'
            '📄 Research Assistant</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div style="font-size:12px;color:#94a3b8;margin-bottom:24px;">'
            'AI-powered RAG research assistant</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Navigation")
        pages = [
            "Dashboard",
            "Upload PDFs",
            "Summarization",
            "Research Chat (RAG)",
            "Paper Analysis",
            "Multi-Paper Comparison",
            "Keyword Extraction",
            "Export",
        ]
        selection = st.radio("Go to", pages, label_visibility="collapsed")

        st.markdown("---")
        st.markdown("### LLM Provider")
        provider_options = [
            "None (no LLM)",
            "Hugging Face Inference API",
            "Local Transformers (flan-t5-small)",
        ]
        provider = st.selectbox(
            "LLM provider", provider_options,
            index=provider_options.index(st.session_state.llm_provider_name),
            key="llm_provider_select",
        )
        if provider != st.session_state.llm_provider_name:
            st.session_state.llm_provider_name = provider
            st.session_state.llm_provider = build_llm_provider(provider)
            st.session_state.rag_pipeline = RAGPipeline(
                st.session_state.vector_store,
                st.session_state.embedding_engine,
                st.session_state.llm_provider,
            ) if st.session_state.vector_store else None
            st.session_state.summarizer = Summarizer(st.session_state.llm_provider)
            st.rerun()

        st.markdown("---")
        st.markdown("### Status")
        doc_count = len(st.session_state.documents)
        chunk_count = len(st.session_state.chunks)
        st.write(f"**Documents:** {doc_count}")
        st.write(f"**Indexed chunks:** {chunk_count}")
        st.write(f"**LLM:** {provider}")

        st.markdown("---")
        st.markdown(
            '<div style="font-size:11px;color:#64748b;">'
            'Never hardcode API keys. Set HUGGINGFACE_API_TOKEN in .env.</div>',
            unsafe_allow_html=True,
        )

    return selection


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ensure_components() -> None:
    """Ensure embedding engine and vector store exist."""
    if st.session_state.embedding_engine is None:
        st.session_state.embedding_engine = EmbeddingEngine()
    if st.session_state.vector_store is None:
        st.session_state.vector_store = VectorStore(
            dimension=384,  # all-MiniLM-L6-v2 output dimension
            index_path="data/index.faiss",
            meta_path="data/index.pkl",
        )
        # Try to load an existing index.
        st.session_state.vector_store.load()
    if st.session_state.llm_provider is None:
        st.session_state.llm_provider = build_llm_provider(
            st.session_state.llm_provider_name
        )
    if st.session_state.rag_pipeline is None and st.session_state.vector_store is not None:
        st.session_state.rag_pipeline = RAGPipeline(
            st.session_state.vector_store,
            st.session_state.embedding_engine,
            st.session_state.llm_provider,
        )
    else:
        st.session_state.rag_pipeline = RAGPipeline(
            st.session_state.vector_store,
            st.session_state.embedding_engine,
            st.session_state.llm_provider,
        )
    # Always refresh with the current LLM provider (provider can change
    # mid-session via the sidebar dropdown).
    st.session_state.summarizer = Summarizer(st.session_state.llm_provider)


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_dashboard() -> None:
    st.markdown('<div class="page-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Overview of your uploaded research papers and indexed knowledge base.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    doc_count = len(st.session_state.documents)
    chunk_count = len(st.session_state.chunks)
    pages_total = sum(d.get("pages", 0) for d in st.session_state.documents)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Documents uploaded", str(doc_count))
    with col2:
        metric_card("Indexed chunks", str(chunk_count))
    with col3:
        metric_card("Total pages", str(pages_total))
    with col4:
        metric_card("LLM provider", st.session_state.llm_provider_name)

    st.markdown("---")

    if doc_count == 0:
        st.markdown(
            '<div class="empty-state">'
            '<h3>No documents uploaded yet</h3>'
            '<p>Go to <b>Upload PDFs</b> to add research papers and build your '
            'knowledge base.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    st.subheader("Uploaded Documents")
    rows = []
    for d in st.session_state.documents:
        rows.append({
            "Paper": d["name"],
            "Pages": d["pages"],
            "Status": "Indexed" if not d.get("error") else "Error",
            "Error": d.get("error", ""),
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Documents over time (mocked by upload order) — simple bar of chunk counts per doc.
    st.subheader("Chunks per Document")
    chart_data = pd.DataFrame([
        {"Paper": d["name"], "Chunks": d.get("chunk_count", 0)}
        for d in st.session_state.documents
    ])
    if not chart_data.empty and chart_data["Chunks"].sum() > 0:
        fig = px.bar(chart_data, x="Paper", y="Chunks",
                     color_discrete_sequence=["#38bdf8"])
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f1f5f9"),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Index documents to see the chunks-per-document chart.")


def page_upload() -> None:
    st.markdown('<div class="page-title">Upload PDFs</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Upload one or more research papers. Text is '
        'extracted, chunked, and indexed into FAISS for RAG-based chat.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    uploaded = st.file_uploader(
        "Choose PDF files", type=["pdf"], accept_multiple_files=True
    )

    if uploaded:
        new_docs = 0
        progress = st.progress(0)
        for i, up in enumerate(uploaded):
            file_bytes = up.read()
            if not validate_pdf(file_bytes):
                st.error(f"{up.name} is not a valid PDF.")
                progress.progress((i + 1) / len(uploaded))
                continue

            size_mb = get_file_size_mb(file_bytes)
            if size_mb > 50:
                st.warning(f"{up.name} is large ({size_mb:.1f} MB). Processing may be slow.")

            # Save to a temp file for PyMuPDF.
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            doc = extract_pdf_text(tmp_path)
            os.unlink(tmp_path)

            if doc.error:
                st.error(f"{doc.name}: {doc.error}")
                progress.progress((i + 1) / len(uploaded))
                continue

            # Avoid duplicates by name.
            if any(d["name"] == doc.name for d in st.session_state.documents):
                st.warning(f"{doc.name} already uploaded — skipping.")
                progress.progress((i + 1) / len(uploaded))
                continue

            # Chunk and index.
            chunks = chunk_text(doc.text, doc.page_texts)
            if not chunks:
                st.warning(f"{doc.name} produced no indexable chunks.")
                progress.progress((i + 1) / len(uploaded))
                continue

            embeddings = st.session_state.embedding_engine.embed_texts(
                [c.text for c in chunks]
            )
            chunk_meta = [
                {
                    "text": c.text,
                    "page": c.page,
                    "document": doc.name,
                }
                for c in chunks
            ]
            st.session_state.vector_store.add(embeddings, chunk_meta)
            st.session_state.vector_store.save()

            st.session_state.documents.append({
                "name": doc.name,
                "pages": doc.pages,
                "text": doc.text,
                "page_texts": doc.page_texts,
                "error": None,
                "chunk_count": len(chunks),
            })
            st.session_state.chunks.extend(chunk_meta)
            new_docs += 1
            progress.progress((i + 1) / len(uploaded))

        if new_docs:
            # Rebuild RAG pipeline so it sees the updated store.
            st.session_state.rag_pipeline = RAGPipeline(
                st.session_state.vector_store,
                st.session_state.embedding_engine,
                st.session_state.llm_provider,
            )
            st.success(f"{new_docs} document(s) uploaded and indexed.")
        else:
            st.info("No new documents were added.")

    st.markdown("---")
    st.subheader("Remove Documents")
    if st.session_state.documents:
        to_remove = st.multiselect(
            "Select documents to remove",
            [d["name"] for d in st.session_state.documents],
        )
        if st.button("Remove selected", type="primary"):
            remove_set = set(to_remove)
            st.session_state.documents = [
                d for d in st.session_state.documents if d["name"] not in remove_set
            ]
            st.session_state.chunks = [
                c for c in st.session_state.chunks if c["document"] not in remove_set
            ]
            # Rebuild the whole vector store from remaining chunks.
            st.session_state.vector_store.clear()
            if st.session_state.chunks:
                embeddings = st.session_state.embedding_engine.embed_texts(
                    [c["text"] for c in st.session_state.chunks]
                )
                st.session_state.vector_store.add(
                    embeddings, st.session_state.chunks
                )
                st.session_state.vector_store.save()
            st.session_state.rag_pipeline = RAGPipeline(
                st.session_state.vector_store,
                st.session_state.embedding_engine,
                st.session_state.llm_provider,
            )
            st.success(f"Removed {len(to_remove)} document(s).")
            st.rerun()
    else:
        st.info("No documents to remove.")


def page_summarization() -> None:
    st.markdown('<div class="page-title">Summarization</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Generate structured summaries of research papers.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    if not st.session_state.documents:
        st.markdown(
            '<div class="empty-state">'
            '<h3>No documents uploaded</h3>'
            '<p>Upload papers first on the <b>Upload PDFs</b> page.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    doc_names = [d["name"] for d in st.session_state.documents]
    selected = st.selectbox("Select a paper", doc_names)

    doc = next(d for d in st.session_state.documents if d["name"] == selected)

    summary_type = st.radio(
        "Summary type",
        ["Short", "Detailed", "Bullet-point", "Beginner-friendly"],
        horizontal=True,
    )

    if st.button("Generate summary", type="primary"):
        with st.spinner("Summarizing..."):
            summary = st.session_state.summarizer.summarize(doc["text"], summary_type)
        st.session_state[f"summary_{selected}"] = summary

    if f"summary_{selected}" in st.session_state:
        st.markdown("### Summary")
        st.markdown(st.session_state[f"summary_{selected}"])

        st.markdown("---")
        st.subheader("Export")
        col_txt, col_pdf = st.columns(2)
        with col_txt:
            txt_bytes = export_summary(
                st.session_state[f"summary_{selected}"], selected
            )["txt"]
            st.download_button(
                "Download TXT", data=txt_bytes,
                file_name=f"summary_{selected}.txt", mime="text/plain",
            )
        with col_pdf:
            pdf_bytes = export_summary(
                st.session_state[f"summary_{selected}"], selected
            )["pdf"]
            st.download_button(
                "Download PDF", data=pdf_bytes,
                file_name=f"summary_{selected}.pdf", mime="application/pdf",
            )


def page_chat() -> None:
    st.markdown('<div class="page-title">Research Chat (RAG)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Ask questions about your uploaded papers. Answers are '
        'grounded in the retrieved document passages with page references.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    if not st.session_state.documents or st.session_state.rag_pipeline is None:
        st.markdown(
            '<div class="empty-state">'
            '<h3>No documents indexed</h3>'
            '<p>Upload and index papers first, then ask questions here.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    st.subheader("Suggested prompts")
    suggestions = [
        "Summarize this research paper.",
        "Explain the proposed methodology.",
        "What are the major research findings?",
        "What algorithms are used?",
        "Identify research gaps.",
        "Explain this paper like I am a beginner.",
    ]
    cols = st.columns(3)
    for i, suggestion in enumerate(suggestions):
        with cols[i % 3]:
            if st.button(suggestion, key=f"sugg_{i}", use_container_width=True):
                st.session_state.pending_query = suggestion

    # Handle a pending query from a suggestion chip.
    pending = st.session_state.pop("pending_query", None)

    default_query = pending if pending else ""
    query = st.text_input("Ask a question about your papers", value=default_query,
                          placeholder="e.g. What is the proposed methodology?")
    top_k = st.slider("Number of source passages to retrieve", 1, 10, 5)

    if st.button("Ask", type="primary") or pending:
        if not query or not query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving and generating answer..."):
                answer, sources = st.session_state.rag_pipeline.generate_answer(
                    query, top_k=top_k
                )
            st.session_state.chat_history.append({
                "role": "user", "content": query,
            })
            st.session_state.chat_history.append({
                "role": "assistant", "content": answer, "sources": sources,
            })

    st.markdown("---")
    st.subheader("Conversation")
    if not st.session_state.chat_history:
        st.info("Your conversation will appear here.")
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(
                f'<div style="background:#1e293b;padding:12px;border-radius:8px;'
                f'margin:6px 0;display:inline-block;max-width:70%;"><b>You:</b> '
                f'{msg["content"]}</div>', unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="background:#0f172a;padding:12px;border-radius:8px;'
                f'margin:6px 0;display:inline-block;max-width:85%;"><b>Assistant:</b> '
                f'{msg["content"]}</div>', unsafe_allow_html=True,
            )
            if msg.get("sources"):
                with st.expander(f"View {len(msg['sources'])} source passage(s)"):
                    for src in msg["sources"]:
                        st.markdown(
                            f'<div class="source-card">'
                            f'<div class="source-title">Source (Page '
                            f'{src.get("page", "?")})</div>'
                            f'{src.get("text", "")[:700]}'
                            f'{"..." if len(src.get("text", "")) > 700 else ""}'
                            f'</div>', unsafe_allow_html=True,
                        )


def page_analysis() -> None:
    st.markdown('<div class="page-title">Paper Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Analyze research methodology, algorithms, datasets, '
        'findings, limitations, and future scope of each paper.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    if not st.session_state.documents:
        st.markdown(
            '<div class="empty-state">'
            '<h3>No documents uploaded</h3>'
            '<p>Upload papers first on the <b>Upload PDFs</b> page.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    doc_names = [d["name"] for d in st.session_state.documents]
    selected = st.selectbox("Select a paper", doc_names, key="analysis_paper")
    doc = next(d for d in st.session_state.documents if d["name"] == selected)

    cache_key = f"analysis_{selected}"
    if cache_key not in st.session_state.analysis_cache:
        with st.spinner("Analyzing paper..."):
            st.session_state.analysis_cache[cache_key] = analyze_paper(doc["text"])
    analysis = st.session_state.analysis_cache[cache_key]

    col1, col2 = st.columns(2)
    with col1:
        metric_card("Word count", f"{analysis.get('word_count', 0):,}")
        metric_card("Domains detected", str(len(analysis.get("domains", []))))
    with col2:
        metric_card("Keywords found", str(len(analysis.get("keywords", []))))
        metric_card("Algorithms found", str(len(analysis.get("algorithms", []))))

    st.markdown("---")

    st.subheader("Detected Research Domains")
    domains = analysis.get("domains", [])
    if domains:
        st.write(", ".join(domains))
    else:
        st.info("No specific research domains detected from heuristics.")

    st.subheader("Algorithms & Technologies")
    algos = analysis.get("algorithms", [])
    if algos:
        st.write(", ".join(algos))
    else:
        st.info("No common algorithms detected from heuristics.")

    st.subheader("Frequent Keywords")
    keywords = analysis.get("keywords", [])
    if keywords:
        kw_df = pd.DataFrame({
            "Keyword": keywords,
        })
        st.dataframe(kw_df, use_container_width=True, hide_index=True)
    else:
        st.info("No keywords extracted.")

    st.markdown("---")
    st.subheader("Structured Analysis (LLM-guided)")
    st.info(
        "Use the Summarization page for a structured breakdown (objective, "
        "methodology, findings, limitations, future directions). The heuristics "
        "above give a quick keyword/algorithm overview."
    )


def page_comparison() -> None:
    st.markdown('<div class="page-title">Multi-Paper Comparison</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Compare research objectives, methodologies, algorithms, '
        'datasets, results, and limitations across papers.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    if len(st.session_state.documents) < 2:
        st.markdown(
            '<div class="empty-state">'
            '<h3>Need at least two documents</h3>'
            '<p>Upload at least two papers to enable comparison.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    st.subheader("Select papers to compare")
    selected_names = st.multiselect(
        "Papers",
        [d["name"] for d in st.session_state.documents],
        default=[d["name"] for d in st.session_state.documents],
    )

    if not selected_names:
        st.info("Select at least one paper.")
        return

    selected_docs = [d for d in st.session_state.documents if d["name"] in selected_names]

    st.markdown("---")
    st.subheader("Comparison Table")

    # Build comparison rows using heuristics for quick comparison.
    rows = []
    for d in selected_docs:
        analysis = analyze_paper(d["text"])
        rows.append({
            "name": d["name"],
            "objective": "Extracted from full text (see summarization page)",
            "methodology": "Extracted from full text (see summarization page)",
            "algorithms": ", ".join(analysis.get("algorithms", [])) or "Not detected",
            "datasets": "Not auto-detected",
            "results": "See summarization page",
            "limitations": "See summarization page",
            "word_count": f"{analysis.get('word_count', 0):,}",
            "domains": ", ".join(analysis.get("domains", [])) or "Not detected",
        })

    df = pd.DataFrame(rows)
    display_cols = ["name", "word_count", "domains", "algorithms"]
    st.dataframe(
        df[display_cols].rename(columns={
            "name": "Paper",
            "word_count": "Words",
            "domains": "Domains",
            "algorithms": "Algorithms",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Full Comparison Details")
    for row in rows:
        with st.expander(row["name"]):
            st.write(f"**Objective:** {row['objective']}")
            st.write(f"**Methodology:** {row['methodology']}")
            st.write(f"**Algorithms:** {row['algorithms']}")
            st.write(f"**Datasets:** {row['datasets']}")
            st.write(f"**Results:** {row['results']}")
            st.write(f"**Limitations:** {row['limitations']}")

    st.markdown("---")
    st.subheader("Export Comparison")
    comparison_rows = [
        {
            "name": r["name"],
            "objective": r["objective"],
            "methodology": r["methodology"],
            "algorithms": r["algorithms"],
            "datasets": r["datasets"],
            "results": r["results"],
            "limitations": r["limitations"],
        }
        for r in rows
    ]
    exp = export_comparison(comparison_rows)
    col_txt, col_pdf = st.columns(2)
    with col_txt:
        st.download_button(
            "Download TXT", data=exp["txt"],
            file_name="multi_paper_comparison.txt", mime="text/plain",
        )
    with col_pdf:
        st.download_button(
            "Download PDF", data=exp["pdf"],
            file_name="multi_paper_comparison.pdf", mime="application/pdf",
        )


def page_keywords() -> None:
    st.markdown('<div class="page-title">Keyword Extraction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Extract frequently occurring technical terms, concepts, '
        'research domains, and named algorithms across your papers.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    if not st.session_state.documents:
        st.markdown(
            '<div class="empty-state">'
            '<h3>No documents uploaded</h3>'
            '<p>Upload papers first on the <b>Upload PDFs</b> page.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    texts = [d["text"] for d in st.session_state.documents]
    keywords = extract_keywords(texts, top_n=30)

    st.subheader("Top Keywords Across All Papers")
    if keywords:
        kw_df = pd.DataFrame({
            "Keyword": keywords,
            "Rank": list(range(1, len(keywords) + 1)),
        })[["Rank", "Keyword"]]
        st.dataframe(kw_df, use_container_width=True, hide_index=True)

        # Bar chart of keywords (rank as proxy for frequency).
        fig = go.Figure(
            data=[go.Bar(
                x=keywords[::-1],
                y=list(range(len(keywords), 0, -1)),
                orientation="h",
                marker_color="#38bdf8",
            )]
        )
        fig.update_layout(
            title="Keyword Frequency Rank",
            xaxis_title="Keyword",
            yaxis_title="Rank (lower = more frequent)",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#f1f5f9"),
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No keywords extracted.")

    st.markdown("---")
    st.subheader("Per-Paper Keywords")
    for d in st.session_state.documents:
        analysis = analyze_paper(d["text"])
        with st.expander(d["name"]):
            st.write("**Domains:** " + (", ".join(analysis.get("domains", [])) or "None detected"))
            st.write("**Algorithms:** " + (", ".join(analysis.get("algorithms", [])) or "None detected"))
            st.write("**Top keywords:** " + (", ".join(analysis.get("keywords", [])[:10]) or "None"))


def page_export() -> None:
    st.markdown('<div class="page-title">Export</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Export summaries, comparisons, findings, and chat '
        'conversations as PDF or TXT.</div>',
        unsafe_allow_html=True,
    )

    ensure_components()

    st.subheader("Export Chat Conversation")
    if st.session_state.chat_history:
        exp = export_chat(st.session_state.chat_history)
        col_txt, col_pdf = st.columns(2)
        with col_txt:
            st.download_button(
                "Download chat as TXT", data=exp["txt"],
                file_name="chat_conversation.txt", mime="text/plain",
            )
        with col_pdf:
            st.download_button(
                "Download chat as PDF", data=exp["pdf"],
                file_name="chat_conversation.pdf", mime="application/pdf",
            )
    else:
        st.info("No chat history to export.")

    st.markdown("---")
    st.subheader("Export Latest Summary")
    # Find any stored summaries.
    summary_keys = [k for k in st.session_state.keys() if k.startswith("summary_")]
    if summary_keys:
        latest_key = summary_keys[-1]
        paper_name = latest_key.replace("summary_", "", 1)
        summary_text = st.session_state[latest_key]
        exp = export_summary(summary_text, paper_name)
        col_txt, col_pdf = st.columns(2)
        with col_txt:
            st.download_button(
                "Download summary as TXT", data=exp["txt"],
                file_name=f"summary_{paper_name}.txt", mime="text/plain",
            )
        with col_pdf:
            st.download_button(
                "Download summary as PDF", data=exp["pdf"],
                file_name=f"summary_{paper_name}.pdf", mime="application/pdf",
            )
    else:
        st.info("No summary generated yet. Visit the Summarization page.")

    st.markdown("---")
    st.subheader("Export Multi-Paper Comparison")
    if len(st.session_state.documents) >= 2:
        st.info("Generate the comparison on the Multi-Paper Comparison page, then download there.")
    else:
        st.info("Need at least two documents for comparison export.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    dark_mode = st.session_state.get("dark_mode", True)
    # Simple theme toggle in sidebar is handled via session state; expose a control.
    with st.sidebar:
        st.markdown("---")
        dark_mode = st.toggle("Dark mode", value=dark_mode, key="dark_mode_toggle")
        st.session_state.dark_mode = dark_mode

    inject_css(dark_mode)

    selection = render_sidebar()

    if selection == "Dashboard":
        page_dashboard()
    elif selection == "Upload PDFs":
        page_upload()
    elif selection == "Summarization":
        page_summarization()
    elif selection == "Research Chat (RAG)":
        page_chat()
    elif selection == "Paper Analysis":
        page_analysis()
    elif selection == "Multi-Paper Comparison":
        page_comparison()
    elif selection == "Keyword Extraction":
        page_keywords()
    elif selection == "Export":
        page_export()


if __name__ == "__main__":
    main()
