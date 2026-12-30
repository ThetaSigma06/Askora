from __future__ import annotations

import hashlib
import logging
import os
import secrets
from html import escape
from pathlib import Path

from dotenv import load_dotenv

# Load .env next to app.py BEFORE importing src.* so overrides work from any cwd.
load_dotenv(Path(__file__).resolve().parent / ".env")

import pandas as pd
import streamlit as st

from src.config import get_gemini_api_key, get_settings
from src.document_processing import SUPPORTED_EXTENSIONS
from src.evaluation import (
    METRIC_COLUMNS,
    EvaluationError,
    compare_retrieval_modes,
    list_saved_evaluations,
    load_eval_dataset,
    load_sample_corpus_files,
    run_ragas_evaluation,
)
from src.rag_service import EnterpriseRAGService, RAGServiceError
from src.retrieval import RetrievalConfig

LOGGER = logging.getLogger(__name__)

st.set_page_config(
    page_title="Askora",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_custom_styles() -> None:
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            :root {
                --bg: #FAFAF9;
                --surface: #FFFFFF;
                --surface-muted: #F5F5F4;
                --ink: #1C1917;
                --ink-secondary: #57534E;
                --ink-tertiary: #78716C;
                --border: #E7E5E4;
                --border-strong: #D6D3D1;
                --accent: #0F766E;
                --accent-soft: #F0FDFA;
                --amber: #B45309;
            }
            html, body, [class*="css"] {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }
            [data-testid="stAppViewContainer"] {
                background: var(--bg);
            }
            [data-testid="stHeader"] {
                background: var(--bg);
                border-bottom: 1px solid transparent;
            }
            .block-container {
                max-width: 960px;
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
            }

            /* Unified light stone sidebar */
            [data-testid="stSidebar"] {
                background: var(--surface-muted);
                border-right: 1px solid var(--border);
            }
            [data-testid="stSidebar"] .stTextInput input,
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
                background: var(--surface);
                border: 1px solid var(--border-strong);
                border-radius: 0.45rem;
            }
            [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
                border-color: var(--ink);
            }
            .sidebar-brand {
                display: flex;
                align-items: center;
                gap: 0.65rem;
                margin: 0.1rem 0 0.85rem;
                padding-bottom: 0.85rem;
                border-bottom: 1px solid var(--border);
            }
            .brand-mark {
                display: grid;
                place-items: center;
                width: 1.95rem;
                height: 1.95rem;
                border-radius: 0.4rem;
                background: var(--ink);
                color: #FAFAF9;
                font-size: 0.95rem;
                font-weight: 700;
                letter-spacing: -0.02em;
            }
            .brand-name {
                color: var(--ink);
                font-size: 0.98rem;
                font-weight: 650;
                letter-spacing: -0.02em;
                line-height: 1.15;
            }
            .brand-subtitle {
                color: var(--ink-tertiary);
                font-size: 0.74rem;
                margin-top: 0.08rem;
            }
            .ws-line {
                margin: 0.5rem 0 0.65rem;
                color: var(--ink-tertiary);
                font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
                font-size: 0.74rem;
            }
            .source-item {
                margin: 0.25rem 0;
                padding: 0.42rem 0.6rem;
                overflow: hidden;
                border: 1px solid var(--border);
                border-radius: 0.4rem;
                background: var(--surface);
                color: var(--ink);
                font-size: 0.79rem;
                text-overflow: ellipsis;
                white-space: nowrap;
            }

            /* Quiet editorial top header */
            .page-header {
                margin: 0.45rem 0 1rem;
                padding-bottom: 0.95rem;
                border-bottom: 1px solid var(--border);
            }
            .page-title {
                margin: 0;
                color: var(--ink);
                font-size: 1.55rem;
                font-weight: 650;
                letter-spacing: -0.03em;
                line-height: 1.25;
            }
            .page-subtitle {
                margin: 0.25rem 0 0;
                color: var(--ink-secondary);
                font-size: 0.9rem;
                line-height: 1.5;
            }

            /* Flat inline status bar */
            .status-strip {
                display: flex;
                flex-wrap: wrap;
                gap: 0.4rem 1.35rem;
                align-items: center;
                margin: 0 0 1.25rem;
                padding: 0.6rem 0.85rem;
                border: 1px solid var(--border);
                border-radius: 0.5rem;
                background: var(--surface);
                color: var(--ink-secondary);
                font-size: 0.8rem;
            }
            .status-item strong {
                color: var(--ink);
                font-weight: 600;
            }
            .status-dot {
                display: inline-block;
                width: 0.42rem;
                height: 0.42rem;
                margin-right: 0.4rem;
                border-radius: 50%;
                background: var(--accent);
                vertical-align: middle;
            }
            .status-dot.pending {
                background: var(--amber);
            }

            /* Section headings & empty state */
            .section-heading {
                margin: 0.6rem 0 0.15rem;
                color: var(--ink);
                font-size: 1.15rem;
                font-weight: 650;
                letter-spacing: -0.02em;
            }
            .section-copy {
                margin: 0 0 1rem;
                color: var(--ink-secondary);
                font-size: 0.88rem;
                line-height: 1.55;
            }
            .empty-panel {
                margin: 0.5rem 0 1rem;
                padding: 1.35rem 1.4rem;
                border: 1px solid var(--border);
                border-radius: 0.5rem;
                background: var(--surface);
                color: var(--ink-secondary);
                font-size: 0.88rem;
                line-height: 1.6;
            }
            .empty-panel strong {
                color: var(--ink);
                font-weight: 600;
            }
            .empty-examples {
                margin-top: 0.7rem;
                padding-top: 0.7rem;
                border-top: 1px solid var(--border);
                color: var(--ink-tertiary);
                font-size: 0.82rem;
            }

            /* Minimal citation cards */
            .citation-card {
                margin: 0.4rem 0;
                padding: 0.65rem 0.85rem;
                border: 1px solid var(--border);
                border-left: 3px solid var(--border-strong);
                border-radius: 0.35rem;
                background: var(--bg);
            }
            .citation-card.cited {
                border-left-color: var(--accent);
                background: var(--accent-soft);
            }
            .citation-title {
                font-size: 0.83rem;
                font-weight: 600;
                color: var(--ink);
            }
            .citation-meta {
                font-size: 0.73rem;
                color: var(--ink-tertiary);
                margin-top: 0.14rem;
            }
            .citation-excerpt {
                font-size: 0.81rem;
                color: var(--ink-secondary);
                margin-top: 0.35rem;
                line-height: 1.55;
            }

            /* Clean flat chat messages & input */
            [data-testid="stChatMessage"] {
                margin: 0.45rem 0;
                padding: 0.9rem 1.05rem;
                border: 1px solid var(--border);
                border-radius: 0.5rem;
                background: var(--surface);
            }
            [data-testid="stChatMessage"][data-testid*="user"],
            [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
                background: var(--surface-muted);
            }
            [data-testid="stChatMessage"] p,
            [data-testid="stChatMessage"] li {
                color: var(--ink);
                font-size: 0.92rem;
                line-height: 1.65;
            }
            [data-testid="stChatInput"] {
                border: 1px solid var(--border-strong);
                border-radius: 0.5rem;
                background: var(--surface);
            }
            [data-testid="stChatInput"]:focus-within {
                border-color: var(--ink);
            }

            /* Subtle view switcher tabs */
            [data-testid="stRadio"] > div[role="radiogroup"] {
                gap: 0.35rem;
                margin-bottom: 0.2rem;
            }
            [data-testid="stRadio"] label {
                padding: 0.25rem 0.65rem;
                border-radius: 0.4rem;
                border: 1px solid transparent;
                font-size: 0.85rem;
                font-weight: 500;
            }

            /* Restraint on buttons */
            .stButton > button {
                min-height: 2.3rem;
                border-radius: 0.4rem;
                font-size: 0.83rem;
                font-weight: 550;
                box-shadow: none;
            }
            .stButton > button[kind="primary"] {
                border: 1px solid var(--ink);
                background: var(--ink);
                color: #FAFAF9;
            }
            .stButton > button[kind="primary"]:hover {
                border-color: #292524;
                background: #292524;
            }
            .stButton > button:not([kind="primary"]) {
                border: 1px solid var(--border-strong);
                background: var(--surface);
                color: var(--ink);
            }
            .stButton > button:not([kind="primary"]):hover {
                border-color: var(--ink-secondary);
                background: var(--surface-muted);
            }

            @media (max-width: 800px) {
                .block-container { padding-top: 1.1rem; }
                .page-title { font-size: 1.35rem; }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_config_value(key: str, default: str = "") -> str:
    env_val = os.getenv(key)
    if env_val and env_val.strip():
        return env_val.strip()
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None and str(secret_val).strip():
            return str(secret_val).strip()
    except (FileNotFoundError, KeyError, RuntimeError):
        LOGGER.debug("Streamlit secrets unavailable while reading %s", key)
    return default


def configured_api_key() -> str:
    env_key = get_gemini_api_key()
    if env_key:
        return env_key
    return get_config_value("GEMINI_API_KEY") or get_config_value("GOOGLE_API_KEY")


def _apply_secret_model_overrides() -> None:
    """Ensure CHAT_MODEL / EMBEDDING_MODEL from Streamlit secrets flow into Settings."""
    for key in ("CHAT_MODEL", "EMBEDDING_MODEL"):
        if not os.getenv(key):
            secret_val = get_config_value(key)
            if secret_val:
                os.environ[key] = secret_val


def get_session_service(api_key: str, workspace_id: str) -> EnterpriseRAGService:
    """Keep the RAG service scoped to st.session_state so old workspaces are released."""
    _apply_secret_model_overrides()
    cfg = get_settings()
    key_fingerprint = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]
    signature = (key_fingerprint, workspace_id, cfg.chat_model, cfg.embedding_model)
    if (
        st.session_state.get("rag_service_sig") != signature
        or st.session_state.get("rag_service") is None
    ):
        st.session_state.rag_service = EnterpriseRAGService(
            api_key=api_key,
            workspace_id=workspace_id,
            settings_override=cfg,
        )
        st.session_state.rag_service_sig = signature
    return st.session_state.rag_service


def render_citations(citations: list[dict], retrieval_mode: str = "", search_query: str = "") -> None:
    if not citations:
        return
    cited_count = sum(1 for c in citations if c.get("cited"))
    title = (
        f"Sources ({cited_count} cited · {len(citations)} retrieved)"
        if cited_count
        else f"Retrieved sources ({len(citations)})"
    )
    with st.expander(title, expanded=False):
        if retrieval_mode or search_query:
            parts = []
            if retrieval_mode:
                parts.append(f"Mode: `{retrieval_mode}`")
            if search_query:
                parts.append(f"Search query: `{search_query}`")
            st.caption(" · ".join(parts))

        for citation in citations:
            is_cited = bool(citation.get("cited"))
            badge = "CITED" if is_cited else "RETRIEVED"
            css_class = "citation-card cited" if is_cited else "citation-card"
            rank_bits = []
            if citation.get("vector_rank"):
                rank_bits.append(f"Vector #{citation['vector_rank']}")
            if citation.get("bm25_rank"):
                rank_bits.append(f"BM25 #{citation['bm25_rank']}")
            rank_text = f" · {' / '.join(rank_bits)}" if rank_bits else ""
            idx_prefix = f"[{citation['index']}] " if citation.get("index") else ""
            st.markdown(
                f"""
                <div class="{css_class}">
                    <div class="citation-title">{escape(idx_prefix + str(citation['label']))}</div>
                    <div class="citation-meta">{badge} · relevance {float(citation['relevance']):.0%}{escape(rank_text)}</div>
                    <div class="citation-excerpt">{escape(str(citation['excerpt']))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def report_ingestion(report) -> None:
    if report.added_files:
        files = ", ".join(report.added_files)
        st.success(f"Indexed {len(report.added_files)} file(s) into {report.chunks_added} chunks: {files}")
    if getattr(report, "replaced_files", None):
        st.info(f"Updated existing document version(s): {', '.join(report.replaced_files)}")
    if report.skipped_files:
        st.info(f"Already indexed and skipped: {', '.join(report.skipped_files)}")
    if report.failed_files:
        st.warning("Some files were not indexed:\n\n" + "\n".join(f"- {item}" for item in report.failed_files))


def render_evaluation_tab(
    api_key: str,
    active_service: EnterpriseRAGService | None,
    vector_cfg: RetrievalConfig,
    hybrid_cfg: RetrievalConfig,
) -> None:
    cfg = get_settings()
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Evaluation</h1>
            <p class="page-subtitle">Benchmark vector vs. hybrid retrieval with live Ragas metrics. Every run saves to CSV.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        dataset = load_eval_dataset(cfg.eval_dataset_path)
    except EvaluationError as error:
        st.error(str(error))
        return

    info_col1, info_col2, info_col3 = st.columns(3)
    with info_col1:
        st.metric("Evaluation questions", len(dataset))
    with info_col2:
        st.metric("Dataset file", cfg.eval_dataset_path.name)
    with info_col3:
        saved = list_saved_evaluations(cfg.eval_results_dir)
        st.metric("Saved CSV runs", len(saved))

    with st.expander("Preview evaluation dataset", expanded=False):
        preview_df = pd.DataFrame(
            [
                {
                    "id": item.id,
                    "category": item.category,
                    "source_file": item.source_file,
                    "question": item.question,
                    "reference": item.reference,
                }
                for item in dataset
            ]
        )
        st.dataframe(preview_df, use_container_width=True, hide_index=True)

    target_choice = st.radio(
        "Knowledge base to evaluate",
        options=["Sample enterprise corpus (isolated eval workspace)", "Current workspace"],
        horizontal=True,
    )
    sample_count = st.slider(
        "Number of dataset questions to run",
        min_value=1,
        max_value=len(dataset),
        value=len(dataset),
        help="Use a smaller number for a quick smoke check, or all 30 for a full benchmark.",
    )
    selected_items = dataset[:sample_count]

    btn_col1, btn_col2, btn_col3 = st.columns(3)
    run_vector = btn_col1.button("Run Vector Only", use_container_width=True, disabled=not api_key)
    run_hybrid = btn_col2.button("Run Hybrid Only", use_container_width=True, disabled=not api_key)
    run_compare = btn_col3.button(
        "Compare Vector vs Hybrid",
        type="primary",
        use_container_width=True,
        disabled=not api_key,
    )

    if not api_key:
        st.info("Add a `GEMINI_API_KEY` in the sidebar or `.env` to execute live Ragas evaluations.")

    if (run_vector or run_hybrid or run_compare) and api_key:
        try:
            if target_choice.startswith("Sample enterprise corpus"):
                eval_workspace = "eval_sample_corpus"
                eval_service = EnterpriseRAGService(
                    api_key=api_key,
                    workspace_id=eval_workspace,
                    settings_override=cfg,
                )
                corpus_files = load_sample_corpus_files(cfg.eval_sample_corpus_dir)
                with st.spinner("Ensuring sample enterprise policy corpus is indexed..."):
                    eval_service.ingest_bytes(corpus_files, replace_existing=False)
            else:
                if active_service is None or not active_service.has_documents():
                    st.error("Index documents in your current workspace first.")
                    return
                eval_service = active_service

            progress_bar = st.progress(0.0, text="Starting Ragas evaluation...")
            status_text = st.empty()

            def on_progress(current: int, total: int, message: str) -> None:
                progress_bar.progress(min(1.0, current / max(1, total)), text=f"{current}/{total}: {message}")
                status_text.caption(f"Running {message}")

            if run_compare:
                comp = compare_retrieval_modes(
                    eval_service,
                    selected_items,
                    vector_cfg,
                    hybrid_cfg,
                    results_dir=cfg.eval_results_dir,
                    progress_callback=on_progress,
                )
                st.session_state.latest_eval_comparison = comp
                st.session_state.latest_eval_single = None
                progress_bar.progress(1.0, text="Comparison complete.")
                st.success(f"Saved comparison CSV to `{comp.csv_path}`")
            else:
                target_cfg = vector_cfg if run_vector else hybrid_cfg
                result = run_ragas_evaluation(
                    eval_service,
                    selected_items,
                    target_cfg,
                    results_dir=cfg.eval_results_dir,
                    progress_callback=on_progress,
                )
                st.session_state.latest_eval_single = result
                st.session_state.latest_eval_comparison = None
                progress_bar.progress(1.0, text="Evaluation complete.")
                st.success(f"Saved {result.mode} evaluation CSV to `{result.csv_path}`")
        except (EvaluationError, RAGServiceError) as error:
            st.error(str(error))
        except Exception as error:
            LOGGER.exception("Evaluation run failed")
            st.error(f"Evaluation failed: {type(error).__name__}: {error}")

    comp = st.session_state.get("latest_eval_comparison")
    single = st.session_state.get("latest_eval_single")

    if comp is not None:
        st.subheader("Vector vs Hybrid comparison")
        chart_df = comp.comparison_table.set_index("metric")[["vector", "hybrid"]]
        st.bar_chart(chart_df)
        st.dataframe(comp.comparison_table, use_container_width=True, hide_index=True)
        st.download_button(
            "Download comparison CSV",
            data=comp.csv_path.read_bytes(),
            file_name=comp.csv_path.name,
            mime="text/csv",
        )
        with st.expander("Per-question results (Vector vs Hybrid)", expanded=False):
            tab_v, tab_h = st.tabs(["Vector", "Hybrid"])
            with tab_v:
                st.dataframe(comp.vector.dataframe, use_container_width=True, hide_index=True)
            with tab_h:
                st.dataframe(comp.hybrid.dataframe, use_container_width=True, hide_index=True)
    elif single is not None:
        st.subheader(f"Latest run ({single.mode})")
        cols = st.columns(len(METRIC_COLUMNS))
        for col, metric in zip(cols, METRIC_COLUMNS):
            val = single.summary.get(metric)
            display = f"{val:.3f}" if val is not None and pd.notna(val) else "N/A"
            col.metric(metric.replace("_", " ").title(), display)
        st.dataframe(single.dataframe, use_container_width=True, hide_index=True)
        st.download_button(
            "Download results CSV",
            data=single.csv_path.read_bytes(),
            file_name=single.csv_path.name,
            mime="text/csv",
        )

    st.divider()
    st.subheader("Saved evaluation CSV runs")
    saved_files = list_saved_evaluations(cfg.eval_results_dir)
    if not saved_files:
        st.caption("No saved evaluation runs yet. Run an evaluation above to generate CSV results.")
    else:
        chosen = st.selectbox(
            "Inspect a saved run",
            options=saved_files,
            format_func=lambda p: p.name,
        )
        if chosen and Path(chosen).exists():
            saved_df = pd.read_csv(chosen)
            st.dataframe(saved_df, use_container_width=True, hide_index=True)
            st.download_button(
                f"Download {chosen.name}",
                data=chosen.read_bytes(),
                file_name=chosen.name,
                mime="text/csv",
                key=f"dl_{chosen.name}",
            )


# --- Session initialization ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "workspace_id" not in st.session_state:
    st.session_state.workspace_id = f"ws_{secrets.token_hex(6)}"

apply_custom_styles()
runtime_settings = get_settings()
service: EnterpriseRAGService | None = None
sources: list[str] = []

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">A</div>
            <div>
                <div class="brand-name">Askora</div>
                <div class="brand-subtitle">Internal document search</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    default_key = configured_api_key()
    if default_key:
        st.caption("✓ Gemini API key loaded from environment (`.env`).")
        with st.expander("Override API key (optional)", expanded=False):
            entered_key = st.text_input(
                "Session Gemini API key",
                value="",
                type="password",
                placeholder="Leave blank to use .env key",
                help="Kept only in the active Streamlit session.",
            )
    else:
        entered_key = st.text_input(
            "Gemini API key",
            value="",
            type="password",
            placeholder="Paste your GEMINI_API_KEY",
            help="Kept only in the active Streamlit session.",
        )
    api_key = entered_key.strip() or default_key

    st.markdown(
        f'<div class="ws-line">workspace: {escape(st.session_state.workspace_id)}</div>',
        unsafe_allow_html=True,
    )
    ws_col1, ws_col2 = st.columns(2)
    if ws_col1.button("New workspace", use_container_width=True):
        st.session_state.workspace_id = f"ws_{secrets.token_hex(6)}"
        st.session_state.messages = []
        st.session_state.pop("rag_service", None)
        st.session_state.pop("rag_service_sig", None)
        st.rerun()
    if ws_col2.button("Clear chat", use_container_width=True, disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    with st.expander("Retrieval settings", expanded=False):
        mode_label = st.radio(
            "Retrieval method",
            options=["Hybrid (Vector + BM25 + RRF)", "Vector Similarity"],
            index=0 if runtime_settings.retrieval_mode == "hybrid" else 1,
        )
        retrieval_mode = "hybrid" if mode_label.startswith("Hybrid") else "vector"
        top_k = st.slider("Top K chunks", min_value=1, max_value=15, value=runtime_settings.retrieval_count)
        candidate_pool = st.slider(
            "Candidate pool (per retriever)",
            min_value=top_k,
            max_value=30,
            value=max(top_k, runtime_settings.candidate_pool_size),
        )
        rrf_k = st.number_input("RRF constant (k)", min_value=1, max_value=200, value=runtime_settings.rrf_k)
        vector_weight = st.slider("Vector weight", min_value=0.0, max_value=2.0, value=runtime_settings.vector_weight, step=0.1)
        bm25_weight = st.slider("BM25 weight", min_value=0.0, max_value=2.0, value=runtime_settings.bm25_weight, step=0.1)
        min_relevance = st.slider(
            "Min cosine relevance",
            min_value=0.0,
            max_value=0.9,
            value=runtime_settings.min_relevance_score,
            step=0.05,
        )
        rewrite_follow_up = st.checkbox("Rewrite follow-up questions", value=True)

    active_retrieval_cfg = RetrievalConfig(
        mode=retrieval_mode,  # type: ignore[arg-type]
        top_k=top_k,
        candidate_pool_size=candidate_pool,
        rrf_k=int(rrf_k),
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        min_relevance_score=min_relevance,
    )
    vector_eval_cfg = RetrievalConfig(
        mode="vector",
        top_k=top_k,
        candidate_pool_size=candidate_pool,
        rrf_k=int(rrf_k),
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        min_relevance_score=min_relevance,
    )
    hybrid_eval_cfg = RetrievalConfig(
        mode="hybrid",
        top_k=top_k,
        candidate_pool_size=candidate_pool,
        rrf_k=int(rrf_k),
        vector_weight=vector_weight,
        bm25_weight=bm25_weight,
        min_relevance_score=min_relevance,
    )

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=[extension.removeprefix(".") for extension in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        help="Supports PDF, DOCX, TXT, and Markdown files up to 25 MB each.",
    )
    replace_existing = st.checkbox("Replace document if filename matches", value=True)

    if st.button(
        "Index documents",
        type="primary",
        use_container_width=True,
        disabled=not api_key or not uploaded_files,
    ):
        try:
            with st.spinner("Reading files, chunking text, and creating Gemini embeddings..."):
                report = get_session_service(api_key, st.session_state.workspace_id).ingest_files(
                    uploaded_files,
                    replace_existing=replace_existing,
                )
            report_ingestion(report)
        except RAGServiceError as error:
            st.error(str(error))
        except Exception as error:
            LOGGER.exception("Document indexing failed")
            st.error("Indexing failed. Expand the technical details below for the exact cause.")
            with st.expander("Technical details"):
                st.code(f"{type(error).__name__}: {error}")

    if not api_key:
        st.info("Add `GEMINI_API_KEY` to `.env`, Streamlit secrets, or the field above to begin.")
        service = None
    else:
        try:
            service = get_session_service(api_key, st.session_state.workspace_id)
        except RAGServiceError as error:
            st.error(str(error))
            service = None

    if service:
        try:
            sources = service.source_names()
        except (RAGServiceError, OSError, RuntimeError) as error:
            LOGGER.warning("Could not load indexed source list: %s", error)
            sources = []
        st.divider()
        st.subheader(f"Indexed sources ({len(sources)})")
        if sources:
            for source in sources:
                s_col1, s_col2 = st.columns([5, 1])
                s_col1.markdown(
                    f'<div class="source-item" title="{escape(source)}">{escape(source)}</div>',
                    unsafe_allow_html=True,
                )
                if s_col2.button("✕", key=f"del_{source}", help=f"Remove {source}"):
                    service.delete_document(source)
                    st.rerun()
        else:
            st.caption("No documents indexed yet.")

        confirm_clear = st.checkbox("I understand this deletes all indexed content.")
        if st.button("Clear knowledge base", use_container_width=True, disabled=not confirm_clear):
            try:
                service.clear_knowledge_base()
                st.session_state.messages = []
                st.success("Knowledge base cleared.")
                st.rerun()
            except (RAGServiceError, OSError, RuntimeError):
                LOGGER.exception("Failed to clear knowledge base")
                st.error("Could not clear the knowledge base. Try again.")

has_documents = bool(sources)
status = "Ready to answer" if has_documents else "Waiting for documents"
status_class = "" if has_documents else " pending"
mode_badge = "Hybrid RRF" if retrieval_mode == "hybrid" else "Vector"

active_view = st.radio(
    "Workspace view",
    options=["Ask Assistant", "Evaluation Dashboard"],
    horizontal=True,
    label_visibility="collapsed",
    key="askora_active_view",
)

if active_view == "Ask Assistant":
    source_label = "1 document" if len(sources) == 1 else f"{len(sources)} documents"
    st.markdown(
        """
        <div class="page-header">
            <h1 class="page-title">Askora</h1>
            <p class="page-subtitle">Ask questions across your uploaded documents and verify answers against exact excerpts.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="status-strip">
            <span class="status-item"><span class="status-dot{status_class}"></span><strong>{escape(status)}</strong></span>
            <span class="status-item">Sources: <strong>{escape(source_label)}</strong></span>
            <span class="status-item">Retrieval: <strong>{escape(mode_badge)} (top {top_k})</strong></span>
            <span class="status-item">Model: <strong>{escape(runtime_settings.chat_model)}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not has_documents:
        st.markdown(
            """
            <div class="empty-panel">
                <strong>No documents indexed yet.</strong><br>
                Upload PDF, DOCX, TXT, or Markdown files in the sidebar and click <strong>Index documents</strong> to start asking questions.
                <div class="empty-examples">
                    Examples: What is policy HR-204? &middot; Summarize expense approval tiers. &middot; Who owns SEV-1 escalation?
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    chat_container = st.container()
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    render_citations(
                        message.get("citations", []),
                        retrieval_mode=message.get("retrieval_mode", ""),
                        search_query=message.get("search_query", ""),
                    )

    # Root-level chat_input stays pinned to the bottom across unlimited turns.
    question = st.chat_input(
        "Ask a question about your indexed documents",
        disabled=not has_documents,
        key="askora_chat_input",
    )

    if question and service:
        history = list(st.session_state.messages)
        succeeded = False
        with chat_container:
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Retrieving relevant company knowledge..."):
                        prepared = service.prepare_query(
                            question,
                            conversation_history=history,
                            retrieval_config=active_retrieval_cfg,
                            rewrite_follow_up=rewrite_follow_up,
                        )
                    if prepared.retrieved:
                        raw_text = st.write_stream(service.stream_answer_tokens(prepared))
                        answer_text = "" if raw_text is None else str(raw_text)
                    else:
                        answer_text = service.finalize_answer(prepared, "").text
                        st.markdown(answer_text)

                    final_answer = service.finalize_answer(prepared, answer_text)
                    citation_data = [
                        {
                            "index": citation.index,
                            "label": citation.label,
                            "source": citation.source,
                            "excerpt": citation.excerpt,
                            "relevance": citation.relevance,
                            "cited": citation.cited,
                            "page": citation.page,
                            "section": citation.section,
                            "method": citation.method,
                            "vector_rank": citation.vector_rank,
                            "bm25_rank": citation.bm25_rank,
                        }
                        for citation in final_answer.citations
                    ]
                    render_citations(
                        citation_data,
                        retrieval_mode=final_answer.retrieval_mode,
                        search_query=final_answer.search_query if final_answer.search_query != question.strip() else "",
                    )
                    # Append both turns only after generation succeeds so errors leave no orphan messages.
                    st.session_state.messages.append({"role": "user", "content": question})
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": final_answer.text,
                            "citations": citation_data,
                            "retrieval_mode": final_answer.retrieval_mode,
                            "search_query": final_answer.search_query if final_answer.search_query != question.strip() else "",
                        }
                    )
                    succeeded = True
                except RAGServiceError as error:
                    st.error(str(error))

        if succeeded:
            st.rerun()

else:
    render_evaluation_tab(
        api_key=api_key,
        active_service=service,
        vector_cfg=vector_eval_cfg,
        hybrid_cfg=hybrid_eval_cfg,
    )
