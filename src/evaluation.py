from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.rag_service import EnterpriseRAGService
from src.retrieval import RetrievalConfig

METRIC_COLUMNS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)


class EvaluationError(RuntimeError):
    """Raised when the Ragas evaluation pipeline cannot run."""


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    reference: str
    reference_contexts: list[str]
    category: str = "general"
    source_file: str = ""


@dataclass(frozen=True)
class EvaluationResult:
    mode: str
    summary: dict[str, float]
    dataframe: pd.DataFrame
    csv_path: Path
    timestamp: str


@dataclass(frozen=True)
class ComparisonResult:
    vector: EvaluationResult
    hybrid: EvaluationResult
    comparison_table: pd.DataFrame
    csv_path: Path


def load_eval_dataset(path: Path) -> list[EvalItem]:
    if not path.exists():
        raise EvaluationError(f"Evaluation dataset not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationError(f"Could not read evaluation dataset {path}: {error}") from error

    if not isinstance(raw, list) or not raw:
        raise EvaluationError("Evaluation dataset must be a non-empty JSON array.")

    items: list[EvalItem] = []
    for idx, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise EvaluationError(f"Dataset entry {idx} must be a JSON object.")
        question = str(entry.get("question", "")).strip()
        reference = str(entry.get("reference", "")).strip()
        contexts = entry.get("reference_contexts")
        if not question or not reference:
            raise EvaluationError(f"Dataset entry {idx} must include 'question' and 'reference'.")
        if not isinstance(contexts, list) or not all(isinstance(c, str) and c.strip() for c in contexts):
            raise EvaluationError(
                f"Dataset entry {idx} must include a non-empty list of 'reference_contexts'."
            )
        items.append(
            EvalItem(
                id=str(entry.get("id", f"q{idx:02d}")),
                question=question,
                reference=reference,
                reference_contexts=[c.strip() for c in contexts],
                category=str(entry.get("category", "general")),
                source_file=str(entry.get("source_file", "")),
            )
        )
    return items


def load_sample_corpus_files(corpus_dir: Path) -> list[tuple[str, bytes]]:
    if not corpus_dir.exists():
        raise EvaluationError(f"Sample corpus directory not found: {corpus_dir}")
    files: list[tuple[str, bytes]] = []
    for file_path in sorted(corpus_dir.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in {".md", ".txt", ".pdf", ".docx"}:
            files.append((file_path.name, file_path.read_bytes()))
    if not files:
        raise EvaluationError(f"No supported corpus documents found in {corpus_dir}")
    return files


def _resolve_ragas_components() -> tuple[Any, Any, Any, list[Any]]:
    """Import Ragas symbols compatibly across Ragas 0.2.x, 0.3.x, and 0.4.x."""
    try:
        from ragas import evaluate
        from ragas import metrics as ragas_metrics
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as error:
        raise EvaluationError(
            "Ragas is not installed. Install dependencies from requirements.txt to run evaluations."
        ) from error

    def _pick(names: Sequence[str]) -> Any:
        for name in names:
            obj = getattr(ragas_metrics, name, None)
            if obj is not None:
                return obj() if isinstance(obj, type) else obj
        raise EvaluationError(f"Could not find a compatible Ragas metric among: {', '.join(names)}")

    faithfulness = _pick(["Faithfulness", "faithfulness"])
    answer_relevancy = _pick(["AnswerRelevancy", "ResponseRelevancy", "answer_relevancy"])
    context_precision = _pick(
        ["LLMContextPrecisionWithReference", "ContextPrecision", "context_precision"]
    )
    context_recall = _pick(["LLMContextRecall", "ContextRecall", "context_recall"])

    return evaluate, LangchainLLMWrapper, LangchainEmbeddingsWrapper, [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ]


def _normalize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    for col in df.columns:
        lower = col.lower()
        if lower in {"response_relevancy", "answer_relevancy"}:
            rename_map[col] = "answer_relevancy"
        elif lower in {"llm_context_precision_with_reference", "context_precision"}:
            rename_map[col] = "context_precision"
        elif lower in {"llm_context_recall", "context_recall"}:
            rename_map[col] = "context_recall"
        elif lower == "faithfulness":
            rename_map[col] = "faithfulness"
    return df.rename(columns=rename_map)


def _summarize_metrics(df: pd.DataFrame) -> dict[str, float]:
    summary: dict[str, float] = {}
    for metric in METRIC_COLUMNS:
        if metric not in df.columns:
            summary[metric] = float("nan")
            continue
        numeric = pd.to_numeric(df[metric], errors="coerce").dropna()
        summary[metric] = float(numeric.mean()) if not numeric.empty else float("nan")
    return summary


def build_comparison_table(vector_summary: dict[str, float], hybrid_summary: dict[str, float]) -> pd.DataFrame:
    rows = []
    for metric in METRIC_COLUMNS:
        vec_val = vector_summary.get(metric, float("nan"))
        hyb_val = hybrid_summary.get(metric, float("nan"))
        delta = (
            hyb_val - vec_val
            if not (math.isnan(vec_val) or math.isnan(hyb_val))
            else float("nan")
        )
        rows.append(
            {
                "metric": metric,
                "vector": round(vec_val, 4) if not math.isnan(vec_val) else None,
                "hybrid": round(hyb_val, 4) if not math.isnan(hyb_val) else None,
                "delta_hybrid_minus_vector": round(delta, 4) if not math.isnan(delta) else None,
            }
        )
    return pd.DataFrame(rows)


def _build_ragas_dataset(rows: list[dict[str, Any]]) -> Any:
    try:
        from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

        samples = [
            SingleTurnSample(
                user_input=row["user_input"],
                response=row["response"],
                retrieved_contexts=row["retrieved_contexts"],
                reference=row["reference"],
                reference_contexts=row["reference_contexts"],
            )
            for row in rows
        ]
        return EvaluationDataset(samples=samples)
    except ImportError:
        from datasets import Dataset

        return Dataset.from_list(rows)


def run_ragas_evaluation(
    service: EnterpriseRAGService,
    dataset: Sequence[EvalItem],
    retrieval_config: RetrievalConfig,
    *,
    results_dir: Path | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> EvaluationResult:
    """Run real RAG answers + Ragas evaluation for one retrieval configuration and save CSV."""
    if not dataset:
        raise EvaluationError("Evaluation dataset is empty.")
    if not service.has_documents():
        raise EvaluationError("Index documents before running evaluation.")

    evaluate_fn, llm_wrapper_cls, emb_wrapper_cls, metrics = _resolve_ragas_components()

    rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []
    total = len(dataset)
    for idx, item in enumerate(dataset, start=1):
        if progress_callback:
            progress_callback(idx, total, f"[{retrieval_config.mode}] {item.id}: {item.question[:60]}")
        ans = service.answer(
            item.question,
            conversation_history=None,
            retrieval_config=retrieval_config,
            rewrite_follow_up=False,
        )
        rows.append(
            {
                "user_input": item.question,
                "response": ans.text,
                "retrieved_contexts": ans.retrieved_contexts,
                "reference": item.reference,
                "reference_contexts": item.reference_contexts,
            }
        )
        meta_rows.append(
            {
                "id": item.id,
                "category": item.category,
                "source_file": item.source_file,
                "retrieval_mode": retrieval_config.mode,
                "used_fallback": ans.used_fallback,
                "num_retrieved": len(ans.retrieved_contexts),
            }
        )

    ragas_dataset = _build_ragas_dataset(rows)
    evaluator_llm = llm_wrapper_cls(service.llm)
    evaluator_embeddings = emb_wrapper_cls(service.embeddings)

    try:
        raw_result = evaluate_fn(
            dataset=ragas_dataset,
            metrics=metrics,
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            raise_exceptions=False,
        )
        score_df = raw_result.to_pandas()
    except Exception as error:
        raise EvaluationError(f"Ragas evaluation failed: {error}") from error

    score_df = _normalize_metric_columns(score_df)
    meta_df = pd.DataFrame(meta_rows)
    combined_df = pd.concat([meta_df.reset_index(drop=True), score_df.reset_index(drop=True)], axis=1)
    summary = _summarize_metrics(combined_df)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = results_dir or service.settings.eval_results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"ragas_{retrieval_config.mode}_{timestamp}.csv"
    combined_df.to_csv(csv_path, index=False)

    return EvaluationResult(
        mode=retrieval_config.mode,
        summary=summary,
        dataframe=combined_df,
        csv_path=csv_path,
        timestamp=timestamp,
    )


def compare_retrieval_modes(
    service: EnterpriseRAGService,
    dataset: Sequence[EvalItem],
    vector_config: RetrievalConfig,
    hybrid_config: RetrievalConfig,
    *,
    results_dir: Path | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> ComparisonResult:
    """Evaluate both vector-only and hybrid retrieval on the exact same dataset."""
    total_steps = len(dataset) * 2

    def _vec_cb(current: int, _total: int, label: str) -> None:
        if progress_callback:
            progress_callback(current, total_steps, label)

    def _hyb_cb(current: int, _total: int, label: str) -> None:
        if progress_callback:
            progress_callback(len(dataset) + current, total_steps, label)

    vector_result = run_ragas_evaluation(
        service,
        dataset,
        vector_config,
        results_dir=results_dir,
        progress_callback=_vec_cb if progress_callback else None,
    )
    hybrid_result = run_ragas_evaluation(
        service,
        dataset,
        hybrid_config,
        results_dir=results_dir,
        progress_callback=_hyb_cb if progress_callback else None,
    )
    comparison_df = build_comparison_table(vector_result.summary, hybrid_result.summary)

    out_dir = results_dir or service.settings.eval_results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_path = out_dir / f"ragas_comparison_{hybrid_result.timestamp}.csv"
    comparison_df.to_csv(comp_path, index=False)

    return ComparisonResult(
        vector=vector_result,
        hybrid=hybrid_result,
        comparison_table=comparison_df,
        csv_path=comp_path,
    )


def list_saved_evaluations(results_dir: Path) -> list[Path]:
    if not results_dir.exists():
        return []
    return sorted(results_dir.glob("ragas_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
