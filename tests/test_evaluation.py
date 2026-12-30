from pathlib import Path

from src.evaluation import (
    build_comparison_table,
    load_eval_dataset,
    load_sample_corpus_files,
)

ROOT = Path(__file__).resolve().parent.parent


def test_eval_dataset_has_30_valid_questions_and_contexts():
    items = load_eval_dataset(ROOT / "eval" / "eval_dataset.json")
    assert len(items) == 30
    assert len({item.id for item in items}) == 30
    for item in items:
        assert item.question
        assert item.reference
        assert item.reference_contexts


def test_sample_corpus_covers_every_dataset_source_file():
    corpus = {name: content.decode("utf-8") for name, content in load_sample_corpus_files(ROOT / "eval" / "sample_corpus")}
    items = load_eval_dataset(ROOT / "eval" / "eval_dataset.json")

    assert corpus
    for item in items:
        assert item.source_file in corpus
        for snippet in item.reference_contexts:
            assert snippet in corpus[item.source_file], f"Snippet missing for {item.id}: {snippet}"


def test_comparison_table_computes_hybrid_minus_vector_delta():
    table = build_comparison_table(
        {"faithfulness": 0.80, "answer_relevancy": 0.75, "context_precision": 0.70, "context_recall": 0.65},
        {"faithfulness": 0.85, "answer_relevancy": 0.78, "context_precision": 0.82, "context_recall": 0.79},
    )
    assert list(table["metric"]) == [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ]
    assert table.loc[table["metric"] == "context_precision", "delta_hybrid_minus_vector"].iloc[0] == 0.12
