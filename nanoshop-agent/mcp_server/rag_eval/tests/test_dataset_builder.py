"""Tests for dataset_builder.py."""
from __future__ import annotations

import json
import pytest
from pathlib import Path

from mcp_server.rag_eval.dataset_builder import load_from_jsonl, make_dataset, save
from mcp_server.rag_eval.schemas import EvalDataset, EvalQuery


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_jsonl(path: Path, lines: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for d in lines:
            fh.write(json.dumps(d) + "\n")


# ---------------------------------------------------------------------------
# load_from_jsonl
# ---------------------------------------------------------------------------

def test_load_basic(tmp_path: Path) -> None:
    p = tmp_path / "queries.jsonl"
    _write_jsonl(p, [
        {"query": "ASOS discount UK", "expected_doc_type": "offer"},
        {"query": "Nike brand info", "expected_doc_type": "brand"},
    ])
    dataset = load_from_jsonl(p)
    assert len(dataset) == 2
    assert dataset.queries[0].query == "ASOS discount UK"
    assert dataset.queries[0].expected_doc_type == "offer"
    assert dataset.queries[1].expected_doc_type == "brand"


def test_load_preserves_query_id(tmp_path: Path) -> None:
    p = tmp_path / "queries.jsonl"
    _write_jsonl(p, [{"query_id": "custom-1", "query": "q", "expected_doc_type": "offer"}])
    dataset = load_from_jsonl(p)
    assert dataset.queries[0].query_id == "custom-1"


def test_load_autogenerates_query_id(tmp_path: Path) -> None:
    p = tmp_path / "queries.jsonl"
    _write_jsonl(p, [{"query": "q", "expected_doc_type": "offer"}])
    dataset = load_from_jsonl(p)
    assert dataset.queries[0].query_id == "q0001"


def test_load_preserves_note_and_relevant_doc_ids(tmp_path: Path) -> None:
    p = tmp_path / "queries.jsonl"
    _write_jsonl(p, [{
        "query": "q", "expected_doc_type": "offer",
        "note": "test note", "relevant_doc_ids": ["doc-1", "doc-2"],
    }])
    dataset = load_from_jsonl(p)
    q = dataset.queries[0]
    assert q.note == "test note"
    assert q.relevant_doc_ids == ["doc-1", "doc-2"]


def test_load_skips_blank_lines(tmp_path: Path) -> None:
    p = tmp_path / "queries.jsonl"
    p.write_text(
        '{"query": "q1", "expected_doc_type": "offer"}\n\n'
        '{"query": "q2", "expected_doc_type": "brand"}\n',
        encoding="utf-8",
    )
    dataset = load_from_jsonl(p)
    assert len(dataset) == 2


def test_load_uses_stem_as_name(tmp_path: Path) -> None:
    p = tmp_path / "my_dataset.jsonl"
    _write_jsonl(p, [{"query": "q", "expected_doc_type": "offer"}])
    dataset = load_from_jsonl(p)
    assert dataset.name == "my_dataset"


def test_load_custom_name(tmp_path: Path) -> None:
    p = tmp_path / "queries.jsonl"
    _write_jsonl(p, [{"query": "q", "expected_doc_type": "offer"}])
    dataset = load_from_jsonl(p, name="custom_name")
    assert dataset.name == "custom_name"


def test_load_missing_required_field_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    _write_jsonl(p, [{"query": "q"}])  # missing expected_doc_type
    with pytest.raises(ValueError, match="expected_doc_type"):
        load_from_jsonl(p)


def test_load_invalid_json_raises(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        load_from_jsonl(p)


# ---------------------------------------------------------------------------
# make_dataset
# ---------------------------------------------------------------------------

def test_make_dataset_basic() -> None:
    dataset = make_dataset([
        {"query": "q1", "expected_doc_type": "offer"},
        {"query": "q2", "expected_doc_type": "brand"},
    ], name="test")
    assert dataset.name == "test"
    assert len(dataset) == 2
    assert dataset.queries[0].query_id == "q0001"
    assert dataset.queries[1].query_id == "q0002"


def test_make_dataset_preserves_query_id() -> None:
    dataset = make_dataset([{"query_id": "x", "query": "q", "expected_doc_type": "offer"}])
    assert dataset.queries[0].query_id == "x"


def test_make_dataset_auto_name() -> None:
    dataset = make_dataset([{"query": "q", "expected_doc_type": "offer"}])
    assert dataset.name.startswith("dataset_")


# ---------------------------------------------------------------------------
# save / round-trip
# ---------------------------------------------------------------------------

def test_save_and_reload(tmp_path: Path) -> None:
    dataset = make_dataset([
        {"query": "ASOS discount", "expected_doc_type": "offer", "note": "n1"},
        {"query": "Nike brand", "expected_doc_type": "brand"},
    ], name="roundtrip")
    dest = tmp_path / "roundtrip.jsonl"
    save(dataset, dest)

    reloaded = load_from_jsonl(dest, name="roundtrip")
    assert len(reloaded) == 2
    assert reloaded.queries[0].query == "ASOS discount"
    assert reloaded.queries[0].note == "n1"
    assert reloaded.queries[1].expected_doc_type == "brand"


def test_save_creates_parent_dirs(tmp_path: Path) -> None:
    dataset = make_dataset([{"query": "q", "expected_doc_type": "offer"}])
    dest = tmp_path / "nested" / "dir" / "out.jsonl"
    save(dataset, dest)
    assert dest.exists()


# ---------------------------------------------------------------------------
# Compatibility with existing eval/rag_queries.jsonl format
# ---------------------------------------------------------------------------

def test_load_existing_eval_format(tmp_path: Path) -> None:
    """Verify the loader handles the exact format used in eval/rag_queries.jsonl."""
    p = tmp_path / "rag_queries.jsonl"
    _write_jsonl(p, [
        {"query": "ASOS discount codes UK fashion", "expected_doc_type": "offer",
         "note": "offer query — brand + discount"},
        {"query": "Nike brand information", "expected_doc_type": "brand",
         "note": "brand query — brand name lookup"},
    ])
    dataset = load_from_jsonl(p)
    assert len(dataset) == 2
    assert dataset.queries[0].expected_doc_type == "offer"
    assert dataset.queries[1].expected_doc_type == "brand"
    assert "brand" in dataset.queries[1].note
