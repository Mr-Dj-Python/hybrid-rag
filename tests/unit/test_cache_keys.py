from pathlib import Path

from hybrid_rag.caching.keys import cachemeta_key, chunk_key, chunkset_key, normalize_question
from hybrid_rag.ingestion.versioning import compute_doc_version


def test_chunk_key_is_stable_for_same_inputs():
    assert chunk_key("MRDF", "MRDF-overview") == chunk_key("MRDF", "MRDF-overview")


def test_chunk_key_differs_for_different_chunk_id():
    assert chunk_key("MRDF", "a") != chunk_key("MRDF", "b")


def test_chunk_key_differs_for_different_doc_id():
    assert chunk_key("MRDF", "a") != chunk_key("HRBL", "a")


def test_chunkset_and_cachemeta_keys_are_distinct_namespaces():
    assert chunkset_key("MRDF") != chunk_key("MRDF", "MRDF")
    assert cachemeta_key("abc") != chunk_key("abc", "abc")


def test_normalize_question_produces_a_stable_key_for_equivalent_text():
    assert normalize_question("  What was Revenue?  ") == normalize_question("what was revenue?")


def test_normalize_question_differs_for_different_questions():
    assert normalize_question("What was revenue?") != normalize_question("What was net income?")


def test_version_is_stable_for_unchanged_content(tmp_path: Path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"version one content")
    assert compute_doc_version(pdf) == compute_doc_version(pdf)


def test_version_bumps_when_content_changes(tmp_path: Path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"version one content")
    v1 = compute_doc_version(pdf)

    pdf.write_bytes(b"version two content, now different")
    v2 = compute_doc_version(pdf)

    assert v1 != v2


def test_version_unaffected_by_unrelated_document(tmp_path: Path):
    a = tmp_path / "a.pdf"
    b = tmp_path / "b.pdf"
    a.write_bytes(b"same bytes")
    b.write_bytes(b"same bytes")
    assert compute_doc_version(a) == compute_doc_version(b)
