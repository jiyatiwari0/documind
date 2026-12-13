"""Tests for CSV validation, encoding fallback, statistical profiling, and row chunking."""

from __future__ import annotations

import pytest

from src.csv_ingest import CSVValidationError, extract_runtime_csv


def test_csv_rejects_empty_null_bytes_no_rows_and_oversized_rows() -> None:
    with pytest.raises(CSVValidationError, match="empty"):
        extract_runtime_csv(b"", filename="empty.csv")

    with pytest.raises(CSVValidationError, match="null bytes"):
        extract_runtime_csv(b"a,b\n1,\x00\n", filename="null.csv")

    with pytest.raises(CSVValidationError, match="no data rows"):
        extract_runtime_csv(b"col1,col2\n", filename="header_only.csv")

    too_many_rows = "x\n" + ("1\n" * 30_001)
    with pytest.raises(CSVValidationError, match="30,000"):
        extract_runtime_csv(too_many_rows.encode("utf-8"), filename="huge.csv")


def test_csv_supports_utf8_bom_and_cp1252_and_profiles_aggregates() -> None:
    # Windows-1252 en-dash (\x96)
    csv_cp1252 = (
        b"region,sales,note\n"
        b"North,100,Good \x96 Q1\n"
        b"South,200,Steady\n"
        b"East,300,Strong\n"
        b"West,400,Top\n"
    )
    res = extract_runtime_csv(csv_cp1252, filename="sales.csv")
    assert res.encoding == "cp1252"
    assert res.row_count == 4

    summary_chunks = [c for c in res.chunks if c.chunk_kind == "csv_summary"]
    row_chunks = [c for c in res.chunks if c.chunk_kind == "csv_row"]
    assert len(summary_chunks) >= 1
    assert "sum=1000" in summary_chunks[0].text
    assert "mean=250" in summary_chunks[0].text
    assert "min=100" in summary_chunks[0].text
    assert "max=400" in summary_chunks[0].text
    assert len(row_chunks) == 4
    assert row_chunks[0].page_or_row == 2
    assert row_chunks[0].location_label == "Row 2"

    # UTF-8 with BOM
    bom_bytes = "\ufeffcol,val\nA,10\nB,20\n".encode("utf-8")
    res_bom = extract_runtime_csv(bom_bytes, filename="bom.csv")
    assert res_bom.column_names == ["col", "val"]
