"""Runtime CSV validation, whole-dataset statistical profiling, and row chunking."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Callable

import pandas as pd

from src.config import (
    CSV_NUMERIC_THRESHOLD,
    MAX_CSV_BYTES,
    MAX_CSV_CELL_CHARS,
    MAX_CSV_PROFILE_COLS,
    MAX_CSV_ROWS,
    MAX_CSV_SAMPLE_VALUES,
)
from src.storage import ChunkInput


class CSVValidationError(ValueError):
    """Domain validation error raised for malformed or oversized CSV datasets."""


@dataclass
class ExtractedCSVResult:
    """Output of CSV validation, profiling, and row chunking."""

    row_count: int
    column_names: list[str]
    chunks: list[ChunkInput]
    encoding: str


def _decode_csv_bytes(data: bytes) -> tuple[str, str]:
    """Decode CSV bytes trying UTF-8 (with BOM) first, then Windows-1252."""
    if not data:
        raise CSVValidationError("CSV file is empty.")
    if b"\x00" in data:
        raise CSVValidationError("CSV file contains invalid null bytes.")
    if len(data) > MAX_CSV_BYTES:
        mb = MAX_CSV_BYTES // (1024 * 1024)
        raise CSVValidationError(f"CSV exceeds the {mb} MiB size limit.")

    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise CSVValidationError("Unable to decode CSV using UTF-8 or Windows-1252.")


def _truncate_cell(value: object, max_chars: int = MAX_CSV_CELL_CHARS) -> str:
    text = "" if value is None else str(value).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3] + "..."


def _try_numeric_series(series: pd.Series) -> pd.Series | None:
    """Return numeric series if >= 75% of non-empty values parse as finite numbers."""
    non_empty = series.dropna().astype(str).str.strip()
    non_empty = non_empty[non_empty != ""]
    if len(non_empty) == 0:
        return None

    cleaned = non_empty.str.replace(",", "", regex=False)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    valid = numeric[numeric.notna() & numeric.map(math.isfinite)]
    if len(valid) / len(non_empty) >= CSV_NUMERIC_THRESHOLD:
        return valid
    return None


def _build_profile_chunks(
    df: pd.DataFrame, filename: str, start_chunk_index: int
) -> list[ChunkInput]:
    """Build dataset-wide statistical summary chunks covering up to 70 columns."""
    total_rows = len(df)
    columns = [str(col) for col in df.columns]
    header_line = (
        f"CSV Dataset Summary for {filename}\n"
        f"Total Rows: {total_rows} | Total Columns: {len(columns)}\n"
        f"Columns: {', '.join(columns)}"
    )

    col_lines: list[str] = []
    profiled_cols = columns[:MAX_CSV_PROFILE_COLS]
    for col in profiled_cols:
        series = df[col]
        numeric = _try_numeric_series(series)
        if numeric is not None and len(numeric) > 0:
            col_lines.append(
                f"- {col} [numeric]: count={len(numeric)}, "
                f"sum={numeric.sum():.4g}, mean={numeric.mean():.4g}, "
                f"min={numeric.min():.4g}, max={numeric.max():.4g}"
            )
        else:
            non_empty = series.dropna().astype(str).str.strip()
            non_empty = non_empty[non_empty != ""]
            samples: list[str] = []
            for val in non_empty.unique()[:MAX_CSV_SAMPLE_VALUES]:
                samples.append(_truncate_cell(val, 60))
            sample_str = ", ".join(samples) if samples else "(empty)"
            col_lines.append(
                f"- {col} [categorical/text]: non_empty={len(non_empty)}, "
                f"samples=[{sample_str}]"
            )

    if len(columns) > MAX_CSV_PROFILE_COLS:
        col_lines.append(
            f"(Profiled first {MAX_CSV_PROFILE_COLS} of {len(columns)} columns.)"
        )

    # Split profile lines into compact chunks so FTS5 and prompt context stay clean
    chunks: list[ChunkInput] = []
    idx = start_chunk_index
    current_lines = [header_line]
    current_len = len(header_line)

    for line in col_lines:
        if current_len + len(line) + 1 > 1800 and len(current_lines) > 1:
            chunks.append(
                ChunkInput(
                    chunk_index=idx,
                    page_or_row=1,
                    location_label="Dataset Summary",
                    chunk_kind="csv_summary",
                    text="\n".join(current_lines),
                )
            )
            idx += 1
            current_lines = [f"CSV Dataset Summary (cont.) for {filename}", line]
            current_len = len(current_lines[0]) + len(line) + 1
        else:
            current_lines.append(line)
            current_len += len(line) + 1

    chunks.append(
        ChunkInput(
            chunk_index=idx,
            page_or_row=1,
            location_label="Dataset Summary",
            chunk_kind="csv_summary",
            text="\n".join(current_lines),
        )
    )
    return chunks


def extract_runtime_csv(
    data: bytes,
    *,
    filename: str = "dataset.csv",
    on_progress: Callable[[int, int], None] | None = None,
) -> ExtractedCSVResult:
    """Validate, statistically profile, and row-chunk a CSV file."""
    decoded, encoding = _decode_csv_bytes(data)
    if not decoded.strip():
        raise CSVValidationError("CSV file contains no readable content.")

    try:
        df = pd.read_csv(
            io.StringIO(decoded),
            dtype=str,
            keep_default_na=False,
        )
    except Exception as exc:
        raise CSVValidationError(f"Unable to parse CSV file: {exc}") from exc

    if len(df.columns) == 0:
        raise CSVValidationError("CSV dataset has no columns.")
    if len(df) == 0:
        raise CSVValidationError("CSV dataset has no data rows.")
    if len(df) > MAX_CSV_ROWS:
        raise CSVValidationError(
            f"CSV dataset has {len(df):,} rows, exceeding the {MAX_CSV_ROWS:,}-row limit."
        )

    columns = [str(col).strip() or f"column_{i + 1}" for i, col in enumerate(df.columns)]
    df.columns = columns

    chunks = _build_profile_chunks(df, filename, start_chunk_index=0)
    next_idx = len(chunks)
    total_rows = len(df)

    # Convert each row into a pipe-delimited chunk labeled with spreadsheet row number (header = Row 1)
    for row_pos, row_tuple in enumerate(df.itertuples(index=False, name=None)):
        spreadsheet_row = row_pos + 2
        if on_progress is not None and (row_pos % 200 == 0 or row_pos == total_rows - 1):
            on_progress(row_pos + 1, total_rows)

        pairs = [
            f"{col}: {_truncate_cell(val)}"
            for col, val in zip(columns, row_tuple)
            if str(val).strip() != ""
        ]
        if not pairs:
            continue
        row_text = f"Row {spreadsheet_row} | " + " | ".join(pairs)
        chunks.append(
            ChunkInput(
                chunk_index=next_idx,
                page_or_row=spreadsheet_row,
                location_label=f"Row {spreadsheet_row}",
                chunk_kind="csv_row",
                text=row_text,
            )
        )
        next_idx += 1

    if len(chunks) == 0:
        raise CSVValidationError("CSV dataset produced zero indexable chunks.")

    return ExtractedCSVResult(
        row_count=total_rows,
        column_names=columns,
        chunks=chunks,
        encoding=encoding,
    )
