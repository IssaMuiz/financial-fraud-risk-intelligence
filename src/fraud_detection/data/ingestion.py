"""CSV ingestion helpers for transaction datasets."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError, ParserError


class DataIngestionError(ValueError):
    """Raised when a CSV exists but cannot be read as a valid table."""


def load_csv(path: str | PathLike[str], *, nrows: int | None = None) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    PaySim transaction identifiers (``nameOrig`` and ``nameDest``) are read
    as strings so leading zeros and identifier formatting are preserved.
    Other columns use pandas' normal inference; schema checks belong in the
    validation module. No rows are modified or discarded.

    Args:
        path: Path to the CSV file.
        nrows: Optional maximum number of rows to read.

    Raises:
        FileNotFoundError: If the path does not exist.
        IsADirectoryError: If the path identifies a directory.
        TypeError: If ``nrows`` is not an integer or is a boolean.
        ValueError: If ``nrows`` is negative.
        DataIngestionError: If the CSV is empty or malformed.
        OSError: For other filesystem access failures.
    """
    if nrows is not None and (isinstance(nrows, bool) or not isinstance(nrows, int)):
        raise TypeError("nrows must be an integer or None (booleans are not accepted)")
    if nrows is not None and nrows < 0:
        raise ValueError("nrows must be a non-negative integer or None")

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    if file_path.is_dir():
        raise IsADirectoryError(f"Expected a CSV file, got a directory: {file_path}")

    try:
        return pd.read_csv(
            file_path,
            nrows=nrows,
            dtype={"nameOrig": "string", "nameDest": "string"},
        )
    except (EmptyDataError, ParserError, UnicodeDecodeError) as exc:
        raise DataIngestionError(f"Could not read CSV file {file_path}: {exc}") from exc
