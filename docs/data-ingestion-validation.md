# PaySim data ingestion and validation

This guide covers the reusable CSV loader and PaySim validation API in
`fraud_detection.data`. Ingestion reads data into a pandas DataFrame. Validation
examines that DataFrame and returns a report; it does not preprocess data,
repair values, remove rows, or alter the input.

## Requirements and setup

The package requires Python 3.12 or later and uses `uv` for dependency and
environment management. From the repository root:

```bash
uv sync --locked --group dev
```

Place the PaySim CSV at a path of your choice. Raw dataset files are excluded
from version control; the project does not assume a machine-specific location.

## Load a CSV

```python
from fraud_detection.data.ingestion import load_csv

transactions = load_csv("data/raw/transactions.csv")
sample = load_csv("data/raw/transactions.csv", nrows=1_000)
```

`load_csv(path, *, nrows=None)` returns a pandas DataFrame. `nrows`, when
provided, must be a non-negative integer; booleans and other types are
rejected. The loader reads `nameOrig` and `nameDest` as pandas string values
to preserve identifier formatting, including leading zeros. Other columns use
pandas' normal CSV type inference. The loader does not validate or repair the
resulting schema.

Typical errors are:

- `FileNotFoundError` when the path does not exist.
- `IsADirectoryError` when the path points to a directory.
- `TypeError` for a non-integer or boolean `nrows`.
- `ValueError` for a negative integer `nrows`.
- `DataIngestionError` for empty or malformed CSV content that pandas cannot
  parse.
- Other `OSError` subclasses for filesystem access failures.

## Validate a DataFrame

```python
from fraud_detection.data.validation import validate_paysim

report = validate_paysim(transactions)
if not report.is_valid:
    for issue in report.errors:
        print(issue.code, issue.message, issue.count, issue.columns)
```

`validate_paysim(data)` requires a pandas DataFrame. It returns a
`ValidationReport` with an immutable tuple of `ValidationIssue` objects.
Each issue has a `code`, `severity`, human-readable `message`, optional
occurrence `count`, and associated `columns`.

The report exposes:

- `is_valid`: false if any error-severity finding exists.
- `errors`, `warnings`, and `info`: tuples filtered by severity.
- `issues`: all findings, including warnings and informational findings.

Severity is represented by the `Severity` enum (`ERROR`, `WARNING`, `INFO`).
Warnings do not make `is_valid` false. For example, unexpected categories and
duplicate records are review findings, not automatic rejection or deletion.

## Checks performed

The expected columns are:

`step`, `type`, `amount`, `nameOrig`, `oldbalanceOrg`, `newbalanceOrig`,
`nameDest`, `oldbalanceDest`, `newbalanceDest`, `isFraud`, and
`isFlaggedFraud`.

The validator reports:

- Missing required columns and missing values.
- A zero-row DataFrame with the complete schema (`empty_dataset`).
- Duplicate column names (`duplicate_columns`). Because duplicate names make
  column selection ambiguous, validation stops after reporting them.
- Unexpected data types: numeric columns must be numeric, `step` and both
  fraud flags must use integer dtypes, and identifiers/category values must be
  strings.
- Non-finite numeric values (positive and negative infinity). Missing values
  are reported separately and are not counted as non-finite values.
- Binary fraud flags outside `0` and `1`.
- Negative amounts, balances, or transaction steps.
- Empty or whitespace-only identifiers and transaction categories.
- Categories outside the standard PaySim set: `CASH_IN`, `CASH_OUT`, `DEBIT`,
  `PAYMENT`, and `TRANSFER` (warning).
- Duplicate full rows (warning). Duplicate rows may be meaningful in context;
  the validator does not decide whether to remove them.

An unfamiliar category is surfaced as a warning because the allowed category
set is an explicit PaySim assumption. The validator does not normalize case,
trim values, cast columns, or otherwise silently repair data. Inspect reported
values and make any data decisions in a separate, deliberate processing step.

## Tests and lint

Unit tests use small temporary CSV files and in-memory DataFrames rather than
requiring the full PaySim download. Run them with:

```bash
uv run --locked pytest
uv run --locked ruff check .
```

The GitHub Actions workflow runs both commands on pushes and pull requests.
