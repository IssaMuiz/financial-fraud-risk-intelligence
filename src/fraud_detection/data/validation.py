"""Schema and value validation for PaySim transaction tables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_integer_dtype,
    is_numeric_dtype,
    is_string_dtype,
)

REQUIRED_COLUMNS = (
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)
NUMERIC_COLUMNS = (
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
)
INTEGER_COLUMNS = ("step", "isFraud", "isFlaggedFraud")
IDENTIFIER_COLUMNS = ("nameOrig", "nameDest")
TARGET_COLUMNS = ("isFraud", "isFlaggedFraud")
TRANSACTION_CATEGORIES = frozenset(
    {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
)


class Severity(StrEnum):
    """Importance of a validation finding."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class ValidationIssue:
    """One finding in a dataset validation report."""

    code: str
    severity: Severity
    message: str
    count: int | None = None
    columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class ValidationReport:
    """Structured results from validating a PaySim table."""

    issues: tuple[ValidationIssue, ...]

    @property
    def is_valid(self) -> bool:
        """Whether the report contains no error-severity findings."""
        return not any(issue.severity is Severity.ERROR for issue in self.issues)

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        """Return error-severity findings."""
        return tuple(issue for issue in self.issues if issue.severity is Severity.ERROR)

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        """Return warning-severity findings."""
        return tuple(
            issue for issue in self.issues if issue.severity is Severity.WARNING
        )

    @property
    def info(self) -> tuple[ValidationIssue, ...]:
        """Return informational findings."""
        return tuple(issue for issue in self.issues if issue.severity is Severity.INFO)


def validate_paysim(data: pd.DataFrame) -> ValidationReport:
    """Check a DataFrame against expected PaySim columns and value rules.

    The expected categories are the five standard PaySim operation types.
    Duplicate rows and unfamiliar categories are warnings: the validator
    reports them without assuming they should be removed or rejected.
    Values are never repaired or dropped.

    Raises:
        TypeError: If ``data`` is not a pandas DataFrame.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    issues: list[ValidationIssue] = []
    duplicate_columns = tuple(
        str(column)
        for column in data.columns[data.columns.duplicated(keep=False)].unique()
    )
    if duplicate_columns:
        return ValidationReport(
            (
                ValidationIssue(
                    "duplicate_columns",
                    Severity.ERROR,
                    f"DataFrame contains duplicate column names: {', '.join(duplicate_columns)}",
                    count=len(duplicate_columns),
                    columns=duplicate_columns,
                ),
            )
        )

    missing_columns = tuple(
        column for column in REQUIRED_COLUMNS if column not in data.columns
    )
    if missing_columns:
        issues.append(
            ValidationIssue(
                "missing_columns",
                Severity.ERROR,
                f"Required columns are missing: {', '.join(missing_columns)}",
                count=len(missing_columns),
                columns=missing_columns,
            )
        )

    present = set(data.columns)
    if data.empty and not missing_columns:
        return ValidationReport(
            (
                ValidationIssue(
                    "empty_dataset",
                    Severity.ERROR,
                    "Dataset contains no transaction rows.",
                    count=0,
                ),
            )
        )

    for column in data.columns:
        count = int(data[column].isna().sum())
        if count:
            issues.append(
                ValidationIssue(
                    "missing_values",
                    Severity.ERROR,
                    f"Column {column!r} contains missing values.",
                    count=count,
                    columns=(column,),
                )
            )

    for column in NUMERIC_COLUMNS:
        if column in present and (
            not is_numeric_dtype(data[column].dtype)
            or is_bool_dtype(data[column].dtype)
        ):
            issues.append(
                ValidationIssue(
                    "unexpected_dtype",
                    Severity.ERROR,
                    f"Column {column!r} must have a numeric dtype.",
                    columns=(column,),
                )
            )
    for column in INTEGER_COLUMNS:
        if (
            column in present
            and is_numeric_dtype(data[column].dtype)
            and not is_integer_dtype(data[column].dtype)
        ):
            issues.append(
                ValidationIssue(
                    "unexpected_dtype",
                    Severity.ERROR,
                    f"Column {column!r} must have an integer dtype.",
                    columns=(column,),
                )
            )
    for column in IDENTIFIER_COLUMNS:
        if column in present and not is_string_dtype(data[column].dtype):
            issues.append(
                ValidationIssue(
                    "unexpected_dtype",
                    Severity.ERROR,
                    f"Column {column!r} must have a string dtype.",
                    columns=(column,),
                )
            )
        if column in present:
            invalid_values = (
                data[column].dropna().map(lambda value: not isinstance(value, str))
            )
            invalid_count = sum(bool(value) for value in invalid_values)
            if invalid_count:
                issues.append(
                    ValidationIssue(
                        "invalid_string_values",
                        Severity.ERROR,
                        f"Column {column!r} contains non-string values.",
                        count=invalid_count,
                        columns=(column,),
                    )
                )
            blank_count = int(
                data[column]
                .dropna()
                .map(lambda value: isinstance(value, str) and not value.strip())
                .map(bool)
                .sum()
            )
            if blank_count:
                issues.append(
                    ValidationIssue(
                        "empty_identifiers",
                        Severity.ERROR,
                        f"Column {column!r} contains empty or whitespace-only identifiers.",
                        count=blank_count,
                        columns=(column,),
                    )
                )
    if "type" in present and not is_string_dtype(data["type"].dtype):
        issues.append(
            ValidationIssue(
                "unexpected_dtype",
                Severity.ERROR,
                "Column 'type' must have a string dtype.",
                columns=("type",),
            )
        )
    if "type" in present:
        category_values = data["type"].dropna()
        non_strings = category_values.map(lambda value: not isinstance(value, str))
        non_string_count = int(non_strings.sum())
        if non_string_count:
            issues.append(
                ValidationIssue(
                    "invalid_string_values",
                    Severity.ERROR,
                    "Column 'type' contains non-string values.",
                    count=non_string_count,
                    columns=("type",),
                )
            )
        blank_categories = category_values.map(
            lambda value: isinstance(value, str) and not value.strip()
        )
        blank_count = int(blank_categories.sum())
        if blank_count:
            issues.append(
                ValidationIssue(
                    "empty_categories",
                    Severity.ERROR,
                    "Column 'type' contains empty or whitespace-only categories.",
                    count=blank_count,
                    columns=("type",),
                )
            )

    for column in NUMERIC_COLUMNS:
        if column not in present or not is_numeric_dtype(data[column].dtype):
            continue
        values = data[column].to_numpy(dtype=np.float64, na_value=np.nan)
        non_finite = ~np.isfinite(values) & ~np.isnan(values)
        count = int(non_finite.sum())
        if count:
            issues.append(
                ValidationIssue(
                    "non_finite_values",
                    Severity.ERROR,
                    f"Column {column!r} contains non-finite values.",
                    count=count,
                    columns=(column,),
                )
            )

    for column in TARGET_COLUMNS:
        if column in present and is_numeric_dtype(data[column].dtype):
            invalid = ~data[column].isin((0, 1)) & data[column].notna()
            count = int(invalid.sum())
            if count:
                issues.append(
                    ValidationIssue(
                        "invalid_binary_values",
                        Severity.ERROR,
                        f"Column {column!r} must contain only 0 or 1.",
                        count=count,
                        columns=(column,),
                    )
                )

    for column in (
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ):
        if column in present and is_numeric_dtype(data[column].dtype):
            count = int((data[column] < 0).sum())
            if count:
                issues.append(
                    ValidationIssue(
                        "negative_values",
                        Severity.ERROR,
                        f"Column {column!r} contains negative values.",
                        count=count,
                        columns=(column,),
                    )
                )
    if "step" in present and is_numeric_dtype(data["step"].dtype):
        count = int((data["step"] < 0).sum())
        if count:
            issues.append(
                ValidationIssue(
                    "negative_values",
                    Severity.ERROR,
                    "Column 'step' contains negative values.",
                    count=count,
                    columns=("step",),
                )
            )

    if "type" in present:
        unexpected = (
            data["type"]
            .dropna()
            .loc[lambda values: values.map(lambda value: isinstance(value, str))]
            .loc[lambda values: ~values.isin(TRANSACTION_CATEGORIES)]
        )
        if not unexpected.empty:
            categories = tuple(sorted(map(str, unexpected.unique())))
            issues.append(
                ValidationIssue(
                    "unexpected_categories",
                    Severity.WARNING,
                    f"Unexpected transaction categories: {', '.join(categories)}",
                    count=int(unexpected.size),
                    columns=("type",),
                )
            )

    duplicate_count = int(data.duplicated().sum())
    if duplicate_count:
        issues.append(
            ValidationIssue(
                "duplicate_records",
                Severity.WARNING,
                "Duplicate rows were found; review them in context before deciding whether they are invalid.",
                count=duplicate_count,
            )
        )
    if not issues:
        issues.append(
            ValidationIssue(
                "dataset_valid",
                Severity.INFO,
                "Dataset satisfies the expected PaySim checks.",
            )
        )
    return ValidationReport(tuple(issues))
