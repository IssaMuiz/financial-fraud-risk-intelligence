"""Unit tests for PaySim ingestion and validation."""

import pandas as pd
import pytest

from fraud_detection.data.ingestion import load_csv
from fraud_detection.data.validation import Severity, validate_paysim


@pytest.fixture
def valid_data() -> pd.DataFrame:
    """Small, self-contained PaySim-shaped dataset."""
    return pd.DataFrame(
        {
            "step": [1, 2],
            "type": ["PAYMENT", "TRANSFER"],
            "amount": [10.5, 20.0],
            "nameOrig": ["001", "002"],
            "oldbalanceOrg": [100.0, 80.0],
            "newbalanceOrig": [89.5, 60.0],
            "nameDest": ["C001", "M002"],
            "oldbalanceDest": [0.0, 0.0],
            "newbalanceDest": [10.5, 20.0],
            "isFraud": [0, 1],
            "isFlaggedFraud": [0, 0],
        }
    )


@pytest.fixture
def csv_path(tmp_path, valid_data):
    """Write a temporary CSV and return its path."""
    path = tmp_path / "transactions.csv"
    valid_data.to_csv(path, index=False)
    return path


def test_load_csv_preserves_identifiers_and_infers_data(csv_path):
    result = load_csv(csv_path)

    assert result["nameOrig"].tolist() == ["001", "002"]
    assert result["nameDest"].tolist() == ["C001", "M002"]
    assert result["step"].tolist() == [1, 2]


def test_load_csv_limits_rows(csv_path):
    assert len(load_csv(csv_path, nrows=1)) == 1


@pytest.mark.parametrize("nrows", [-1])
def test_load_csv_rejects_negative_nrows(csv_path, nrows):
    with pytest.raises(ValueError, match="non-negative"):
        load_csv(csv_path, nrows=nrows)


@pytest.mark.parametrize("nrows", [1.5, -0.5, True, False])
def test_load_csv_rejects_non_integer_nrows(csv_path, nrows):
    with pytest.raises(TypeError, match="integer"):
        load_csv(csv_path, nrows=nrows)


def test_load_csv_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_csv(tmp_path / "missing.csv")


def test_header_only_csv_validates_as_empty_dataset(tmp_path, valid_data):
    path = tmp_path / "header_only.csv"
    valid_data.iloc[:0].to_csv(path, index=False)
    report = validate_paysim(load_csv(path))
    assert any(issue.code == "empty_dataset" for issue in report.errors)


def test_empty_dataframe_is_error(valid_data):
    report = validate_paysim(valid_data.iloc[:0])
    assert any(issue.code == "empty_dataset" for issue in report.errors)


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_infinite_numeric_values_are_reported(valid_data, value):
    valid_data.loc[0, "amount"] = value
    report = validate_paysim(valid_data)
    assert any(issue.code == "non_finite_values" for issue in report.errors)


def test_nullable_float64_non_finite_check(valid_data):
    valid_data["amount"] = pd.array([float("inf"), 20.0], dtype="Float64")
    report = validate_paysim(valid_data)
    assert any(issue.code == "non_finite_values" for issue in report.errors)


def test_nullable_int64_numeric_check(valid_data):
    valid_data["step"] = pd.array([1, pd.NA], dtype="Int64")
    report = validate_paysim(valid_data)
    assert any(
        issue.code == "missing_values" and "step" in issue.columns
        for issue in report.errors
    )


def test_duplicate_column_names_are_error(valid_data):
    duplicated = pd.concat([valid_data, valid_data["amount"]], axis=1)
    duplicated.columns = [*valid_data.columns, "amount"]
    report = validate_paysim(duplicated)
    assert len(report.issues) == 1
    assert report.errors[0].code == "duplicate_columns"


def test_non_dataframe_input_raises_type_error():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_paysim([{"amount": 1}])


def test_mixed_identifier_values_are_reported(valid_data):
    valid_data["nameOrig"] = pd.Series(["001", 42], dtype=object)
    report = validate_paysim(valid_data)
    assert any(
        issue.code == "invalid_string_values" and "nameOrig" in issue.columns
        for issue in report.errors
    )


def test_empty_identifier_is_reported(valid_data):
    valid_data.loc[0, "nameDest"] = "   "
    report = validate_paysim(valid_data)
    assert any(issue.code == "empty_identifiers" for issue in report.errors)


def test_empty_transaction_category_is_reported(valid_data):
    valid_data.loc[0, "type"] = ""
    report = validate_paysim(valid_data)
    assert any(issue.code == "empty_categories" for issue in report.errors)


@pytest.mark.parametrize("column", ["oldbalanceDest", "newbalanceDest"])
def test_negative_destination_balance_is_reported(valid_data, column):
    valid_data.loc[0, column] = -1.0
    report = validate_paysim(valid_data)
    assert any(
        issue.code == "negative_values" and column in issue.columns
        for issue in report.errors
    )


def test_negative_step_is_reported(valid_data):
    valid_data.loc[0, "step"] = -1
    report = validate_paysim(valid_data)
    assert any(issue.code == "negative_values" and "step" in issue.columns for issue in report.errors)


@pytest.mark.parametrize("column", ["step", "isFraud", "isFlaggedFraud"])
def test_float_valued_integer_column_is_dtype_error(valid_data, column):
    valid_data[column] = valid_data[column].astype(float)
    report = validate_paysim(valid_data)
    assert any(
        issue.code == "unexpected_dtype" and column in issue.columns
        for issue in report.errors
    )


def test_multiple_missing_required_columns_reported(valid_data):
    report = validate_paysim(valid_data.drop(columns=["amount", "nameDest", "step"]))
    finding = next(issue for issue in report.errors if issue.code == "missing_columns")
    assert set(finding.columns) == {"amount", "nameDest", "step"}
    assert finding.count == 3


def test_validation_does_not_modify_input(valid_data):
    valid_data.loc[0, "amount"] = float("inf")
    original = valid_data.copy(deep=True)
    validate_paysim(valid_data)
    pd.testing.assert_frame_equal(valid_data, original)


def test_missing_required_columns_is_error(valid_data):
    report = validate_paysim(valid_data.drop(columns="amount"))
    assert not report.is_valid
    assert any(issue.code == "missing_columns" for issue in report.errors)


def test_invalid_binary_labels_are_error(valid_data):
    valid_data.loc[0, "isFraud"] = 2
    report = validate_paysim(valid_data)
    assert any(issue.code == "invalid_binary_values" for issue in report.errors)


def test_negative_amount_is_error(valid_data):
    valid_data.loc[0, "amount"] = -1.0
    report = validate_paysim(valid_data)
    assert any(issue.code == "negative_values" for issue in report.errors)


def test_missing_values_are_reported(valid_data):
    valid_data.loc[0, "nameOrig"] = None
    report = validate_paysim(valid_data)
    assert any(issue.code == "missing_values" for issue in report.errors)


def test_duplicate_records_are_warnings(valid_data):
    data = pd.concat([valid_data, valid_data.iloc[[0]]], ignore_index=True)
    report = validate_paysim(data)
    duplicate_issue = next(issue for issue in report.issues if issue.code == "duplicate_records")
    assert duplicate_issue.severity is Severity.WARNING
    assert duplicate_issue.count == 1
    assert report.is_valid


def test_valid_dataset_is_accepted(valid_data):
    report = validate_paysim(valid_data)
    assert report.is_valid
    assert not report.errors


def test_unexpected_category_is_warning(valid_data):
    valid_data.loc[0, "type"] = "OTHER"
    report = validate_paysim(valid_data)
    category_issue = next(issue for issue in report.issues if issue.code == "unexpected_categories")
    assert category_issue.severity is Severity.WARNING
    assert "OTHER" in category_issue.message
