import pandas as pd
import pytest

from ml_pipeline.data import (
    load_dataset,
    validate_dataset,
    inspect_dataset,
)


def test_load_dataset():
    df = load_dataset()
    assert not df.empty


def test_validate_dataset():
    df = pd.DataFrame(
        {
            "feature_1": [1, 2, 3],
            "feature_2": [4, 5, 6],
        }
    )

    result = validate_dataset(df)

    assert result.shape == (3, 2)


def test_empty_dataset_rejected():
    df = pd.DataFrame()

    with pytest.raises(ValueError):
        validate_dataset(df)


def test_missing_values_rejected():
    df = pd.DataFrame({"feature_1": [1, None, 3]})

    with pytest.raises(ValueError):
        validate_dataset(df)


def test_inspection_report():
    df = pd.DataFrame({"feature_1": [1, 2, 3]})

    report = inspect_dataset(df)

    assert report["rows"] == 3
    assert report["columns"] == 1
