import pandas as pd
from sklearn.datasets import load_breast_cancer

def load_dataset() -> pd.DataFrame:
    """Load a demonstration classification dataset."""
    dataset = load_breast_cancer(as_frame=True)
    return dataset.frame

def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a dataset before downstream processing."""

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    if df.isnull().any().any():
        raise ValueError("Missing values detected.")

    return df

def inspect_dataset(df: pd.DataFrame) -> dict:
    """Return basic dataset statistics."""

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }

