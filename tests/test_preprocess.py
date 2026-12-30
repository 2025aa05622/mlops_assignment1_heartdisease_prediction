from pathlib import Path
import pandas as pd
import pytest


REQUIRED_FEATURES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


def _make_sample_cleveland_df() -> pd.DataFrame:
    rows = []
    for i in range(40):
        rows.append({
            "age": 45 + (i % 25),
            "sex": i % 2,
            "cp": (i % 4) + 1,
            "trestbps": 120 + (i % 30),
            "chol": 190 + (i % 80),
            "fbs": 1 if i % 7 == 0 else 0,
            "restecg": i % 3,
            "thalach": 120 + (i % 50),
            "exang": 1 if i % 3 == 0 else 0,
            "oldpeak": float(i % 4) * 0.5,
            "slope": (i % 3) + 1,
            "ca": "?" if i % 13 == 0 else float(i % 4),
            "thal": "?" if i % 17 == 0 else 3.0 if i % 2 == 0 else 7.0,
            "num": 0 if i % 2 == 0 else 2,
        })
    return pd.DataFrame(rows)


def test_sample_dataset_schema_and_target_binarization():
    df = _make_sample_cleveland_df()
    assert set(REQUIRED_FEATURES).issubset(df.columns)

    cleaned = df.replace("?", pd.NA)
    for col in REQUIRED_FEATURES + ["num"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    target = (cleaned["num"] > 0).astype(int)
    assert set(target.unique()).issubset({0, 1})
    assert cleaned["ca"].isna().sum() >= 1
    assert cleaned["thal"].isna().sum() >= 1


def test_processed_splits_if_present():
    train_path = Path("data/processed/train.csv")
    test_path = Path("data/processed/test.csv")
    if not (train_path.exists() and test_path.exists()):
        pytest.skip("Processed CSV splits not generated in this workspace yet.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    assert "target" in train_df.columns
    assert "target" in test_df.columns
    assert list(train_df.columns) == list(test_df.columns)
    assert set(REQUIRED_FEATURES).issubset(train_df.columns)
    assert len(train_df) > len(test_df)
    assert set(train_df["target"].dropna().unique()).issubset({0, 1})