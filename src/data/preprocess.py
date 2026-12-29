from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

COLUMNS = [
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
    "num",
]


def preprocess(
    raw_path: Path = Path("data/raw/processed.cleveland.data"),
    out_dir: Path = Path("data/processed"),
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Path, Path]:
    df = pd.read_csv(raw_path, names=COLUMNS, na_values="?")

    # Convert numeric columns cleanly
    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Binary target: 0 = absence, 1 = presence (UCI num 1-4)
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])

    # Drop rows with missing values for a clean baseline split (or impute in training)
    df = df.dropna().reset_index(drop=True)

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["target"],
        random_state=random_state,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.csv"
    test_path = out_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    return train_path, test_path


if __name__ == "__main__":
    train_file, test_file = preprocess()
    print(f"Saved {train_file} and {test_file}")
