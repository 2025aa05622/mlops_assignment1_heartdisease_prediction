# scripts/make_splits.py
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/raw/processed.cleveland.data")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target",
]

df = pd.read_csv(RAW_PATH, names=COLUMNS, na_values="?")
df = df.dropna()
df["target"] = (df["target"] > 0).astype(int)

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["target"]
)
train_df.to_csv(OUT_DIR / "train.csv", index=False)
test_df.to_csv(OUT_DIR / "test.csv", index=False)
