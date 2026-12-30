import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _synthetic_splits(n_samples: int = 120):
    rng = np.random.default_rng(42)
    cols = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal",
    ]
    X = pd.DataFrame(rng.normal(size=(n_samples, len(cols))), columns=cols)
    X.loc[::11, "ca"] = np.nan
    X.loc[::15, "thal"] = np.nan
    logits = 0.9 * X["age"] - 0.7 * X["thalach"] + 0.6 * X["oldpeak"]
    y = (logits > 0).astype(int)
    split = int(n_samples * 0.8)
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def test_pipeline_fit_predict_and_joblib_roundtrip(tmp_path):
    X_train, X_test, y_train, y_test = _synthetic_splits()
    pipe = Pipeline([
        ("prep", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])

    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = pipe.predict(X_test)

    assert probs.shape == (len(X_test),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert set(preds).issubset({0, 1})
    assert 0.0 <= roc_auc_score(y_test, probs) <= 1.0

    artifact = tmp_path / "model.joblib"
    joblib.dump(pipe, artifact)
    reloaded = joblib.load(artifact)
    assert np.array_equal(reloaded.predict(X_test), preds)