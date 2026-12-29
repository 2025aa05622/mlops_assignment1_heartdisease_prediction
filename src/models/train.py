from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
MODEL_OUT = Path("models/best_model.joblib")
TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "heart_disease_aimlczg523"


def build_candidates() -> dict[str, Pipeline]:
    numeric_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return {
        "logistic_regression": Pipeline([
            ("prep", numeric_prep),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("prep", numeric_prep),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", numeric_prep),
            ("clf", GradientBoostingClassifier(random_state=42)),
        ]),
    }


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    best_auc = -1.0
    best_name = ""
    best_pipeline = None

    for name, pipeline in build_candidates().items():
        with mlflow.start_run(run_name=name):
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            probs = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": accuracy_score(y_test, preds),
                "precision": precision_score(y_test, preds, zero_division=0),
                "recall": recall_score(y_test, preds, zero_division=0),
                "f1": f1_score(y_test, preds, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probs),
            }

            mlflow.log_param("model_type", name)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="cloudpickle",
            )

            print(f"{name}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_name = name
                best_pipeline = pipeline

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_OUT)
    print(f"Best model: {best_name} (ROC-AUC={best_auc:.4f}) -> {MODEL_OUT}")


if __name__ == "__main__":
    main()
