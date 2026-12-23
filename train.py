import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/tickets.csv")
MODELS_DIR = Path("models")
MODEL_FILE = MODELS_DIR / "ticket_classifier.joblib"
METRICS_FILE = MODELS_DIR / "metrics.json"


def build_candidates() -> dict[str, Pipeline]:
    """Create candidate NLP pipelines (TF-IDF + classifier) to compare."""
    tfidf_params = {
        "ngram_range": (1, 2),  # Look at single words AND 2-word phrases (e.g. "charged twice")
        "stop_words": "english",
        "lowercase": True,
        "sublinear_tf": True,
    }
    return {
        "LogisticRegression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=42)),
        ]),
        "MultinomialNB": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]),
        "RandomForest": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]),
    }


def train_and_evaluate() -> None:
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "category"])
    X = df["text"].astype(str)
    y = df["category"].astype(str)

    # Hold out 20% of data that the model never sees during training
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = build_candidates()

    results = []
    best_name = None
    best_f1 = -1.0
    best_pipeline = None

    print("Comparing candidate models...\n")
    for name, pipeline in candidates.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_macro")
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        test_acc = accuracy_score(y_test, preds)
        test_f1 = f1_score(y_test, preds, average="macro")

        print(
            f"- {name:20s} | 5-Fold CV F1: {cv_scores.mean():.3f} "
            f"| Test Acc: {test_acc:.3f} | Test F1: {test_f1:.3f}"
        )

        results.append({
            "model": name,
            "cv_f1_mean": round(float(cv_scores.mean()), 4),
            "test_accuracy": round(float(test_acc), 4),
            "test_f1_macro": round(float(test_f1), 4),
        })

        if test_f1 > best_f1:
            best_f1 = test_f1
            best_name = name
            best_pipeline = pipeline

    # Detailed evaluation of the winning model on the held-out test set
    best_preds = best_pipeline.predict(X_test)
    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, best_preds, labels=labels)

    print(f"\nWinner: {best_name} (Test Macro F1 = {best_f1:.3f})\n")
    print("Classification Report (Held-out Test Set):")
    print(classification_report(y_test, best_preds))

    # Refit winning pipeline on 100% of the labeled data before saving for production use
    best_pipeline.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_FILE)

    metrics_payload = {
        "best_model": best_name,
        "dataset_size": len(df),
        "classes": labels,
        "comparison": results,
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
    }
    METRICS_FILE.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"Saved model to {MODEL_FILE}")
    print(f"Saved metrics to {METRICS_FILE}")


if __name__ == "__main__":
    train_and_evaluate()