from dataclasses import dataclass, field
import json
from pathlib import Path
import joblib
import pandas as pd

MODEL_FILE = Path("models/ticket_classifier.joblib")
METRICS_FILE = Path("models/metrics.json")

HIGH_PRIORITY_TRIGGERS = (
    "unauthorized",
    "fraud",
    "charged twice",
    "duplicate",
    "immediately",
    "crash",
    "crashes",
    "locked out",
    "suspended",
    "500",
    "401",
    "damaged",
    "lost",
    "security vulnerability",
    "urgent",
)

MEDIUM_PRIORITY_TRIGGERS = (
    "refund",
    "failed",
    "error",
    "broken",
    "delayed",
    "late",
    "missing",
    "expired",
    "declined",
    "wrong",
    "stuck",
    "cannot",
)


@dataclass
class TicketPrediction:
    text: str
    category: str
    confidence: float
    needs_human_review: bool
    priority: str
    priority_reason: str
    probabilities: dict[str, float] = field(default_factory=dict)
    top_keywords: list[str] = field(default_factory=list)


def load_model(model_path: Path = MODEL_FILE):
    """Load the saved Scikit-learn pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run `python train.py` first."
        )
    return joblib.load(model_path)


def load_metrics(metrics_path: Path = METRICS_FILE) -> dict | None:
    """Load saved evaluation metrics if available."""
    if not metrics_path.exists():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def assign_priority(text: str, category: str) -> tuple[str, str]:
    """Determine urgency level using keyword signals and ticket category."""
    lowered = text.lower()

    for keyword in HIGH_PRIORITY_TRIGGERS:
        if keyword in lowered:
            return "High", f"Detected urgent keyword: '{keyword}'"

    for keyword in MEDIUM_PRIORITY_TRIGGERS:
        if keyword in lowered:
            return "Medium", f"Detected issue keyword: '{keyword}'"

    if category in ("Billing", "Technical"):
        return "Medium", f"{category} issue requires timely follow-up"

    return "Low", "Standard inquiry with no urgent triggers"


def extract_top_keywords(pipeline, text: str, predicted_class: str, top_n: int = 5) -> list[str]:
    """Identify which words/phrases in the ticket contributed most to the prediction."""
    tfidf = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if tfidf is None or clf is None:
        return []

    X_vec = tfidf.transform([text])
    nonzero_indices = X_vec.nonzero()[1]
    if len(nonzero_indices) == 0:
        return []

    feature_names = tfidf.get_feature_names_out()
    classes = list(clf.classes_)
    if predicted_class not in classes:
        return []
    class_idx = classes.index(predicted_class)

    scored_terms = []
    if hasattr(clf, "coef_"):
        # LogisticRegression stores per-class feature weights in coef_
        weights = clf.coef_[class_idx]
        for idx in nonzero_indices:
            contribution = float(X_vec[0, idx] * weights[idx])
            if contribution > 0:
                scored_terms.append((feature_names[idx], contribution))
    elif hasattr(clf, "feature_log_prob_"):
        # MultinomialNB fallback
        log_probs = clf.feature_log_prob_[class_idx]
        for idx in nonzero_indices:
            contribution = float(X_vec[0, idx] * (log_probs[idx] + 10.0))
            scored_terms.append((feature_names[idx], contribution))
    else:
        # Generic TF-IDF fallback if a tree model won
        for idx in nonzero_indices:
            scored_terms.append((feature_names[idx], float(X_vec[0, idx])))

    scored_terms.sort(key=lambda item: item[1], reverse=True)
    return [term for term, _ in scored_terms[:top_n]]


def classify_ticket(
    text: str, pipeline=None, confidence_threshold: float = 0.45
) -> TicketPrediction:
    """Classify a single customer ticket with confidence, priority, and explainability."""
    if pipeline is None:
        pipeline = load_model()

    cleaned = text.strip()
    probs = pipeline.predict_proba([cleaned])[0]
    classes = list(pipeline.classes_)

    prob_map = {
        cls: round(float(prob), 4)
        for cls, prob in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
    }

    best_category = max(prob_map, key=prob_map.get)
    best_confidence = prob_map[best_category]
    needs_review = best_confidence < confidence_threshold

    priority, priority_reason = assign_priority(cleaned, best_category)
    top_keywords = extract_top_keywords(pipeline, cleaned, best_category)

    return TicketPrediction(
        text=cleaned,
        category=best_category,
        confidence=best_confidence,
        needs_human_review=needs_review,
        priority=priority,
        priority_reason=priority_reason,
        probabilities=prob_map,
        top_keywords=top_keywords,
    )


def classify_batch(
    texts: list[str], pipeline=None, confidence_threshold: float = 0.45
) -> pd.DataFrame:
    """Classify a list of tickets and return a structured DataFrame."""
    if pipeline is None:
        pipeline = load_model()

    rows = []
    for text in texts:
        if not str(text).strip():
            continue
        pred = classify_ticket(
            str(text), pipeline=pipeline, confidence_threshold=confidence_threshold
        )
        rows.append({
            "text": pred.text,
            "predicted_category": pred.category,
            "confidence": round(pred.confidence * 100, 1),
            "priority": pred.priority,
            "needs_human_review": pred.needs_human_review,
            "top_keywords": ", ".join(pred.top_keywords),
            "priority_reason": pred.priority_reason,
        })

    return pd.DataFrame(rows)