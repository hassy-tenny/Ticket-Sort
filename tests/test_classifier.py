from pathlib import Path
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from classifier import (
    assign_priority,
    classify_batch,
    classify_ticket,
    load_model,
)


@pytest.fixture
def tiny_pipeline():
    """Train a fast in-memory ML pipeline so tests don't depend on saved disk files."""
    texts = [
        "I was charged twice on my credit card and need a refund",
        "Duplicate invoice billing fee on my bank statement",
        "The mobile app crashes with a 500 error on login",
        "Cannot log into dashboard because password reset is broken",
        "My parcel tracking is stuck and the package arrived damaged",
        "Courier delivered the shipment to the wrong address",
        "What are your weekend customer support hours",
        "Where can I read your privacy policy and terms",
    ]
    labels = [
        "Billing",
        "Billing",
        "Technical",
        "Technical",
        "Delivery",
        "Delivery",
        "General",
        "General",
    ]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(texts, labels)
    return pipe


def test_assign_priority_high_trigger():
    priority, reason = assign_priority("There is an unauthorized transaction!", "Billing")
    assert priority == "High"
    assert "unauthorized" in reason


def test_assign_priority_medium_trigger():
    priority, reason = assign_priority("Please send my refund soon", "Billing")
    assert priority == "Medium"
    assert "refund" in reason


def test_assign_priority_low_general():
    priority, _ = assign_priority("What are your opening hours?", "General")
    assert priority == "Low"


def test_classify_ticket_predicts_category_and_keywords(tiny_pipeline):
    pred = classify_ticket(
        "My credit card was charged twice for the invoice",
        pipeline=tiny_pipeline,
        confidence_threshold=0.30,
    )
    assert pred.category == "Billing"
    assert pred.priority == "High"
    assert len(pred.top_keywords) > 0
    assert pytest.approx(sum(pred.probabilities.values()), abs=1e-2) == 1.0


def test_classify_ticket_flags_low_confidence_for_review(tiny_pipeline):
    pred = classify_ticket(
        "Hello there",
        pipeline=tiny_pipeline,
        confidence_threshold=0.95,
    )
    assert pred.needs_human_review is True


def test_classify_batch_skips_blank_entries(tiny_pipeline):
    df = classify_batch(
        ["My credit card was charged twice", "   ", "Courier lost my parcel"],
        pipeline=tiny_pipeline,
    )
    assert len(df) == 2
    assert list(df.columns) == [
        "text",
        "predicted_category",
        "confidence",
        "priority",
        "needs_human_review",
        "top_keywords",
        "priority_reason",
    ]


def test_load_model_raises_when_missing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing_model.joblib")